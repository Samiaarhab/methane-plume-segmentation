"""Entrainement d'un reseau de segmentation des panaches de methane.

Dans l'ordre :
  1. liste les tuiles, les separe en entrainement / validation PAR SURVOL ;
  2. choisit les canaux d'entree (--inputs) et calcule leur normalisation ;
  3. entraine le reseau choisi avec une perte BCE ponderee + Dice ;
  4. apres chaque epoque, mesure le F1 sur la validation ;
  5. garde le meilleur modele et l'historique dans le dossier --out.

Canaux d'entree possibles (--inputs) :
  bands        les 16 bandes
  bands+mag1c  les 16 bandes + la carte mag1c de la methode classique
  rgb+mag1c    bleu, vert, rouge + mag1c (l'entree du modele de l'article)
  mag1c        mag1c seul
  rgb          bleu, vert, rouge seuls (controle : doit echouer)

Modeles (--model) :
  mini      le U-Net ecrit a la main, entraine de zero
  resnet34  U-Net a encodeur ResNet (--arch resnet18 ou resnet34), avec --strategy :
            all, frozen, first, last, lora, scratch (voir transfer.py)

Exemples :
    python train_seg.py --out ../runs/mini
    python train_seg.py --model resnet34 --strategy lora --out ../runs/tl_lora
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from mini_unet import MiniUNet
from transfer import TransferUNet, STRATEGIES


# Lit les options de la ligne de commande.
# Entree : aucune
# Sortie : les options
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train")
    p.add_argument("--out", default="../runs/unet_v1")
    p.add_argument("--inputs", default="bands",
                   choices=["bands", "bands+mag1c", "rgb+mag1c", "mag1c", "rgb",
                            "ratio", "ratio+mag1c"])
    p.add_argument("--model", default="mini", choices=["mini", "resnet34"],
                   help="mini = U-Net ecrit a la main ; resnet34 = encodeur pre-entraine")
    p.add_argument("--strategy", default="all", choices=STRATEGIES,
                   help="pour resnet34 : ce qu'on laisse apprendre dans l'encodeur")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--weights", default="imagenet", choices=["imagenet", "sentinel2", "none"],
                   help="poids pre-entraines (sentinel2 = SSL4EO, impose --arch resnet18)")
    p.add_argument("--arch", default="resnet34", choices=["resnet34", "resnet18"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=32, help="filtres du 1er etage")
    p.add_argument("--pos-weight", type=float, default=10.0,
                   help="poids des pixels de methane dans la BCE")
    p.add_argument("--prior", type=float, default=0.01,
                   help="probabilite de depart de la sortie")
    p.add_argument("--no-bn", action="store_true", help="sans batch normalization")
    p.add_argument("--dropout", type=float, default=0.0,
                   help="dropout au fond du mini U-Net (0 = aucun)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--no-augment", action="store_true", help="sans augmentation")
    p.add_argument("--frac", type=float, default=1.0, help="part de l'entrainement utilisee")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0, help="initialisation, ordre des tuiles")
    p.add_argument("--split-seed", type=int, default=0,
                   help="tirage des survols de validation (fixe : meme validation pour tous)")
    p.add_argument("--loss", default="bce_dice", choices=["bce_dice", "focal_tversky"])
    p.add_argument("--init", default=None,
                   help="mini U-Net : poids d'un pre-entrainement auto-supervise (encoder.pt)")
    p.add_argument("--init-frozen", action="store_true",
                   help="avec --init : geler la descente (down1..4, bottom), n'apprendre que la remontee")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


# Liste les tuiles pretes (on ignore un fichier encore en cours d'ecriture).
# Entree : dossier des .npz
# Sortie : liste triee de chemins
def list_tiles(folder):
    now = time.time()
    return sorted(str(f) for f in Path(folder).glob("*.npz")
                  if now - f.stat().st_mtime > 30)


# Separe les tuiles par survol : toutes les tuiles d'un meme survol vont du
# meme cote, sinon le modele serait evalue sur des images presque deja vues.
# Entree : liste de fichiers, part de validation, graine
# Sortie : (fichiers d'entrainement, fichiers de validation)
def split_by_survol(files, val_frac, seed):
    survol = lambda f: Path(f).name.split("_")[0]
    names = sorted({survol(f) for f in files})
    np.random.default_rng(seed).shuffle(names)
    val_names = set(names[:max(1, round(len(names) * val_frac))])
    train = [f for f in files if survol(f) not in val_names]
    val = [f for f in files if survol(f) in val_names]
    return train, val


# Construit le tableau d'entree d'une tuile selon les canaux demandes.
# mag1c a des valeurs tres etalees (de 0 a plusieurs milliers) : on met les
# valeurs negatives a 0 et on prend le logarithme pour resserrer l'echelle.
# Entree : le fichier .npz ouvert, le nom du jeu de canaux
# Sortie : tableau (C, H, W) en float32
def build_input(d, inputs):
    parts = []
    if inputs.startswith("bands"):
        parts.append(np.nan_to_num(d["cube"].astype(np.float32)))
    if inputs.startswith("ratio"):
        # chaque pixel divise par sa propre moyenne sur les bandes : l'albedo (un
        # facteur commun a toutes les bandes) disparait, il ne reste que la forme du spectre
        c = np.nan_to_num(d["cube"].astype(np.float32))
        parts.append(c / np.maximum(c.mean(0, keepdims=True), 1e-3))
    if inputs.startswith("rgb"):
        vis = np.where(d["wl"] < 700)[0]
        parts.append(np.nan_to_num(d["cube"][vis].astype(np.float32)))
    if "mag1c" in inputs:
        m = np.nan_to_num(d["mag1c"].astype(np.float32))
        parts.append(np.log1p(np.clip(m, 0, None))[None])
    return np.concatenate(parts, 0)


# Moyenne et ecart-type de chaque canal, calcules sur l'entrainement seulement.
# Entree : fichiers d'entrainement, jeu de canaux, nombre max de tuiles lues
# Sortie : (moyennes, ecarts-types)
def channel_stats(files, inputs, max_tiles=60):
    s = sq = None
    n = 0
    # tirage au hasard (fixe) : les premieres tuiles par ordre alphabetique
    # viennent toutes des memes dates et ne representent pas l'ensemble
    files = list(np.random.default_rng(0).permutation(files))
    for f in files[:max_tiles]:
        x = build_input(np.load(f), inputs)
        x = x.reshape(x.shape[0], -1).astype(np.float64)
        s = x.sum(1) if s is None else s + x.sum(1)
        sq = (x ** 2).sum(1) if sq is None else sq + (x ** 2).sum(1)
        n += x.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(sq / n - mean ** 2, 1e-8))
    return mean.astype(np.float32), std.astype(np.float32)


class Tiles(Dataset):
    """Donne au reseau une tuile normalisee et son masque."""

    # Entree : fichiers, jeu de canaux, moyennes, ecarts-types, augmentation
    # Sortie : pour un indice, (entree (C,H,W), masque (1,H,W))
    def __init__(self, files, inputs, mean, std, augment=False):
        self.files, self.inputs, self.augment = files, inputs, augment
        self.mean, self.std = mean[:, None, None], std[:, None, None]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        x = (build_input(d, self.inputs) - self.mean) / self.std
        y = d["mask"].astype(np.float32)[None]
        if self.augment:
            # un panache retourne ou tourne reste un panache
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y)))


# La perte : BCE ponderee (chaque pixel) + Dice (recouvrement du panache).
# pos_weight > 1 fait payer plus cher l'oubli d'un pixel de methane que
# l'erreur sur un pixel de fond : c'est la reponse au desequilibre des classes.
# Entree : scores (N,1,H,W), masque (N,1,H,W), poids des pixels de methane
# Sortie : un nombre, a rendre le plus petit possible
def bce_dice_loss(logits, target, pos_weight):
    w = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=w)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return bce + dice


# Focal-Tversky : le Tversky (alpha=0.3 sur les fausses alertes, beta=0.7 sur les
# oublis) punit davantage les panaches manques ; calcule tuile par tuile, puis
# eleve a la puissance 0.75 pour insister sur les tuiles mal predites.
# A cela s'ajoute une BCE ponderee pour garder un gradient stable.
# Entree : scores, masque, poids des pixels de methane
# Sortie : un nombre
def focal_tversky_loss(logits, target, pos_weight, alpha=0.3, beta=0.7, gamma=0.75):
    w = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=w)
    p = torch.sigmoid(logits)
    tp = (p * target).sum((1, 2, 3))
    fp = (p * (1 - target)).sum((1, 2, 3))
    fn = ((1 - p) * target).sum((1, 2, 3))
    tv = (tp + 1) / (tp + alpha * fp + beta * fn + 1)
    has = target.sum((1, 2, 3)) > 0                 # tuiles avec panache
    ft = ((1 - tv) ** gamma)[has].mean() if has.any() else logits.sum() * 0
    return bce + ft + 0.1 * (p.mean())              # petit frein contre les fausses alertes


# Mesure le modele : on compte vrais positifs, fausses alertes et fuites
# manquees sur tous les pixels, pour plusieurs seuils de decision.
# Entree : modele, chargeur de donnees, appareil
# Sortie : dictionnaire (F1, precision, rappel au seuil 0.5 ; meilleur seuil)
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    thresholds = torch.tensor([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    tp, fp, fn = (torch.zeros(len(thresholds), dtype=torch.float64) for _ in range(3))
    for x, y in loader:
        p = torch.sigmoid(model(x.to(device)).float()).cpu()
        for k, t in enumerate(thresholds):
            pred = (p > t).float()
            tp[k] += (pred * y).sum()
            fp[k] += (pred * (1 - y)).sum()
            fn[k] += ((1 - pred) * y).sum()
    f1 = 2 * tp / torch.clamp(2 * tp + fp + fn, min=1)
    k5, kb = 5, int(torch.argmax(f1))
    prec = (tp[k5] / max(tp[k5] + fp[k5], 1)).item()
    rec = (tp[k5] / max(tp[k5] + fn[k5], 1)).item()
    return {"f1": f1[k5].item(), "precision": prec, "recall": rec,
            "best_f1": f1[kb].item(), "best_threshold": thresholds[kb].item()}


# Programme principal : prepare les donnees, entraine, mesure, sauvegarde.
# Entree : les options
# Sortie : aucune (ecrit best.pt, history.json, norm.npz, split.json, options.json)
def main(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    files = list_tiles(a.data)
    train_files, val_files = split_by_survol(files, a.val_frac, a.split_seed)
    if a.frac < 1:
        k = max(1, round(len(train_files) * a.frac))
        train_files = sorted(np.random.default_rng(a.seed).permutation(train_files)[:k].tolist())
    print(f"{len(files)} tuiles -> {len(train_files)} entrainement / "
          f"{len(val_files)} validation | {device}")
    print(f"entree={a.inputs} pos_weight={a.pos_weight} prior={a.prior} "
          f"bn={not a.no_bn} dropout={a.dropout} augment={not a.no_augment} "
          f"lr={a.lr} weight_decay={a.weight_decay} base={a.base}")

    mean, std = channel_stats(train_files, a.inputs)
    np.savez(out / "norm.npz", mean=mean, std=std)
    (out / "split.json").write_text(json.dumps({"train": train_files, "val": val_files}))
    (out / "options.json").write_text(json.dumps(vars(a), indent=1))

    dl_train = DataLoader(Tiles(train_files, a.inputs, mean, std, not a.no_augment),
                          batch_size=a.batch, shuffle=True, num_workers=a.workers,
                          pin_memory=True, drop_last=len(train_files) > a.batch)
    dl_val = DataLoader(Tiles(val_files, a.inputs, mean, std),
                        batch_size=a.batch, num_workers=a.workers, pin_memory=True)

    if a.model == "mini":
        model = MiniUNet(n_bands=len(mean), base=a.base, batchnorm=not a.no_bn,
                         prior=a.prior, dropout=a.dropout).to(device)
        note = "mini U-Net"
        if a.init:
            # Poids venant du pre-entrainement auto-supervise sur des tuiles sans etiquette.
            # On reprend tout sauf la tete (elle reconstruisait des bandes, ici elle
            # predit un masque). Si l'entree a des canaux en plus (mag1c), les poids de
            # la 1re convolution sont completes par des zeros pour ces canaux.
            sd = torch.load(a.init, map_location="cpu")
            own = model.state_dict()
            keep = {}
            for k, v in sd.items():
                if k.startswith("head") or k not in own:
                    continue
                if own[k].shape == v.shape:
                    keep[k] = v
                elif v.dim() == 4 and own[k].shape[0] == v.shape[0] and own[k].shape[1] > v.shape[1]:
                    w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; keep[k] = w
            model.load_state_dict(keep, strict=False)
            print(f"init : {len(keep)} / {len(own)} tenseurs repris de {a.init}")
            note += f" | init auto-supervise ({len(keep)} tenseurs)"
            if a.init_frozen:
                for part in [model.down1, model.down2, model.down3, model.down4, model.bottom]:
                    for q in part.parameters():
                        q.requires_grad = False
                note += " | descente gelee"
        groups = [{"params": [q for q in model.parameters() if q.requires_grad], "lr": a.lr}]
        n_total = sum(q.numel() for q in model.parameters())
        n_train = sum(q.numel() for q in model.parameters() if q.requires_grad)
    else:
        weights = None if a.weights == "none" else a.weights
        band_wl = None
        if weights == "sentinel2":
            assert a.inputs.split("+")[0] in ("bands", "ratio"), "sentinel2 : bandes ou ratio"
            band_wl = [float(x) for x in np.load(train_files[0])["wl"]]
        model = TransferUNet(len(mean), a.strategy, a.prior, a.lora_rank, weights,
                             a.arch, band_wl).to(device)
        new_params, old_params = model.param_groups()
        # les poids neufs (decodeur, 1re couche, LoRA) apprennent au taux normal ;
        # les poids d'ImageNet qu'on ajuste bougent 10 fois plus doucement
        groups = [{"params": new_params, "lr": a.lr}]
        if old_params:
            groups.append({"params": old_params, "lr": a.lr / 10})
        c = model.count()
        n_total, n_train = c["total"], c["trainable"]
        note = (f"{a.arch} strategie={a.strategy} | encodeur ajuste a "
                f"{100 * c['encoder_trainable'] / c['encoder']:.1f} %")
    optimizer = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups],
        total_steps=a.epochs * len(dl_train))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    print(f"{len(mean)} canaux en entree | {note} | "
          f"{n_train:,} parametres entraines sur {n_total:,}".replace(",", " "))
    (out / "model.json").write_text(json.dumps(
        {"model": a.model, "strategy": a.strategy, "inputs": a.inputs,
         "params_total": n_total, "params_trainable": n_train,
         "n_train": len(train_files), "n_val": len(val_files)}))

    history, best = [], -1.0
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for x, y in dl_train:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                logits = model(x)
            loss = (focal_tversky_loss if a.loss == "focal_tversky" else bce_dice_loss)(
                logits.float(), y, a.pos_weight)
            scaler.scale(loss).backward()      # retropropagation
            scaler.step(optimizer)             # mise a jour des poids
            scaler.update()
            scheduler.step()                   # le taux d'apprentissage monte puis redescend
            total += loss.item() * x.size(0)
            seen += x.size(0)

        m = evaluate(model, dl_val, device)
        history.append({"epoch": epoch, "train_loss": total / seen, **m})
        (out / "history.json").write_text(json.dumps(history, indent=1))
        star = ""
        if m["best_f1"] > best:
            best = m["best_f1"]
            torch.save(model.state_dict(), out / "best.pt")
            star = " *"
        print(f"epoque {epoch:3d} | perte {total / seen:.4f} | val F1 {m['f1']:.3f} "
              f"(P {m['precision']:.2f} R {m['recall']:.2f}) | meilleur seuil "
              f"{m['best_threshold']:.1f} -> F1 {m['best_f1']:.3f} | "
              f"{time.time() - t0:.0f}s{star}", flush=True)

    print("meilleur F1 de validation :", round(best, 4), "->", out)


if __name__ == "__main__":
    main(get_args())