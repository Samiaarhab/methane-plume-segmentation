"""Pre-entrainement auto-supervise du mini U-Net sur des tuiles SANS etiquette.

Idee : on cache au hasard une partie des bandes de chaque tuile, et le reseau doit
les reconstruire a partir des bandes restantes. Pour y arriver il doit apprendre
comment un spectre de sol "normal" est construit, en particulier le lien entre la
zone 2300 nm et ses voisines. C'est exactement ce qui fait ressortir un panache :
un pixel dont le 2300 ne correspond pas a ce que predisent les autres bandes.
Les tuiles de Train3 (aucun panache) conviennent parfaitement : de vrais spectres
AVIRIS, gratuits, sans annotation a faire.

Entree : --data dossier de .npz (cube, wl), --out dossier de sortie
Sortie : <out>/encoder.pt (poids du reseau sans la tete, a passer a train_seg.py --init),
         <out>/history.json (perte par epoque), et un repere : la perte d'une
         prediction "moyenne" vaut 1.0 (donnees normalisees), on doit descendre nettement sous.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from train_seg import Tiles, channel_stats, list_tiles
from mini_unet import MiniUNet


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--mask-frac", type=float, default=0.4, help="part des bandes cachees")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = list_tiles(a.data)
    if len(files) < a.batch:
        raise SystemExit(f"seulement {len(files)} tuiles dans {a.data}")
    mean, std = channel_stats(files, "bands")
    np.savez(out / "norm.npz", mean=mean, std=std)
    C = len(mean)
    dl = DataLoader(Tiles(files, "bands", mean, std, augment=True), batch_size=a.batch,
                    shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True)

    model = MiniUNet(n_bands=C, base=a.base, batchnorm=True, prior=None, dropout=0.0)
    model.head = nn.Conv2d(a.base, C, kernel_size=1)      # la tete reconstruit les C bandes
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    print(f"{len(files)} tuiles | {C} bandes | {a.epochs} epoques | cache {a.mask_frac:.0%} des bandes | {device}")

    hist = []
    for ep in range(1, a.epochs + 1):
        model.train(); tot, n, t0 = 0.0, 0, time.time()
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            m = (torch.rand(x.shape[0], C, 1, 1, device=device) < a.mask_frac).float()
            m[:, :, 0, 0][m[:, :, 0, 0].sum(1) == 0, 0] = 1.0      # au moins une bande cachee
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                pred = model(x * (1 - m))
            err = ((pred.float() - x) ** 2 * m).sum() / (m.sum() * x.shape[2] * x.shape[3])
            scaler.scale(err).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += err.item() * x.shape[0]; n += x.shape[0]
        hist.append({"epoch": ep, "loss": tot / n})
        print(f"epoque {ep:3d} | erreur de reconstruction {tot / n:.4f} (repere : 1.0) | {time.time() - t0:.0f}s", flush=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("head")},
                   out / "encoder.pt")
        (out / "history.json").write_text(json.dumps(hist))
    print("termine ->", out / "encoder.pt")


if __name__ == "__main__":
    main(get_args())
