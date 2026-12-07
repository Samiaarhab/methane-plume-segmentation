"""Moyenne de plusieurs modeles (graines) + retournements au test (TTA).

Pour chaque tuile, chaque modele predit sur les 8 versions retournees/tournees de
l'image ; on remet chaque prediction a l'endroit et on moyenne tout. Le seuil est
choisi sur la validation (commune aux graines), puis applique UNE fois au test.
Affiche aussi chaque modele seul, pour mesurer le gain de la moyenne.

Entree : python ensemble_tta.py ../runs/nom_s0 ../runs/nom_s1 ...   (TEST_DIR dans l'environnement)
Sortie : ../results_ensemble.csv
"""
import os, sys, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from train_seg import Tiles
from mini_unet import MiniUNet
from transfer import TransferUNet

TEST = os.environ.get("TEST_DIR", "data/test")
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load_run(run, test_files):
    o = json.loads((run / "options.json").read_text())
    nz = np.load(run / "norm.npz"); mean, std = nz["mean"], nz["std"]
    if o["model"] == "mini":
        m = MiniUNet(n_bands=len(mean), base=o["base"], batchnorm=not o["no_bn"],
                     prior=o["prior"], dropout=o["dropout"])
    else:
        wl = [float(x) for x in np.load(test_files[0])["wl"]] if o["weights"] == "sentinel2" else None
        w = None if o["weights"] == "none" else o["weights"]
        m = TransferUNet(len(mean), o["strategy"], o["prior"], o["lora_rank"], w, o["arch"], wl)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu")); m.to(dev).eval()
    return m, o["inputs"], mean, std


# Probabilites moyennes d'un modele sur une liste de tuiles, avec ou sans TTA.
# Sortie : tableau (N, H, W) float16 et masques (N, H, W) bool
def predict(m, files, inputs, mean, std, tta):
    dl = DataLoader(Tiles(files, inputs, mean, std), batch_size=4, num_workers=4)
    probs, masks = [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(dev); acc = torch.zeros_like(y, device=dev)
            views = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
            for k, flip in views:
                xv = torch.rot90(x, k, (2, 3)); xv = torch.flip(xv, (3,)) if flip else xv
                p = torch.sigmoid(m(xv).float())
                p = torch.flip(p, (3,)) if flip else p
                acc += torch.rot90(p, -k, (2, 3))
            probs.append((acc / len(views))[:, 0].half().cpu()); masks.append(y[:, 0].bool())
    return torch.cat(probs).numpy(), torch.cat(masks).numpy()


def f1_at(prob, truth, t):
    pr = prob >= t; tp = float((pr & truth).sum()); fp = float((pr & ~truth).sum()); fn = float((~pr & truth).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def best_threshold(prob, truth):
    ts = np.arange(0.05, 0.96, 0.05)
    return max(ts, key=lambda t: f1_at(prob, truth, t)[0])


if __name__ == "__main__":
    runs = [Path(r) for r in sys.argv[1:] if (Path(r) / "best.pt").exists()]
    if not runs:
        raise SystemExit("aucun run avec best.pt")
    test_files = sorted(str(f) for f in Path(TEST).glob("*.npz"))
    val_files = json.loads((runs[0] / "split.json").read_text())["val"]
    val_files = [f for f in val_files if Path(f).exists()]
    print(f"{len(runs)} modeles | {len(val_files)} tuiles de validation | {len(test_files)} de test")
    rows = []
    sum_v = sum_t = None
    for r in runs:
        m, inputs, mean, std = load_run(r, test_files)
        for tta in (False, True):
            pv, yv = predict(m, val_files, inputs, mean, std, tta)
            pt, yt = predict(m, test_files, inputs, mean, std, tta)
            t = best_threshold(pv.astype(np.float32), yv)
            f1, p, rc = f1_at(pt.astype(np.float32), yt, t)
            rows.append((r.name + (" +TTA" if tta else ""), t, f1, p, rc))
            print(f"{rows[-1][0]:<28} seuil {t:.2f} | test F1 {f1:.3f} (P {p:.2f} R {rc:.2f})", flush=True)
            if tta:
                sum_v = pv.astype(np.float32) if sum_v is None else sum_v + pv
                sum_t = pt.astype(np.float32) if sum_t is None else sum_t + pt
        del m; torch.cuda.empty_cache()
    pv, pt = sum_v / len(runs), sum_t / len(runs)
    t = best_threshold(pv, yv); f1, p, rc = f1_at(pt, yt, t)
    rows.append((f"ensemble {len(runs)} modeles +TTA", t, f1, p, rc))
    print(f"{rows[-1][0]:<28} seuil {t:.2f} | test F1 {f1:.3f} (P {p:.2f} R {rc:.2f})")
    with open("../results_ensemble.csv", "w") as f:
        f.write("modele,seuil,test_f1,test_precision,test_recall\n")
        for r in rows: f.write(",".join(str(round(v, 4)) if not isinstance(v, str) else v for v in r) + "\n")
