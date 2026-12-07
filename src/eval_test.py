"""Evalue chaque run sur les tuiles de TEST, avec le seuil choisi sur la validation.
Usage : python eval_test.py ../runs/nom1 ../runs/nom2 ...   -> ../results_test.csv
"""
import os, sys, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from train_seg import Tiles, list_tiles
from mini_unet import MiniUNet
from transfer import TransferUNet

TEST = os.environ.get("TEST_DIR", "data/test")
dev = "cuda" if torch.cuda.is_available() else "cpu"
files = sorted(str(f) for f in Path(TEST).glob("*.npz"))
rows = []
for run in map(Path, sys.argv[1:]):
    if not (run / "best.pt").exists():
        continue
    o = json.loads((run / "options.json").read_text())
    hist = json.loads((run / "history.json").read_text())
    best = max(hist, key=lambda h: h["best_f1"])
    nz = np.load(run / "norm.npz"); mean, std = nz["mean"], nz["std"]
    if o["model"] == "mini":
        m = MiniUNet(n_bands=len(mean), base=o["base"], batchnorm=not o["no_bn"],
                     prior=o["prior"], dropout=o["dropout"])
    else:
        wl = [float(x) for x in np.load(files[0])["wl"]] if o["weights"] == "sentinel2" else None
        w = None if o["weights"] == "none" else o["weights"]
        m = TransferUNet(len(mean), o["strategy"], o["prior"], o["lora_rank"], w, o["arch"], wl)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu")); m.to(dev).eval()
    dl = DataLoader(Tiles(files, o["inputs"], mean, std), batch_size=8, num_workers=4)
    tp = fp = fn = 0.0
    with torch.no_grad():
        for x, y in dl:
            pred = (torch.sigmoid(m(x.to(dev)).float()).cpu() > best["best_threshold"]).float()
            tp += (pred * y).sum().item(); fp += (pred * (1 - y)).sum().item()
            fn += ((1 - pred) * y).sum().item()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    rows.append((run.name, best["best_f1"], best["best_threshold"], f1,
                 tp / max(tp + fp, 1), tp / max(tp + fn, 1)))
    print(f"{run.name:<22} val {best['best_f1']:.3f} | test F1 {f1:.3f} (seuil {best['best_threshold']})")
with open("../results_test.csv", "w") as f:
    f.write("run,val_f1,seuil,test_f1,test_precision,test_recall\n")
    for r in rows: f.write(",".join(str(round(v, 4)) if not isinstance(v, str) else v for v in r) + "\n")
