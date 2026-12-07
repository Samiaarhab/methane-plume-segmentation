import sys, json, csv
from pathlib import Path
import numpy as np
split = json.load(open(sys.argv[1]))
val_files = split["val"]
test_files = sorted(str(f) for f in Path(sys.argv[2]).glob("*.npz"))
T = np.unique(np.concatenate([[0.0], np.logspace(0, 4.7, 300)]))
def counts(files):
    hp = np.zeros(len(T) + 1); hn = np.zeros(len(T) + 1)
    for f in files:
        d = np.load(f)
        m = np.nan_to_num(d["mag1c"].astype(np.float32)).ravel()
        y = d["mask"].ravel() > 0
        k = np.searchsorted(T, m, side="left")
        hp += np.bincount(k[y], minlength=len(T) + 1)
        hn += np.bincount(k[~y], minlength=len(T) + 1)
    above = lambda h: h[::-1].cumsum()[::-1][1:]
    tp, fp = above(hp), above(hn)
    return tp, fp, hp.sum() - tp
f1 = lambda tp, fp, fn: 2 * tp / np.maximum(2 * tp + fp + fn, 1)
tp, fp, fn = counts(val_files)
kv = int(np.argmax(f1(tp, fp, fn)))
tpt, fpt, fnt = counts(test_files)
res = {"seuil_choisi_sur_val": T[kv], "val_f1": f1(tp, fp, fn)[kv], "test_f1": f1(tpt, fpt, fnt)[kv],
       "test_precision": tpt[kv] / max(tpt[kv] + fpt[kv], 1), "test_recall": tpt[kv] / max(tpt[kv] + fnt[kv], 1),
       "n_val": len(val_files), "n_test": len(test_files)}
for k, v in res.items(): print(f"{k:<22} {v:.4f}" if isinstance(v, float) else f"{k:<22} {v}")
with open("../results_mag1c_test.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(res.keys()); w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in res.values()])
