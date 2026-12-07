"""Copie les tuiles 125 bandes d'un dossier en 16 bandes (bands.json) dans un autre.
Entree : dossier source, dossier destination ; bands.json dans le meme dossier que ce script
Sortie : un .npz par tuile, memes masque, mag1c et noms de fichier
"""
import json, sys, numpy as np
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(exist_ok=True)
bands = json.load(open(Path(__file__).with_name("bands.json")))["bands"]
n = 0
for f in sorted(src.glob("*.npz")):
    if (dst / f.name).exists(): continue
    d = np.load(f); wl = d["wl"]
    idx = [int(np.argmin(np.abs(wl - b))) for b in bands]
    np.savez(dst / f.name, cube=d["cube"][idx], mask=d["mask"], mag1c=d["mag1c"], wl=wl[idx]); n += 1
print(f"{n} tuiles converties -> {dst} ({len(bands)} bandes)")
