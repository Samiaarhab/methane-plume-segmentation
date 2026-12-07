"""Liste des tuiles de Train3 (aucun panache) pour le pre-entrainement auto-supervise.
Entree : --out fichier csv, --max nombre de tuiles ; token dans HF_TOKEN
Sortie : csv (repo, tile, split=ssl), une requete d'API en tout
"""
import argparse, os, random
import pandas as pd
from huggingface_hub import HfApi
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--max", type=int, default=1000)
a = p.parse_args()
repo = "previtus/STARCOP_allbands_Train3"
names = sorted(e.path for e in HfApi().list_repo_tree(repo, repo_type="dataset", token=os.environ.get("HF_TOKEN") or None)
               if e.path.startswith("ang"))
random.Random(0).shuffle(names)
pd.DataFrame({"repo": repo, "tile": names[:a.max], "split": "ssl"}).to_csv(a.out, index=False)
print(len(names), "tuiles dans Train3 ->", min(a.max, len(names)), "retenues ->", a.out)
