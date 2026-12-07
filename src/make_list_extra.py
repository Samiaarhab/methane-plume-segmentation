"""Choisit des tuiles d'entrainement supplementaires, en excluant celles deja presentes.

Deux modes :
  --sel selection.csv : memes groupes equilibres (faible/moyen/fort/sans) que les 500 premieres
  sans --sel          : moitie Train1 (1141 tuiles avec panache sur 1143), moitie Train3
                        (aucun panache) : equilibre avec/sans garanti par construction,
                        sans avoir besoin des masques ; une requete d'API par depot
Entree : --have dossier des tuiles deja la, --train total voulu, --out csv ; token dans HF_TOKEN
Sortie : csv (repo, tile, split=train_extra) des tuiles A AJOUTER
"""
import argparse, os, random
from pathlib import Path
import pandas as pd
p = argparse.ArgumentParser()
p.add_argument("--sel", default=None); p.add_argument("--have", required=True)
p.add_argument("--train", type=int, default=1700); p.add_argument("--out", required=True)
a = p.parse_args()
have = {f.stem for f in Path(a.have).glob("*.npz")}
need = max(0, a.train - len(have))
if a.sel and Path(a.sel).exists():
    sel = pd.read_csv(a.sel).drop_duplicates("tile")
    rest = sel[~sel["tile"].isin(have)].copy()
    if "groupe" in rest.columns:
        rest["rang"] = rest.groupby("groupe").cumcount()
        rest = rest.sort_values(["rang", "groupe"])
    add = rest.head(need)[["repo", "tile"]]
    mode = "selection.csv"
else:
    from huggingface_hub import HfApi
    api, tok, parts = HfApi(), os.environ.get("HF_TOKEN") or None, []
    for repo in ["previtus/STARCOP_allbands_Train1", "previtus/STARCOP_allbands_Train3"]:
        names = sorted(e.path for e in api.list_repo_tree(repo, repo_type="dataset", token=tok)
                       if e.path.startswith("ang") and e.path not in have)
        random.Random(0).shuffle(names)
        parts.append(pd.DataFrame({"repo": repo, "tile": names[:need // 2]}))
    add = pd.concat(parts)
    mode = "moitie Train1 (panache) / moitie Train3 (fond)"
add = add.assign(split="train_extra")
add.to_csv(a.out, index=False)
print(f"{len(have)} deja la, {len(add)} a ajouter ({mode}) -> {a.out}")
print(add.groupby("repo").size().to_string())
