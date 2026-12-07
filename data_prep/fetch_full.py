"""Telecharge les tuiles STARCOP avec leurs 125 bandes, plusieurs a la fois.

Pour la serveur de calcul : meme format .npz que le jeu a 16 bandes (cube float16,
masque, mag1c, longueurs d'onde), mais avec toutes les bandes. Plusieurs tuiles
sont telechargees en parallele, car un seul telechargement ne sature pas la
connexion (le serveur de depart plafonnait a 4-5 fichiers par seconde).

La liste des tuiles vient d'un fichier CSV (colonnes repo, tile, split), pour
retrouver EXACTEMENT les memes tuiles que dans le jeu a 16 bandes : la comparaison
16 bandes contre 125 bandes n'a de sens que sur les memes images.

Pourquoi pas snapshot_download : il relit la liste COMPLETE du depot (147 000 fichiers
par depot, soit plus de 100 pages d'API) a chaque tuile. Hugging Face plafonne un compte
gratuit a 1 000 requetes d'API et 5 000 requetes de fichiers par fenetre de 5 minutes :
on tombait en erreur 429. Ici : UNE requete d'API par tuile (le contenu de son seul dossier),
puis un telechargement direct par fichier, avec attente automatique si on est limite.

Entree : --csv liste.csv --out dossier [--threads 4] [--min-free-gb 15] ; le token est lu dans HF_TOKEN
Sortie : <out>/train/<tuile>.npz et <out>/test/<tuile>.npz
Un fichier deja present est saute : on peut relancer apres une coupure.
"""
import argparse, os, re, shutil, sys, threading, time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


# Entree : la ligne de commande
# Sortie : les options
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="colonnes repo, tile, split")
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4, help="tuiles telechargees en parallele")
    p.add_argument("--min-free-gb", type=float, default=15)
    p.add_argument("--bands", default=None,
                   help="fichier bands.json : ne telecharger que ces bandes (nm), 16 au lieu de 125")
    return p.parse_args()


# Convertit un dossier de tuile telecharge en un .npz (toutes les bandes).
# Entree : dossier des TIFF, chemin du .npz final
# Sortie : nombre de pixels de panache
def convert_tile(d, dst):
    import rasterio
    bands = {int(re.search(r"_(\d+)nm", f.name).group(1)): f
             for f in d.glob("TOA_AVIRIS_*nm.tif")}
    wl = sorted(bands)
    cube = np.stack([rasterio.open(bands[w]).read(1) for w in wl]).astype(np.float16)
    mask = rasterio.open(d / "labelbinary.tif").read(1).astype(np.uint8)
    mag = rasterio.open(d / "mag1c.tif").read(1).astype(np.float32)
    part = Path(str(dst) + ".part")                      # ecrit a cote, puis renomme
    with open(part, "wb") as f:
        np.savez(f, cube=cube, mask=mask, mag1c=mag, wl=np.array(wl))
    os.replace(part, dst)
    return int(mask.sum())


BASE = os.environ.get("HF_BASE", "https://huggingface.co")
TOKEN = os.environ.get("HF_TOKEN", "")


# Liste les fichiers utiles d'une tuile : une seule requete d'API, sur son dossier.
# Entree : depot, nom de la tuile
# Sortie : chemins des fichiers a telecharger (les bandes, le masque, mag1c)
def list_tile_files(repo, tile, bands=None):
    from huggingface_hub import HfApi
    names = [e.path for e in HfApi().list_repo_tree(repo, path_in_repo=tile, repo_type="dataset",
                                                     token=TOKEN or None)]
    keep = [p for p in names if re.search(r"/(TOA_AVIRIS_\d+nm|labelbinary|mag1c)\.tif$", p)]
    if not any("labelbinary" in p for p in keep) or sum("TOA_AVIRIS" in p for p in keep) < 100:
        raise RuntimeError(f"tuile incomplete : {len(keep)} fichiers utiles")
    if bands:                                             # la bande la plus proche de chaque cible
        toa = {int(re.search(r"_(\d+)nm", p).group(1)): p for p in keep if "TOA_AVIRIS" in p}
        wl = np.array(sorted(toa))
        chosen = {toa[int(wl[np.argmin(np.abs(wl - b))])] for b in bands}
        keep = sorted(chosen) + [p for p in keep if "TOA_AVIRIS" not in p]
    return keep


# Telecharge un fichier, et patiente si Hugging Face repond "trop de requetes".
# Entree : depot, chemin dans le depot, destination
# Sortie : rien
def fetch_file(repo, path, dest):
    url = f"{BASE}/datasets/{repo}/resolve/main/{path}"
    for attempt in range(10):
        r = requests.get(url, headers={"Authorization": f"Bearer {TOKEN}"} if TOKEN else {},
                         stream=True, timeout=120)
        if r.status_code == 429:                          # limite atteinte : on attend la fin de la fenetre
            wait = int(r.headers.get("Retry-After", 30)) + 2
            print(f"  429 (limite) : pause {wait} s", flush=True)
            r.close(); time.sleep(wait); continue
        r.raise_for_status()
        part = Path(str(dest) + ".part")
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        os.replace(part, dest)
        return
    raise RuntimeError(f"echec apres 10 essais : {path}")


# Telecharge une tuile (dans un dossier temporaire a elle) et la convertit.
# Entree : depot, tuile, fichier de sortie, dossier temporaire racine
# Sortie : (tuile, nombre de pixels de panache)
def one_tile(repo, tile, dst, tmp_root, bands=None):
    tmp = tmp_root / tile
    for attempt in range(3):                              # le reseau peut flancher
        try:
            (tmp / tile).mkdir(parents=True, exist_ok=True)
            paths = list_tile_files(repo, tile, bands)
            with ThreadPoolExecutor(8) as pool:           # les fichiers d'une tuile, en parallele
                list(pool.map(lambda p: fetch_file(repo, p, tmp / p), paths))
            n = convert_tile(tmp / tile, dst)
            shutil.rmtree(tmp, ignore_errors=True)
            return tile, n
        except Exception as e:
            shutil.rmtree(tmp, ignore_errors=True)
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def main(a):
    df = pd.read_csv(a.csv)
    bands = None
    if a.bands:
        import json
        bands = json.load(open(a.bands))["bands"]
        print(f"{len(bands)} bandes seulement :", bands)
    out = Path(a.out)
    for s in df["split"].unique():
        (out / s).mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR", "/tmp")) / "starcop_full"
    tmp_root.mkdir(parents=True, exist_ok=True)

    todo = [(r.repo, r.tile, out / r.split / f"{r.tile}.npz") for r in df.itertuples()
            if not (out / r.split / f"{r.tile}.npz").exists()]
    print(f"{len(df)} tuiles dans la liste, {len(todo)} a telecharger, "
          f"{a.threads} en parallele", flush=True)

    t0, done, failed = time.time(), 0, []
    lock = threading.Lock()
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {}
        it = iter(todo)

        def submit_next():
            s = os.statvfs(out)
            if s.f_bavail * s.f_frsize / 1e9 < a.min_free_gb:
                return False
            nxt = next(it, None)
            if nxt is None:
                return False
            futs[ex.submit(one_tile, nxt[0], nxt[1], nxt[2], tmp_root, bands)] = nxt[1]
            return True

        for _ in range(a.threads):
            submit_next()
        while futs:
            for f in as_completed(list(futs)):
                tile = futs.pop(f)
                try:
                    f.result(); done += 1
                except Exception as e:
                    failed.append(tile); print("ECHEC", tile, type(e).__name__, str(e)[:80], flush=True)
                if done % 10 == 0 and done:
                    rate = done / (time.time() - t0)
                    print(f"{done}/{len(todo)} | {rate * 60:.1f} tuiles/min | "
                          f"reste ~{(len(todo) - done) / max(rate, 1e-9) / 60:.0f} min", flush=True)
                submit_next()
                break
    print(f"termine : {done} tuiles, {len(failed)} echecs")
    if failed:
        print("relance la meme commande : les tuiles deja faites sont sautees")
        sys.exit(1)


if __name__ == "__main__":
    main(get_args())
