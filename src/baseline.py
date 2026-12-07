"""Diagnostic : le signal methane est-il encore dans nos 16 bandes ?

Avant d'accuser le reseau, on mesure ce qu'un detecteur LINEAIRE par pixel peut
faire sur les memes donnees. Trois scores sont compares sur les memes tuiles de
validation :

  mag1c          le filtre adapte fourni avec le jeu de donnees (125 bandes) ;
                 c'est la reference a battre
  filtre brut    le meilleur filtre lineaire possible sur nos 16 bandes brutes
  filtre ratio   le meme, mais apres avoir divise chaque pixel par son propre
                 spectre moyen : cela enleve l'albedo du sol et ne laisse que la
                 FORME du spectre, qui est ce qui porte l'absorption du methane

Le filtre est calcule en forme close (direction de Fisher, w = S^-1 (m1 - m0),
avec S la covariance du fond) sur les tuiles d'ENTRAINEMENT, puis applique aux
tuiles de VALIDATION. Aucun apprentissage iteratif, aucun reglage.

Lecture du resultat :
  filtre brut deja bon      -> l'information est la, c'est le reseau qui coince
  seul le filtre ratio bon  -> il faut normaliser chaque pixel avant le reseau
  les deux mauvais          -> le choix des 16 bandes a perdu le signal

Lancement :
    python baseline.py [dossier] [nb_tuiles]
"""
import sys
import numpy as np
from train_seg import list_tiles, split_by_survol

EPS = 1e-6


# Transforme un cube en tableau de pixels, dans l'espace de caracteristiques voulu.
# Entree : cube (C,H,W), le nom de l'espace
# Sortie : tableau (H*W, C) en float64
def features(cube, kind):
    x = np.nan_to_num(cube.astype(np.float64))
    if kind == "ratio":
        lx = np.log(np.clip(x, EPS, None))
        x = lx - lx.mean(axis=0, keepdims=True)          # forme du spectre, sans l'albedo
    return x.reshape(x.shape[0], -1).T


# Calcule le meilleur filtre lineaire separant panache et fond.
# Entree : les fichiers d'entrainement, le nom de l'espace de caracteristiques
# Sortie : (direction w, moyenne du fond)
def fit_filter(files, kind):
    n0 = n1 = 0
    s0 = s1 = None
    scat = None
    for f in files:
        d = np.load(f)
        X, y = features(d["cube"], kind), d["mask"].reshape(-1) > 0
        if s0 is None:
            c = X.shape[1]
            s0, s1, scat = np.zeros(c), np.zeros(c), np.zeros((c, c))
        bg = X[~y]
        s0 += bg.sum(0); n0 += len(bg)
        scat += bg.T @ bg
        if y.any():
            s1 += X[y].sum(0); n1 += int(y.sum())
    if n1 == 0:
        raise SystemExit("aucun pixel de panache dans les tuiles d'entrainement")
    m0, m1 = s0 / n0, s1 / n1
    cov = scat / n0 - np.outer(m0, m0)
    cov += np.eye(len(m0)) * np.trace(cov) / len(m0) * 1e-3      # stabilisation
    w = np.linalg.solve(cov, m1 - m0)
    return w / np.linalg.norm(w), m0


# Meilleur F1 global sur les pixels, en balayant le seuil.
# Entree : scores et verites de tous les pixels
# Sortie : (F1, seuil, precision, rappel)
def best_f1(score, truth):
    qs = np.quantile(score, np.linspace(0.90, 0.9999, 40))
    out = (0.0, 0.0, 0.0, 0.0)
    for t in qs:
        p = score >= t
        tp = float((p & truth).sum())
        if tp == 0:
            continue
        prec, rec = tp / p.sum(), tp / truth.sum()
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > out[0]:
            out = (f1, float(t), prec, rec)
    return out


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else "data/train"
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    files = list_tiles(data)
    tr, va = split_by_survol(files, 0.2, 0)
    rng = np.random.default_rng(0)
    tr = sorted(rng.permutation(tr)[:cap].tolist())
    va = sorted(rng.permutation(va)[:cap].tolist())
    print(f"{len(tr)} tuiles d'entrainement, {len(va)} de validation")

    frac = []
    for f in va:
        m = np.load(f)["mask"]
        frac.append(float((m > 0).mean()))
    print(f"pixels de panache en validation : {100 * np.mean(frac):.2f} % "
          f"({sum(x > 0 for x in frac)} tuiles sur {len(va)} en contiennent)")

    truth = np.concatenate([np.load(f)["mask"].reshape(-1) > 0 for f in va])
    print(f"\n{'score':<14}{'F1':>8}{'precision':>12}{'rappel':>9}")
    mg = np.concatenate([np.nan_to_num(np.load(f)["mag1c"]).reshape(-1) for f in va])
    f1, t, p, r = best_f1(mg, truth)
    print(f"{'mag1c':<14}{f1:8.3f}{p:12.3f}{r:9.3f}   (seuil {t:.1f})")
    del mg

    for kind in ["brut", "ratio"]:
        w, m0 = fit_filter(tr, kind)
        sc = np.concatenate([(features(np.load(f)["cube"], kind) - m0) @ w for f in va])
        f1, t, p, r = best_f1(sc, truth)
        print(f"{'filtre ' + kind:<14}{f1:8.3f}{p:12.3f}{r:9.3f}")
        del sc
