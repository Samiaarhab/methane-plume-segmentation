#!/bin/bash
# Prepare la serveur de calcul : verifie le materiel, installe les bibliotheques,
# teste le token Hugging Face, puis lance le telechargement des tuiles a 125 bandes
# dans une session tmux (il continue meme si tu fermes la fenetre).
# A lancer depuis le dossier qui contient fetch_full.py, liste_tuiles.csv et src/.
# Entree : dossier de donnees (defaut /workspace/data)
# Sortie : tuiles dans <data>/train et <data>/test, suivi dans dl.log
DATA=${1:-/workspace/data}
cd "$(dirname "$0")"

echo "=== 1. materiel ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "STOP : pas de GPU visible"; exit 1; }
echo "coeurs : $(nproc) | RAM : $(free -g | awk '/Mem:/{print $2}') Go"
mkdir -p "$DATA"
FREE=$(df -BG "$DATA" | awk 'NR==2{gsub("G","",$4); print $4}')
echo "disque libre sur $DATA : ${FREE} Go"
[ "$FREE" -lt 80 ] && { echo "STOP : il faut au moins 80 Go libres (le jeu fait ~55 Go). Agrandis le volume."; exit 1; }
for f in fetch_full.py liste_tuiles.csv src/train_seg.py src/transfer.py src/mini_unet.py; do
  [ -f "$f" ] || { echo "STOP : il manque $f"; exit 1; }
done

echo "=== 2. bibliotheques ==="
pip install --quiet huggingface_hub rasterio pandas segmentation-models-pytorch 2>&1 | tail -3
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux; }
python - <<'PY' || exit 1
import importlib
bad = []
for m in ["torch", "numpy", "pandas", "rasterio", "huggingface_hub", "segmentation_models_pytorch"]:
    try: importlib.import_module(m)
    except Exception as e: bad.append(m)
import torch
print("torch", torch.__version__, "| GPU :", torch.cuda.is_available())
if bad or not torch.cuda.is_available(): raise SystemExit(f"STOP : probleme avec {bad or 'CUDA'}")
PY

echo "=== 3. token Hugging Face ==="
if [ -z "$HF_TOKEN" ]; then
  read -s -p "Colle ton token (rien ne s'affiche), puis Entree : " HF_TOKEN; echo
  export HF_TOKEN
fi
python - <<'PY' || exit 1
import os
from huggingface_hub import HfApi
t = os.environ.get("HF_TOKEN", "")
print("longueur", len(t), "| debut", t[:3])
try:
    print("compte :", HfApi().whoami(token=t)["name"])
    HfApi().list_repo_files("previtus/STARCOP_allbands_Eval", repo_type="dataset", token=t)
    print("acces au depot Eval : OK")
except Exception as e:
    raise SystemExit(f"STOP : {type(e).__name__} - le token est faux ou n'a pas acces au depot (il faut avoir accepte les conditions sur la page du jeu)")
PY

echo "=== 4. telechargement ==="
tmux kill-session -t dl 2>/dev/null
# le token passe par un fichier prive en memoire (lisible par toi seul), efface a la fin
( umask 077; printf '%s' "$HF_TOKEN" > /dev/shm/.hf_token )
tmux new -d -s dl 'export HF_TOKEN=$(cat /dev/shm/.hf_token); python fetch_full.py --csv liste_tuiles.csv --out '"$DATA"' --threads 4 2>&1 | tee dl.log; rm -f /dev/shm/.hf_token'
sleep 45
tail -n 4 dl.log
echo
echo "Suivi : tail -f $(pwd)/dl.log   (Ctrl-C pour quitter le suivi, le telechargement continue)"
