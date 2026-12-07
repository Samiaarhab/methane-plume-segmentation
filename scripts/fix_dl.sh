#!/bin/bash
# Relance les telechargements en plus avec le bon chemin, Train3 d'abord, sans ressaisir le token :
# il est lu dans l'environnement de la chaine qui tourne.
cd /workspace/projet || exit 1
for p in $(pgrep -f "bash run_125.sh"); do
  t=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -m1 '^HF_TOKEN=' | cut -d= -f2-)
  [ -n "$t" ] && HF_TOKEN=$t && break
done
if [ -z "$HF_TOKEN" ]; then read -s -p "Token Hugging Face introuvable, colle-le : " HF_TOKEN; echo; fi
echo "token : ${#HF_TOKEN} caracteres, debut ${HF_TOKEN:0:3}"
sed -i 's/,ssl$/,ssl400/' liste_train3.csv
echo "listes : $(($(wc -l < liste_train3.csv) - 1)) Train3, $(($(wc -l < liste_extra.csv) - 1)) en plus"
# bloquer B et C de l'ancienne chaine (elle saute les runs marques "done")
for r in p500_m_pw1 p500_m_b_pw3 p1300_m_pw1 p1300_m_b_pw3 pssl_b_all pssl_b_frozen pssl_bm_all; do mkdir -p runs/$r && touch runs/$r/done; done
( umask 077; printf '%s' "$HF_TOKEN" > /dev/shm/.hf_token3 )
tmux kill-session -t dlx2 2>/dev/null
tmux new -d -s dlx2 'export HF_TOKEN=$(cat /dev/shm/.hf_token3); cd /workspace/projet && python fetch_full.py --csv liste_train3.csv --out /workspace/data --threads 4 --min-free-gb 8 > logs/dl_train3.log 2>&1; python fetch_full.py --csv liste_extra.csv --out /workspace/data --threads 4 --min-free-gb 8 > logs/dl_extra.log 2>&1; rm -f /dev/shm/.hf_token3'
tmux kill-session -t runs2 2>/dev/null
tmux new -d -s runs2 "bash src/run_125_suite.sh 40 2>&1 | tee logs_serveur2.log"
sleep 60
echo "--- telechargement :"; tail -n 2 logs/dl_train3.log
echo "--- suite :"; tail -n 1 logs_serveur2.log
