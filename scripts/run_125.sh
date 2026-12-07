#!/bin/bash
# Programme de la nuit sur la serveur de calcul.
#  Tout a 125 bandes.
#  A. Memes 500 tuiles que le jeu a 16 bandes : avec et sans mag1c, graines, transfer
#     learning complet. Pendant ce temps, telechargement de 800 tuiles etiquetees en plus
#     (moitie Train1 avec panache, moitie Train3 sans) et de 400 tuiles de Train3.
#  B. 500 contre 1300 tuiles (plus de donnees). Les runs a 1300 tuiles sont lances un par
#     un : 87 Go de tuiles doivent rester dans le cache memoire (125 Go) pour aller vite.
#  C. Pre-entrainement auto-supervise sur Train3, puis affinage sur les 500.
#  D. Evaluation de tout sur le test, puis moyenne des graines + retournements.
# Entree : nombre d'epoques (defaut 100) ; PAR (defaut 3), WORKERS (defaut 4)
# Sortie : ../runs/*/, ../logs/*.log, ../results_test_125.csv, _more.csv, _ensemble.csv
EPOCHS=${1:-100}; PAR=${PAR:-3}; WORKERS=${WORKERS:-4}
DATA=${DATA:-/workspace/data}
export HF_HOME=/workspace/hf_cache
cd "$(dirname "$0")"; mkdir -p ../logs ../runs
[ -z "$HF_TOKEN" ] && [ -f /dev/shm/.hf_token ] && export HF_TOKEN=$(cat /dev/shm/.hf_token)
[ -z "$HF_TOKEN" ] && echo "ATTENTION : pas de token Hugging Face, les telechargements en plus seront sautes"

n() { ls $1/*.npz 2>/dev/null | wc -l; }
while [ "$(n $DATA/train)" -lt 500 ] || [ "$(n $DATA/test)" -lt 342 ]; do
  echo "$(date +%H:%M:%S) : train $(n $DATA/train)/500 | test $(n $DATA/test)/342 : on attend"; sleep 120
done
sleep 60
echo "$(date +%H:%M:%S) 842 tuiles a 125 bandes"

# Telechargements en plus (125 bandes), en parallele des entrainements, dans leur propre session
if [ -n "$HF_TOKEN" ]; then
  python make_list_extra.py --sel ../selection.csv --have $DATA/train --train 1300 --out ../liste_extra.csv
  python list_train3.py --out ../liste_train3.csv --max 400
  ( umask 077; printf '%s' "$HF_TOKEN" > /dev/shm/.hf_token2 )
  tmux kill-session -t dlx 2>/dev/null
  tmux new -d -s dlx 'export HF_TOKEN=$(cat /dev/shm/.hf_token2); cd '"$(pwd)"' && python fetch_full.py --csv ../liste_extra.csv --out '"$DATA"' --threads 4 --min-free-gb 8 > ../logs/dl_extra.log 2>&1; python fetch_full.py --csv ../liste_train3.csv --out '"$DATA"' --threads 4 --min-free-gb 8 > ../logs/dl_train3.log 2>&1; rm -f /dev/shm/.hf_token2'
  echo "$(date +%H:%M:%S) telechargements en plus lances (session tmux dlx, logs/dl_extra.log et dl_train3.log)"
  EXTRA=1
else
  echo "$(date +%H:%M:%S) pas de token : etapes B et C sautees"; EXTRA=0
fi

run() {   # run <nom> <dossier train> <options...>
  name=$1; data=$2; shift 2
  if [ -f ../runs/$name/done ]; then echo "deja fait : $name"; return; fi
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
  echo "$(date +%H:%M:%S) depart : $name"
  ( python train_seg.py --data $data --out ../runs/$name --epochs $EPOCHS --workers $WORKERS "$@" \
      > ../logs/$name.log 2>&1 && touch ../runs/$name/done ) &
}
D125=$DATA/train
M="--model mini --loss focal_tversky"
R="--model resnet34 --arch resnet18 --loss focal_tversky --pos-weight 3"

# A. 125 bandes
run p125_m_pw1      $D125 $M --inputs bands+mag1c --pos-weight 1
run p125_m_b_pw3    $D125 $M --inputs bands --pos-weight 3
run p125_m_pw1_s1   $D125 $M --inputs bands+mag1c --pos-weight 1 --seed 1
run p125_m_pw1_s2   $D125 $M --inputs bands+mag1c --pos-weight 1 --seed 2
run p125_m_b_pw3_s1 $D125 $M --inputs bands --pos-weight 3 --seed 1
run p125_scratch18  $D125 $R --inputs bands+mag1c --strategy scratch
for st in all first last lora; do
  run p125_s2_$st   $D125 $R --inputs bands+mag1c --weights sentinel2 --strategy $st
  run p125_in_$st   $D125 $R --inputs bands+mag1c --weights imagenet  --strategy $st
done
wait
echo "$(date +%H:%M:%S) 125 bandes termine -> evaluation sur le test"
TEST_DIR=$DATA/test python eval_test.py ../runs/p125_* 2>&1 | grep -v -i warn
mv -f ../results_test.csv ../results_test_125.csv

if [ "$EXTRA" = 1 ]; then
  echo "$(date +%H:%M:%S) attente des telechargements en plus"
  while tmux has-session -t dlx 2>/dev/null; do
    echo "$(date +%H:%M:%S) : +800 : $(n $DATA/train_extra)/$(($(wc -l < ../liste_extra.csv) - 1)) | train3 : $(n $DATA/ssl)/$(($(wc -l < ../liste_train3.csv) - 1))"; sleep 300
  done
  mkdir -p $DATA/train_1300 && ln -sf $DATA/train/*.npz $DATA/train_1300/ && ln -sf $DATA/train_extra/*.npz $DATA/train_1300/ 2>/dev/null
  echo "$(date +%H:%M:%S) 500 = $(n $DATA/train) | 1300 = $(n $DATA/train_1300) | train3 = $(n $DATA/ssl)"

  # B. Plus de donnees : d'abord les deux runs a 500 (en parallele), puis les deux a 1300 un par un
  run p500_m_pw1      $DATA/train      $M --inputs bands+mag1c --pos-weight 1
  run p500_m_b_pw3    $DATA/train      $M --inputs bands --pos-weight 3
  wait
  run p1300_m_pw1     $DATA/train_1300 $M --inputs bands+mag1c --pos-weight 1
  wait
  run p1300_m_b_pw3   $DATA/train_1300 $M --inputs bands --pos-weight 3
  wait

  # C. Pre-entrainement auto-supervise sur Train3, puis affinage sur les 500
  if [ "$(n $DATA/ssl)" -ge 100 ]; then
    python pretrain_ssl.py --data $DATA/ssl --out ../runs/ssl_pretrain --epochs 30 --workers $WORKERS > ../logs/ssl_pretrain.log 2>&1 && tail -2 ../logs/ssl_pretrain.log
    I=../runs/ssl_pretrain/encoder.pt
    run pssl_b_all     $DATA/train $M --inputs bands --pos-weight 3 --init $I
    run pssl_b_frozen  $DATA/train $M --inputs bands --pos-weight 3 --init $I --init-frozen
    run pssl_bm_all    $DATA/train $M --inputs bands+mag1c --pos-weight 1 --init $I
    wait
  fi
  echo "$(date +%H:%M:%S) B et C termines -> evaluation sur le test"
  TEST_DIR=$DATA/test python eval_test.py ../runs/p500_* ../runs/p1300_* ../runs/pssl_* 2>&1 | grep -v -i warn
  mv -f ../results_test.csv ../results_test_more.csv
fi

# D. Moyenne des graines + retournements, sur le modele principal a 125 bandes
echo "$(date +%H:%M:%S) moyenne des graines + retournements"
TEST_DIR=$DATA/test python ensemble_tta.py ../runs/p125_m_pw1 ../runs/p125_m_pw1_s1 ../runs/p125_m_pw1_s2 2>&1 | grep -v -i warn
echo "$(date +%H:%M:%S) TOUT EST TERMINE"
grep -H "meilleur F1" ../logs/p*.log
