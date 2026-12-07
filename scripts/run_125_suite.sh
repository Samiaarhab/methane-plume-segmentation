#!/bin/bash
# Suite corrigee de la nuit. Les telechargements en plus avaient echoue (mauvais chemin) ;
# ils sont relances a cote (session tmux dlx2, Train3 d'abord). Ce script :
#  1. pre-entraine (auto-supervise) des que les 400 tuiles de Train3 sont la, pendant la fin de A
#  2. attend la fin de A (results_test_125.csv) et des 800 tuiles en plus
#  3. B : 1300 tuiles, avec et sans mag1c, les deux en parallele, 40 epoques
#     (1300 x 40 = meme nombre de pas que 500 x 100 : budget de calcul egal)
#  4. C : trois affinages depuis le pre-entrainement, sur les 500 tuiles, 40 epoques
#  5. evaluation sur le test -> results_test_more.csv
# Les runs s'appellent q1300_* et qssl_* (les noms p500/p1300/pssl sont bloques pour que
# l'ancienne chaine ne les lance pas).
EPOCHS=${1:-40}; DATA=/workspace/data
export HF_HOME=/workspace/hf_cache
cd /workspace/projet/src; mkdir -p ../logs ../runs
n() { ls $1/*.npz 2>/dev/null | wc -l; }
run() {   # run <nom> <dossier> <workers> <options...>
  name=$1; data=$2; w=$3; shift 3
  if [ -f ../runs/$name/done ]; then echo "deja fait : $name"; return; fi
  echo "$(date +%H:%M:%S) depart : $name"
  ( python train_seg.py --data $data --out ../runs/$name --epochs $EPOCHS --workers $w "$@" \
      > ../logs/$name.log 2>&1 && touch ../runs/$name/done ) &
}
M="--model mini --loss focal_tversky"

# 1. pre-entrainement des que Train3 est complet
while [ "$(n $DATA/ssl400)" -lt 400 ] && tmux has-session -t dlx2 2>/dev/null; do
  echo "$(date +%H:%M:%S) train3 $(n $DATA/ssl400)/400 | +800 $(n $DATA/train_extra)/800 | A $(ls ../runs/p125_*/done 2>/dev/null | wc -l)/14"; sleep 300
done
if [ ! -f ../runs/ssl_pretrain/encoder.pt ] && [ "$(n $DATA/ssl400)" -ge 100 ]; then
  echo "$(date +%H:%M:%S) pre-entrainement auto-supervise sur $(n $DATA/ssl400) tuiles"
  python pretrain_ssl.py --data $DATA/ssl400 --out ../runs/ssl_pretrain --epochs 25 --workers 4 > ../logs/ssl_pretrain.log 2>&1
  tail -n 2 ../logs/ssl_pretrain.log
fi

# 2. attendre A et les 800 tuiles
while [ ! -f ../results_test_125.csv ] || tmux has-session -t dlx2 2>/dev/null; do
  echo "$(date +%H:%M:%S) attente : A $(ls ../runs/p125_*/done 2>/dev/null | wc -l)/14 evalue=$([ -f ../results_test_125.csv ] && echo oui || echo non) | +800 $(n $DATA/train_extra)/800"; sleep 300
done
mkdir -p $DATA/train_1300 && ln -sf $DATA/train/*.npz $DATA/train_1300/ && ln -sf $DATA/train_extra/*.npz $DATA/train_1300/ 2>/dev/null
echo "$(date +%H:%M:%S) 500 = $(n $DATA/train) | 1300 = $(n $DATA/train_1300) | train3 = $(n $DATA/ssl400)"

# 3. B : plus de donnees
run q1300_m_pw1    $DATA/train_1300 4 $M --inputs bands+mag1c --pos-weight 1
run q1300_m_b_pw3  $DATA/train_1300 4 $M --inputs bands --pos-weight 3
wait

# 4. C : affinages depuis le pre-entrainement
I=../runs/ssl_pretrain/encoder.pt
if [ -f $I ]; then
  run qssl_b_all     $DATA/train 4 $M --inputs bands --pos-weight 3 --init $I
  run qssl_b_frozen  $DATA/train 4 $M --inputs bands --pos-weight 3 --init $I --init-frozen
  run qssl_bm_all    $DATA/train 4 $M --inputs bands+mag1c --pos-weight 1 --init $I
  wait
fi

# 5. evaluation
echo "$(date +%H:%M:%S) evaluation sur le test"
TEST_DIR=$DATA/test python eval_test.py ../runs/q1300_* ../runs/qssl_* 2>&1 | grep -v -i warn
mv -f ../results_test.csv ../results_test_more.csv
echo "$(date +%H:%M:%S) TERMINE"
grep -H "meilleur F1" ../logs/q*.log
