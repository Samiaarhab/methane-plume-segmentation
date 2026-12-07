#!/bin/bash
# Suite v3. Meme contenu que run_125_suite.sh (B = plus de donnees, C = affinage depuis le
# pre-entrainement, evaluations), mais B et C demarrent des que LEURS entrees sont pretes
# au lieu d'attendre la fin des deux LoRA (les plus lents) :
#   C : pre-entrainement termine + s2_all, in_all, s2_first termines (CPU libere)
#   B : telechargements termines (session dlx2) + les trois memes runs termines
# L'attente des LoRA est deplacee juste avant la re-evaluation finale de A.
# A lancer UNIQUEMENT quand le pre-entrainement est fini (le script refuse sinon).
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

# garde : ne rien lancer tant que le pre-entrainement n'est pas termine
if pgrep -f pretrain_ssl.py > /dev/null; then
  echo "pre-entrainement encore en cours : rien lance. Relance quand il est fini."; exit 1
fi
EP=$(grep -c '^epoque' ../logs/ssl_pretrain.log 2>/dev/null)
if [ "${EP:-0}" -lt 25 ] || [ ! -f ../runs/ssl_pretrain/encoder.pt ]; then
  echo "pre-entrainement incomplet (${EP:-0}/25 epoques) : rien lance."; exit 1
fi
echo "$(date +%H:%M:%S) pre-entrainement OK ($EP epoques), v3 demarre"

lora_done() { for n in p125_s2_lora p125_in_lora; do [ -f ../runs/$n/done ] && [ ! -f ../runs/$n/done2 ] && return 1; done; return 0; }
a3_done() { for n in p125_s2_all p125_in_all p125_s2_first; do [ -f ../runs/$n/done ] || return 1; done; return 0; }

# C : trois affinages depuis le pre-entrainement (sur les 500 tuiles)
(
  while ! a3_done; do echo "$(date +%H:%M:%S) C attend la fin de s2_all / in_all / s2_first"; sleep 60; done
  I=../runs/ssl_pretrain/encoder.pt
  run qssl_b_all     $DATA/train 3 $M --inputs bands --pos-weight 3 --init $I
  run qssl_b_frozen  $DATA/train 3 $M --inputs bands --pos-weight 3 --init $I --init-frozen
  run qssl_bm_all    $DATA/train 3 $M --inputs bands+mag1c --pos-weight 1 --init $I
  wait
  echo "$(date +%H:%M:%S) C termine"
) &

# B : 1300 tuiles, avec et sans mag1c
(
  while tmux has-session -t dlx2 2>/dev/null || ! a3_done; do
    echo "$(date +%H:%M:%S) B attend : +800 $(n $DATA/train_extra)/800, trois runs finis=$(a3_done && echo oui || echo non)"; sleep 60
  done
  mkdir -p $DATA/train_1300 && ln -sf $DATA/train/*.npz $DATA/train_1300/ && ln -sf $DATA/train_extra/*.npz $DATA/train_1300/ 2>/dev/null
  echo "$(date +%H:%M:%S) 500 = $(n $DATA/train) | 1300 = $(n $DATA/train_1300) | train3 = $(n $DATA/ssl400)"
  run q1300_m_pw1    $DATA/train_1300 3 $M --inputs bands+mag1c --pos-weight 1
  run q1300_m_b_pw3  $DATA/train_1300 3 $M --inputs bands --pos-weight 3
  wait
  echo "$(date +%H:%M:%S) B termine"
) &

wait

# evaluation B et C sur le test
echo "$(date +%H:%M:%S) evaluation B et C sur le test"
TEST_DIR=$DATA/test python eval_test.py ../runs/q1300_* ../runs/qssl_* 2>&1 | grep -v -i warn
mv -f ../results_test.csv ../results_test_more.csv

# re-evaluation complete de A : seulement quand les deux LoRA ont VRAIMENT fini
while ! lora_done; do echo "$(date +%H:%M:%S) attente de la fin des LoRA (done2)"; sleep 120; done
echo "$(date +%H:%M:%S) re-evaluation de A"
TEST_DIR=$DATA/test python eval_test.py ../runs/p125_* 2>&1 | grep -v -i warn
mv -f ../results_test.csv ../results_test_125.csv
echo "$(date +%H:%M:%S) TERMINE"
grep -H "meilleur F1" ../logs/q*.log
