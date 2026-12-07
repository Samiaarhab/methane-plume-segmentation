#!/bin/bash
# Relance des 3 runs morts en "CUDA out of memory" (q1300_m_pw1, q1300_m_b_pw3, qssl_bm_all).
# Chaque run attend qu'il y ait assez de VRAM libre (NEED Mo), puis part ; 150 s plus tard
# on mesure a nouveau pour le suivant. En cas de nouvel echec : jusqu'a 5 essais, 3 min entre.
# A lancer dans sa propre session tmux (ne touche pas a runs3, ni aux runs en cours).
EPOCHS=${1:-40}; NEED=${2:-16000}; DATA=/workspace/data
export HF_HOME=/workspace/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/projet/src; mkdir -p ../logs ../runs
M="--model mini --loss focal_tversky"
I=../runs/ssl_pretrain/encoder.pt
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

launch() {   # launch <nom> <dossier> <options...>
  name=$1; data=$2; shift 2
  if [ -f ../runs/$name/done ]; then echo "deja fait : $name"; return; fi
  while [ "$(free_mb)" -lt "$NEED" ]; do
    echo "$(date +%H:%M:%S) attend $NEED Mo de VRAM pour $name (libre : $(free_mb) Mo)"; sleep 60
  done
  echo "$(date +%H:%M:%S) depart : $name (VRAM libre : $(free_mb) Mo)"
  (
    for t in 1 2 3 4 5; do
      python train_seg.py --data $data --out ../runs/$name --epochs $EPOCHS --workers 3 "$@" \
        > ../logs/$name.log 2>&1 && { touch ../runs/$name/done; break; }
      echo "$(date +%H:%M:%S) $name : echec essai $t, nouvel essai dans 3 min" >> ../logs/relance_retry.log
      sleep 180
    done
  ) &
  sleep 150
}

# B d'abord (les plus longs : 1300 tuiles), puis C avec mag1c
launch q1300_m_pw1    $DATA/train_1300 $M --inputs bands+mag1c --pos-weight 1
launch q1300_m_b_pw3  $DATA/train_1300 $M --inputs bands --pos-weight 3
launch qssl_bm_all    $DATA/train $M --inputs bands+mag1c --pos-weight 1 --init $I
wait
echo "$(date +%H:%M:%S) les 3 runs relances sont termines : evaluation test de B et C"
TEST_DIR=$DATA/test python eval_test.py ../runs/q1300_* ../runs/qssl_* 2>&1 | grep -v -i warn
mv -f ../results_test.csv ../results_test_more.csv
echo "$(date +%H:%M:%S) TERMINE (results_test_more.csv a jour)"
grep -H "meilleur F1" ../logs/q*.log | tail -n 20
