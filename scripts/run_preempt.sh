#!/bin/zsh
# LLM latency while a LoRA trains in the background. Four arms, interleaved
# A B C D D C B A:
#   notrain  the LLM alone
#   bare     training and the LLM run together (no preemption)
#   step     training yields to the LLM after the current step
#   ours     training yields at the next transformer block (TinyTune)
#
# usage: scripts/run_preempt.sh SPLASH_DIR LLM_SNAPSHOT_DIR [OUT_DIR]
set -e
SPLASH=$1; LLM=$2; OUT=${3:-results/preempt}
REPO=${0:A:h:h}
cd $REPO
[ -d data/monster512 ] || { echo "missing data/monster512; see README"; exit 1; }
mkdir -p $OUT
n=0
for arm in notrain bare step ours ours step bare notrain; do
  n=$((n + 1))
  sleep 30
  PYTHONPATH=$REPO python -u benchmark/bench_tradeoff.py $OUT/${n}_$arm --arm $arm \
    --splash-dir $SPLASH --llm $LLM \
    --config configs/mflux_klein_base4b_512_60_monster.json \
    --solo-s 40 --requests 10 --period 15 --jitter 5
done
python benchmark/analyze_tradeoff.py $OUT
