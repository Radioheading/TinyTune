#!/bin/zsh
# LLM latency while a LoRA trains in the background. Four arms, interleaved
# A B C D D C B A:
#   notrain  the LLM alone
#   bare     training and the LLM run together (no preemption)
#   step     training yields to the LLM after the current step
#   ours     training yields at the next transformer block (TinyTune)
#
# usage: scripts/run_preempt.sh SPLASH_DIR LLM_SNAPSHOT_DIR [OUT_DIR]
# env:   TRAINER  flux (default: FLUX.2-klein-base-4B DreamBooth LoRA on data/monster512)
#                 qwen (Qwen3-4B PubMedQA LoRA; also set MODEL and DATA as in docs/llm_lora.md)
set -e
SPLASH=$1; LLM=$2; TRAINER=${TRAINER:-flux}; OUT=${3:-results/preempt_$TRAINER}
REPO=${0:A:h:h}
cd $REPO
case $TRAINER in
  flux)
    [ -d data/monster512 ] || { echo "missing data/monster512; see README"; exit 1; }
    TRAIN=(--config configs/mflux_klein_base4b_512_60_monster.json) ;;
  qwen)
    : ${MODEL:?set MODEL to the Qwen3-4B directory}
    : ${DATA:?set DATA to the PubMedQA directory}
    TRAIN=(--trainer qwen --train-model $MODEL --train-data $DATA) ;;
  *) echo "unknown TRAINER $TRAINER"; exit 1 ;;
esac
mkdir -p $OUT
n=0
for arm in notrain bare step ours ours step bare notrain; do
  n=$((n + 1))
  sleep 30
  PYTHONPATH=$REPO python -u benchmark/bench_tradeoff.py $OUT/${n}_$arm --arm $arm \
    --splash-dir $SPLASH --llm $LLM $TRAIN \
    --solo-s 40 --requests 10 --period 15 --jitter 5
done
python benchmark/analyze_tradeoff.py $OUT
