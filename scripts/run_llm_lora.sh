#!/bin/zsh
# Qwen3-4B LoRA on the TinyTune training stack: train one arm, then evaluate it.
#
# usage: scripts/run_llm_lora.sh TASK ARM [OUT_DIR]
#   TASK  medical | code
#   ARM   bf16c | int8 | int8_fused
# env:   MODEL  Qwen3-4B directory (mlx_lm loadable; config + safetensors + tokenizer)
#        DATA   medical: PubMedQA pqa_labeled saved with datasets.save_to_disk
#               code:    root of the code repository (DeepInfer)
#        STEPS (default 250), SEED (default 0), TRAIN_SECONDS (default 100000),
#        EVAL_LIMIT (default 0 = full test split / 500 lines / 1000 names)
# The trainer saves LoRA + AdamW state every 50 steps and resumes from OUT_DIR,
# so a run can be split into time-limited chunks (TRAIN_SECONDS).
set -e
TASK=$1; ARM=$2; OUT=${3:-results/llm_lora/${TASK}_${ARM}_s${SEED:-0}}
REPO=${0:A:h:h}
cd $REPO
: ${MODEL:?set MODEL to the Qwen3-4B directory}
: ${DATA:?set DATA (PubMedQA dir or code repository root)}
STEPS=${STEPS:-250}; SEED=${SEED:-0}; TRAIN_S=${TRAIN_SECONDS:-100000}; LIMIT=${EVAL_LIMIT:-0}
case $ARM in
  bf16c) BASE=(--base bf16c) ;;
  int8) BASE=(--base int8) ;;
  int8_fused) BASE=(--base int8 --fused) ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
case $TASK in
  medical) TRAIN_TASK=pubmedqa; EVAL_TASK=pubmedqa ;;
  code) TRAIN_TASK=code; EVAL_TASK=code_ident ;;
  *) echo "unknown TASK $TASK"; exit 1 ;;
esac
mkdir -p $OUT
PYTHONPATH=$REPO python -u -m tinytune.llm.trainer $MODEL $DATA $OUT \
  --task $TRAIN_TASK $BASE --max-steps $STEPS --seconds $TRAIN_S \
  --warm-steps 0 --save-every 50 --seed $SEED
PYTHONPATH=$REPO python -u benchmark/llm_eval.py $MODEL $DATA $OUT/eval.json \
  --arm $ARM --task $EVAL_TASK --adapter $OUT/adapter.safetensors --limit $LIMIT
