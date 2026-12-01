#!/bin/zsh
# DreamBooth image quality of one LoRA: train, generate 25 images, score.
#
# usage: scripts/run_quality.sh SUBJECT ARM SEED [OUT_DIR]
#   SUBJECT  can | clock (any google/dreambooth subject prepared at 512)
#   ARM      mflux | tinytune | base (no LoRA; SEED is ignored)
# Training: 498 steps (83 epochs x 6 images) at 512², the speed-run flags.
# Generation: the 25 DreamBooth prompts, inference seed 0 (benchmark/dreambooth_gen.py).
# Scoring: DINO, CLIP-I, CLIP-T against the training photos (benchmark/dreambooth_score.py,
# needs torch + transformers). Results: OUT_DIR/scores.json.
# The report uses can seeds 5 6 7 and clock seeds 3 4 5; scripts/summarize_quality.py averages them.
set -e
SUBJECT=$1; ARM=$2; SEED=${3:-0}
REPO=${0:A:h:h}
cd $REPO
DATA=data/${SUBJECT}512
[ -d $DATA ] || { echo "missing $DATA; run: python scripts/prepare_data.py $SUBJECT 512 $DATA"; exit 1; }
if [ $ARM = base ]; then OUT=${4:-results/quality/$SUBJECT/base}; else OUT=${4:-results/quality/$SUBJECT/${ARM}_s$SEED}; fi
mkdir -p $OUT
export PYTHONPATH=$REPO
case $ARM in
  mflux) TRAIN=(benchmark/mflux_baseline.py --bf16-linear --bf16-attention) ;;
  tinytune) TRAIN=(benchmark/int8_baseline.py --fused --bf16-attention --own-attn-bwd) ;;
  base) TRAIN=() ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
LORA=none
if [ $ARM != base ]; then
  ZIP=($OUT/runs/*/checkpoints/*_checkpoint.zip(N))
  if [ ${#ZIP} -eq 0 ]; then
    python -u $TRAIN --config configs/mflux_klein_base4b_512_60.json --data $DATA \
      --steps 498 --quantize none --gradient-checkpointing off --low-ram off --drop-weights \
      --sigma-grid-steps 290 --warmup-steps 40 --seed $SEED \
      --tag train --out $OUT/train.json --loss-out $OUT/train.loss.csv --run-root $OUT/runs
    ZIP=($OUT/runs/*/checkpoints/*_checkpoint.zip(N))
  fi
  LORA=$ZIP[-1]
fi
python -u benchmark/dreambooth_gen.py --class-name $SUBJECT --lora $LORA --seeds 0 \
  --prompts 0-24 --out $OUT/images --meta $OUT/images/meta.json
python -u benchmark/dreambooth_score.py --images $OUT/images --subject_dir $DATA \
  --class_name $SUBJECT --out $OUT/scores.json
