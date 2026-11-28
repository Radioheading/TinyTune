#!/bin/zsh
# End-to-end LoRA training speed and peak GPU memory: mflux BF16 vs TinyTune.
# Runs the two methods interleaved (mflux, TinyTune, TinyTune, mflux), 500
# steps each, then prints the summary.
#
# usage: scripts/run_speed.sh [512|1024] [OUT_DIR]
set -e
RES=${1:-512}
OUT=${2:-results/speed_$RES}
REPO=${0:A:h:h}
cd $REPO
CONFIG=configs/mflux_klein_base4b_${RES}_60.json
# "data" in the config is relative to the config file
DATA=$(python -c "import json, os; c='$CONFIG'; print(os.path.normpath(os.path.join(os.path.dirname(c), json.load(open(c))['data'])))")
[ -d "$DATA" ] || { echo "missing $DATA; see README (scripts/prepare_data.py)"; exit 1; }
mkdir -p $OUT
COMMON=(--config $CONFIG --data $DATA --steps 500 --quantize none
        --gradient-checkpointing off --low-ram off --drop-weights
        --sigma-grid-steps 290 --warmup-steps 40 --idle-s 60
        --gpustat tools/gpustat.sh --gpustat-sum tools/gpustat_sum.py
        --run-root $OUT/runs)
run() {  # run TAG SEED SCRIPT [FLAGS...]
  local tag=$1 seed=$2 script=$3; shift 3
  PYTHONPATH=$REPO python -u benchmark/$script "$@" $COMMON --seed $seed \
    --tag $tag --out $OUT/$tag.json --loss-out $OUT/$tag.loss.csv
}
run 1_mflux_s0    0 mflux_baseline.py --bf16-linear --bf16-attention
run 2_tinytune_s0 0 int8_baseline.py  --fused --bf16-attention --own-attn-bwd
run 3_tinytune_s1 1 int8_baseline.py  --fused --bf16-attention --own-attn-bwd
run 4_mflux_s1    1 mflux_baseline.py --bf16-linear --bf16-attention
python scripts/summarize_speed.py $OUT
