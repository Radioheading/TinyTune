#!/usr/bin/env bash
# Gate 1 (E2 #8) chain on one GPU: for each SUBJECT:CLASS in order, train one
# arm with one training seed (500 steps, train.sh recipe), then generate the
# standard DreamBooth prompts x inference seeds 0-3 into the run directory.
# ARM none generates on a bf16 base, w8a8g8_keep on a W8A8 base with the
# int8_linear.KEEP_BF16 layers in bf16, other w8a8g8* on a W8A8 base; ARM
# base only generates without LoRA (bf16) and ignores SEED. Finished LoRAs
# are reused.
#
# usage: CUDA_VISIBLE_DEVICES=g gate1.sh ARM SEED SUBJECT:CLASS...
set -euo pipefail
(($# >= 3)) || { sed -n 2,10p "$0"; exit 1; }
arm=$1 seed=$2
shift 2

root=$HOME/inkling_dm
repo=$(cd "$(dirname "$0")/../.." && pwd)
data=$root/data/dreambooth/dataset
out_root=$root/out/tinytune/gate1
export NUMPY_MADVISE_HUGEPAGE=0 HF_HUB_OFFLINE=1
export HF_HOME=$root/work/DM2x3/fourtune/hfhome
export PYTHONPATH=$repo

for subject_class in "$@"; do
  subject=${subject_class%%:*} class=${subject_class#*:}
  lora=()
  base=bf16
  if [[ $arm == base ]]; then
    out=$out_root/$subject/base
  else
    out=$out_root/$subject/${arm}_s$seed
    case $arm in
      none) ;;
      w8a8g8_keep) base=w8a8_keep ;;
      *) base=w8a8 ;;
    esac
    mkdir -p "$out"
    [[ -f $out/pytorch_lora_weights.safetensors ]] ||
      "$repo/examples/dreambooth/train.sh" "$out" "$arm" 500 "$seed" \
        "$data/$subject" "a photo of sks $class" > "$out.train.log" 2>&1
    lora=(--lora "$out/pytorch_lora_weights.safetensors")
  fi
  mkdir -p "$out"
  "$root/venv_ft/bin/python" "$repo/examples/dreambooth/generate.py" \
    "${lora[@]}" --base "$base" --class_name "$class" --seeds 0,1,2,3 \
    --out "$out" > "$out.gen.log" 2>&1
  echo "$(date -u +%H:%M:%S) done $subject $arm $seed"
done
