#!/usr/bin/env bash
# DreamBooth LoRA on FLUX.2-klein-base-4B with the TinyTune recipe.
#
# The trainer is diffusers' official
# examples/dreambooth/train_dreambooth_lora_flux2_klein.py at commit
# 2dfe4932476aca0837b7b09a36549232416282ed, extracted from a diffusers
# checkout and patched with train_dreambooth_lora_flux2_klein.patch
# (--quant, per-step loss.jsonl). Run on one GPU chosen by the caller with
# CUDA_VISIBLE_DEVICES.
#
# usage: train.sh OUT_DIR QUANT STEPS SEED DATA_DIR PROMPT [extra trainer args]
#   QUANT: none | w8a8g8 | w8a8g8_sr | w8a8 (diagnostic: dY unquantized)
#          | w8a8g8_keep (int8_linear.KEEP_BF16 layers stay bf16)
set -euo pipefail
(($# >= 6)) || { sed -n 2,14p "$0"; exit 1; }
out=$1 quant=$2 steps=$3 seed=$4 data=$5 prompt=$6
shift 6

root=$HOME/inkling_dm
diffusers_src=$root/work/DM2x3/fourtune/ext/diffusers
diffusers_commit=2dfe4932476aca0837b7b09a36549232416282ed
script=examples/dreambooth/train_dreambooth_lora_flux2_klein.py
repo=$(cd "$(dirname "$0")/../.." && pwd)

mkdir -p "$out"
git -C "$diffusers_src" show "$diffusers_commit:$script" > "$out/train.py"
patch --quiet "$out/train.py" "$repo/examples/dreambooth/train_dreambooth_lora_flux2_klein.patch"

export NUMPY_MADVISE_HUGEPAGE=0 HF_HUB_OFFLINE=1
export HF_HOME=$root/work/DM2x3/fourtune/hfhome
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$repo${PYTHONPATH:+:$PYTHONPATH}
exec "$root/venv_ft/bin/python" -u "$out/train.py" \
  --pretrained_model_name_or_path="$root/models/flux2/FLUX.2-klein-base-4B" \
  --instance_data_dir="$data" --instance_prompt="$prompt" \
  --output_dir="$out" --quant="$quant" --seed="$seed" \
  --resolution=512 --train_batch_size=1 --rank=16 --lora_alpha=16 \
  --optimizer=adamW --learning_rate=1e-4 --lr_scheduler=constant \
  --lr_warmup_steps=0 --max_train_steps="$steps" \
  --mixed_precision=bf16 --gradient_checkpointing --cache_latents \
  --guidance_scale=1 --checkpointing_steps=1000000 --skip_final_inference \
  "$@"
