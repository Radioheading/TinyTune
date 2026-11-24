# DreamBooth LoRA on FLUX.2-klein-base-4B (h200 pipeline)

The trainer is diffusers' official `train_dreambooth_lora_flux2_klein.py`
(commit `2dfe493`) plus `train_dreambooth_lora_flux2_klein.patch`, which adds
`--quant {none,w8a8g8,w8a8g8_sr}` (base linears through `emulation/int8_linear.py`)
and writes `loss.jsonl` every step. `train.sh` extracts the original from the
local diffusers checkout, applies the patch into the run directory, and runs
the recipe: 512², rank 16, lr 1e-4 constant, batch 1, bf16 mixed precision,
gradient checkpointing, cached latents.

```bash
O=~/inkling_dm/out/tinytune
D=~/inkling_dm/work/DM2x3/fourtune/ext/dreambooth/dataset/dog
CUDA_VISIBLE_DEVICES=4 examples/dreambooth/train.sh $O/dog_w8a8g8_s0 w8a8g8 500 0 $D "a photo of sks dog"

# images: bf16 or W8A8 base, LoRA in bf16
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. HF_HUB_OFFLINE=1 ~/inkling_dm/venv_ft/bin/python \
  examples/dreambooth/generate.py --lora $O/dog_w8a8g8_s0/pytorch_lora_weights.safetensors \
  --base w8a8 --prompts examples/dreambooth/prompts_quick.txt --seeds 0,1 --grid \
  --out $O/dog_w8a8g8_s0/quick_w8a8

# loss curves and paired differences (needs matplotlib)
python3 examples/dreambooth/plot_loss.py bf16=$O/dog_bf16_s0/loss.jsonl \
  w8a8g8=$O/dog_w8a8g8_s0/loss.jsonl --out loss.png
```

Runs with the same seed draw the same timesteps and noise, so their per-step
losses are paired.

Gate 1 (#8): `gate1.sh ARM SEED SUBJECT:CLASS...` chains train + generate
(standard prompts from `prompts.py`, inference seeds 0-3) per subject into
`~/inkling_dm/out/tinytune/gate1/<subject>/<arm>_s<seed>/`; ARM `base` is
the no-LoRA bf16 arm.
