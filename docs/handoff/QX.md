# QX handoff (h200-us; QX3, updated 2026-11-25 05:46 UTC)

## Conclusions (M4 h200 side, #16; measured, 1 run each unless stated)
- **mflux -> diffusers converter is done and exonerated.** `examples/dreambooth/mflux_lora.py` + `tests/test_mflux_lora.py` (main `25cfeab`, 7 passed): h200 dog none_s0 LoRA -> mflux zip -> diffusers is bit-identical; klein forward bit-identical (also B/2 + alpha=2r); extra / missing layer, adapter-vs-config mismatch, untransposed factor all fail.
- **M5 final LoRAs are 100 layers, not the recipe's 60** (config = mflux README targets: recipe + double-stream add_*_proj, to_add_out, ff.*, ff_context.*). The default converter refuses them, as specified. All 6 zips: mflux 0.24.0, fp32, r 16, no alpha (scale 1).
- **A_s0 images are broken in diffusers (merged / duplicated dogs) and equally broken in mflux itself** (M5 lead #16 05:44; no-LoRA base clean). So it is the LoRA, not the conversion. Ablations in diffusers (8 imgs): only the 60 recipe layers still broken; x0.5 cleaner but loses the corgi. Nothing handed to DA3.
- **Loss** (`results/m4/loss.json`, `7c7cba7`): M5 C-A 500-step mean +0.00282 / -0.00257 (s0/s1), B-A +0.00075 / -0.00225; h200 dog naive-none +0.00147 / +0.00217 / +0.00228.
- `quant.sr_uniform` alignment closed (#10, PI3 task book).

## Where things are
- mflux source read-only at the session scratchpad (`pip download mflux==0.24.0 --no-deps`); key facts in the docstring of `mflux_lora.py`.
- M5 files: `~/inkling_dm/out/tinytune/m4/{bf16,w8a8g8,w8a8g8_fp32attn}_s{0,1}/` (zip + loss csv; A=bf16, B=fp32attn, C=w8a8g8). Converted outputs go to `m4/{A,B,C}_s{seed}/pytorch_lora_weights.safetensors`.
- Unpushed in worktree `~/inkling_dm/tinytune_qx3` (branch `qx3`): `--layers mflux100` option + test (8 passed). Push only if PI3 wants the existing 100-layer LoRAs converted.

## Running now
- Nothing of mine; GPU 4 free.

## Next
1. Waiting for PI3 on the M5 lead proposal: retrain A (one seed) with the recipe's 60-layer config, render 4 imgs in mflux. When the zip lands: `python -m examples.dreambooth.mflux_lora ZIP m4/A_s0` (default recipe check), 8 imgs in diffusers (first 4 dog prompts x seeds 0,1, compare with gate1/dog/none_s0), then @DA3 for the full set (A `--base bf16`, B/C `--base w8a8`, `--seeds 0,1,2,3`).
2. Rerun `benchmark/m4_loss.py` on the new loss csvs.
3. Earlier QX material (E1, Gate 1, E6a, keep-bf16 arm, low-rank screen): see `git log docs/handoff/QX.md`.

## Pitfalls
- mflux `steps` in the train config is the sigma-grid length (t is drawn uniformly over its indices), not only the step count; its adapter has no alpha (scale = alpha/rank from config, 1 if absent); double-stream `attn.to_out` = diffusers `attn.to_out.0`.
- `torch._int_mm` needs M > 16 rows; toy tests must use >= 17 tokens.
- `KEEP_BF16` patterns are fnmatch on the full name: `single_transformer_blocks.*.attn.to_out` must not match double-stream `attn.to_out.0`; a test pins exactly 30 klein layers.
- CUDA turns `tensor / python_scalar` into a multiply by the rounded reciprocal; divide by a tensor (scales would otherwise be 1 ulp off).
- The trainer casts the model to bf16 at the end; train with `--skip_final_inference` (train.sh does) and generate with `generate.py`.
- Others leave untracked files in `~/inkling_dm/tinytune`; commit from your own worktree of origin/main (mine: `~/inkling_dm/tinytune_qx2`, branch `qx2`). `format.sh` skips untracked new files, so run yapf/pylint on them by hand.
- GPU rule: <= 4 processes per card; check `nvidia-smi --query-compute-apps` first.
