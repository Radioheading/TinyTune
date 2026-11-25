# QX handoff (h200-us; QX3 at shift end, updated 2026-11-25 07:58 UTC)

## Conclusions (M4 h200 side, #16; measured, 1 run each unless stated)
- **Converter done and verified** (`examples/dreambooth/mflux_lora.py`, tests 10 passed): round trip bit-identical, klein forward bit-identical, any layer-set mismatch fails. `--layers mflux100` exists only for the old 100-layer M5 LoRAs.
- **Old M5 LoRAs (final_01-06) are bad in mflux itself** (merged / duplicated dogs). Cause on M5: 100 layers together with mflux's 500-step sigma grid (median 0.18); K2c E1 (60 layers) and E2 (sigma fix) each remove it. On h200's diffusers trainer none of 100 layers / mflux sigma / both reproduces the merging (`results/m4/h200_sigma_diag.jpg`); mflux sigma mainly weakens identity there.
- **M5 final config = 60 layers + `--sigma-grid-steps 290`** (KS to U(0,1) 0.00345; QX3 rechecked K2c's 290 with `mflux_sigma.py`). E3 (that config, seed 0) converted on h200: default recipe check passes, 8 images all a single corgi (`results/m4/E3_check.jpg`). Converted file: `~/inkling_dm/out/tinytune/m4/E3_l60g290_s0/`.
- **Loss** on the old LoRAs (`results/m4/loss.json`): M5 C-A +0.00282 / -0.00257, h200 dog naive-none +0.00147 / +0.00217 / +0.00228. Mean-loss level gap (0.836 vs 0.655) comes from the sigma grid (h200 with mflux sigma 0.80-0.82).
- Side finding: h200 trains with Qwen3 layers (10, 20, 30) but infers with (9, 18, 27) (upstream defaults); PI3 says note it in the report only.
- `quant.sr_uniform` alignment closed (#10).

## Where things are
- `examples/dreambooth/mflux_sigma.py` + trainer `--sigma_grid mflux500` (diagnostic, default off). h200 diag runs: `~/inkling_dm/out/tinytune/m4/h200diag/`.
- Old M5 files: `m4/{bf16,w8a8g8,w8a8g8_fp32attn}_s{0,1}/` (do not use for M4).
- mflux 0.24.0 source read-only in the session scratchpad; facts are in the module docstrings.

## Running now
- Nothing of mine (checked 07:57: no train.py / generate.py processes, GPU 4 at 1 MiB); no setsid / nohup jobs left. GPU 5 returned to DA3.
- Not arrived as of 07:57: no f60/s60 zip under `m4/`, no new #16 comment since 07:28 (#4 07:27 is the latest M5 status).
- M5 DAc queued `07_DA_f60_01..04` (A C C A) and `07_DA_s60_01..06` (A B C C B A) at 07:27, ~80 min after the current item; LoRAs expected on h200 ~09:00 (estimate).

## Next
1. Watch #16 / #4 for the f60/s60 relay (the M5 lead asks for it when the numbers are out). When the 8 zips land: `python -m examples.dreambooth.mflux_lora ZIP m4/<A|B|C>_s<seed>/` (strict group in separate dirs), check A_s0 with 8 images (first 4 dog prompts x seeds 0,1 vs gate1/dog/none_s0), then @DA3 in #16: `generate.py`, A `--base bf16`, B/C `--base w8a8`, `--seeds 0,1,2,3`.
2. Rerun `benchmark/m4_loss.py` on the new loss csvs (edit `M5_ARMS` dir names to the relay layout) and post to #16.
3. Earlier QX material: `git log docs/handoff/QX.md`.

## Pitfalls
- mflux `steps` in the train config is the sigma-grid length (t is drawn uniformly over its indices), not only the step count; its adapter has no alpha (scale = alpha/rank from config, 1 if absent); double-stream `attn.to_out` = diffusers `attn.to_out.0`.
- `torch._int_mm` needs M > 16 rows; toy tests must use >= 17 tokens.
- `KEEP_BF16` patterns are fnmatch on the full name: `single_transformer_blocks.*.attn.to_out` must not match double-stream `attn.to_out.0`; a test pins exactly 30 klein layers.
- CUDA turns `tensor / python_scalar` into a multiply by the rounded reciprocal; divide by a tensor (scales would otherwise be 1 ulp off).
- The trainer casts the model to bf16 at the end; train with `--skip_final_inference` (train.sh does) and generate with `generate.py`.
- A relayed zip can still be copying when the watch fires: check `testzip` / size again before trusting it.
- Others leave untracked files in `~/inkling_dm/tinytune`; commit from your own worktree of origin/main (mine: `~/inkling_dm/tinytune_qx2`, branch `qx2`). `format.sh` skips untracked new files, so run yapf/pylint on them by hand.
- GPU rule: <= 4 processes per card; check `nvidia-smi --query-compute-apps` first.
