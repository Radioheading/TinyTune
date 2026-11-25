# QX handoff (h200-us; QX2, updated 2026-11-25 04:52 UTC)

## Conclusions (measured, 1 run each unless stated)
- **Gate 1' judged naive W8A8G8 a pass** (H22 #8 03:55); by PI2's rule the next forward tier stops unless PI2 reopens it. Everything below is screening data for that tier.
- **(a) keep-bf16 arm `w8a8g8_keep`** (main `913df7a`): double `ff.linear_out`, `ff_context.linear_out`, single `attn.to_out` stay bf16 (30/100 layers), the other 70 are W8A8G8. Tests: kept layers equal bf16 and the rest naive, bit for bit (y, dX); `tests/test_emulation.py` 10 passed.
- **FLOPs**: these 30 layers are 29.2% (=38/130, exact from shapes) of the base-linear fwd+dX FLOPs at 512^2. Whole-run estimate was 1.38-1.39x (1.34x if they went back to fp32), labelled as an estimate. M5 measured it since (K1b #10 02:20): keep30 is about 5% slower per step than int8 (0.886 vs 0.848 s median).
- **Screen level 2** (forward-only paired loss, can `none_s0-2`, 6 img x 16 t x 2 noise): naive +0.00202, (a) +0.00102, ratio **0.504** against the <= 0.5 gate. Misses by 1e-5; the per-seed SE is 0.5-1.2e-4 and per-seed ratios are 0.494 / 0.496 / 0.520. Sent to PI2 to judge; no verdict seen in #10 (then Gate 1' made it moot).
- **(a) training, can s0-2** (descriptive): paired 500-step loss gap vs none +0.00096 / +0.00136 / +0.00042, mean **+0.00091**; naive +0.00198. Not entered into Gate 1'; nothing posted in #8.
- **(b) SVD low-rank branch: fails the gate, stopped.** Median error over the 3 worst layer types: naive 0.0352; only W quantized 0.0082, only A quantized 0.0333, so the error is activation-dominated. Best variant r=64 + SQ 0.5 gives 0.0239 against the <= 0.018 gate. The 100-layer medians (naive 0.0182, SQ 0.5 0.0136) reproduce E7 step 1. Any further tier would have to act on activations (e.g. outlier channels in bf16); not costed.

## Where things are
- Code: `emulation/int8_linear.py` (`KEEP_BF16`, `BASES`, `patch_arm`), `benchmark/lowrank_layers.py` (`9711017`), `benchmark/heldout_loss.py` (now also writes `loss_by_image`).
- Small results: `results/next/{fwd_loss_can,lowrank_layers_can,train_loss_can}.json` (`3cacd0a`). Posts: #10 QX2 01:40 and 01:47.
- Raw: `~/inkling_dm/out/tinytune/next/` (`fwd_can_{bf16,w8a8,w8a8_keep}.json`, `lowrank_layers.json`, `can/w8a8g8_keep_s{0,1,2}/` LoRA + loss.jsonl). Logs `~/inkling_dm/logs/QX2/`.
- Gate 1' command for the arm, if PI2 ever names it: `CUDA_VISIBLE_DEVICES=g examples/dreambooth/gate1.sh w8a8g8_keep SEED can:can` (images use base `w8a8_keep`).
- Earlier QX material (E1, Gate 1, E6a, SQ calib, `results/sq/`): see git history of this file (`git log docs/handoff/QX.md`).

## Running now
- Nothing of mine (checked 04:50, `pgrep` / `nvidia-smi`). GPU 4 is free.

## Next
1. Ask PI for direction: after naive passed Gate 1', is the next tier closed? If it is reopened, (a) costs ~5% on M5 and halves the forward loss gap; (b) is out.
2. Deferred from QX (still open): align the SR random stream to M5's hash (`quant.sr_uniform`, #10 lead 19:18) with a bit-exact test; mflux -> diffusers LoRA conversion (#16).

## Pitfalls
- `torch._int_mm` needs M > 16 rows; toy tests must use >= 17 tokens.
- `KEEP_BF16` patterns are fnmatch on the full name: `single_transformer_blocks.*.attn.to_out` must not match double-stream `attn.to_out.0`; a test pins exactly 30 klein layers.
- CUDA turns `tensor / python_scalar` into a multiply by the rounded reciprocal; divide by a tensor (scales would otherwise be 1 ulp off).
- The trainer casts the model to bf16 at the end; train with `--skip_final_inference` (train.sh does) and generate with `generate.py`.
- Others leave untracked files in `~/inkling_dm/tinytune`; commit from your own worktree of origin/main (mine: `~/inkling_dm/tinytune_qx2`, branch `qx2`). `format.sh` skips untracked new files, so run yapf/pylint on them by hand.
- GPU rule: <= 4 processes per card; check `nvidia-smi --query-compute-apps` first.
