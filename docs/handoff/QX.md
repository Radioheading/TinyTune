# QX handoff (h200-us; updated 2026-11-25 01:02 UTC)

## Conclusions (measured, 1 run each unless stated)
- **E1 (#7) done**: `emulation/int8_linear.py` is bit-exact to `tinytune/quant.py` (forward/dX max error 0, nearest). Pipeline = official diffusers trainer at `2dfe493` + `examples/dreambooth/train_dreambooth_lora_flux2_klein.patch` via `train.sh`; images via `generate.py`.
- **Gate 1 (#8)**: naive W8A8G8 fails the preregistered criterion (H2 00:02, 15 clusters), driven by can binding failures; bf16 shows the same failure mode at a similar rate (H2 00:31). Loss: int8 higher than bf16 in 15/15 pairs, +0.001 to +0.004 over 500 steps.
- **The loss gap comes from the forward**: the diagnostic arm `w8a8` (dY unquantized) has the same gap as naive on can (+0.0020 vs +0.0020, seeds 0-2); SR does not close it (+0.0016). See #8 QX 00:31.
- **E7 SmoothQuant (#10), step 1**: median per-layer W8A8 error 0.0182 -> 0.0136 at alpha 0.5 (-25%), 0.7: -15%, 0.85: worse. Worst layers are ff.linear_out / ff_context.linear_out / single to_out. Extra sweep: alpha 0.25 0.0201, 0.4 0.0150, so 0.5 is the best uniform alpha.
- **E7 step 2** (train only, can s0-2, alpha 0.5 / 0.7): paired 500-step loss gap vs none = +0.0016 for both alphas (naive +0.0020; all 3 seeds below naive) -> misses PI line (<= +0.0007), no images (#10 QX 00:59). Suggested next: grouped (per-128-K) scales.
- **E6a (held-out loss, bf16 forward, 15 pairs)**: naive LoRAs +0.0013 mean (12/15 > 0), SR +0.0008; about 1.7% of the LoRA gain; seed 2 positive on all 5 subjects (#8 QX 01:00). Handed to H2 for statistics.

## Where things are
- Code: `emulation/{int8_linear,smoothquant}.py`, `benchmark/{heldout_loss,smoothquant_layers}.py`, `examples/dreambooth/{train.sh,gate1.sh,generate.py,plot_loss.py}`; tests `tests/test_emulation.py` (CUDA; `python -m pytest tests/`).
- Gate 1 runs: `~/inkling_dm/out/tinytune/gate1/<subject>/<arm>_s<seed>/` (LoRA, loss.jsonl, p??_s?.png); DA's dog6/clock live in the same root.
- SQ: `~/inkling_dm/out/tinytune/sq/` (`calib_can.pt` = per-channel max|x| from can 6 img x 8 t; `sq_layers*.json`; `can/w8a8g8_sq<a>_s<k>/`). Per-layer numbers also in `results/sq/sq_layers_can.json`.
- E6a (handed to H2): `~/inkling_dm/out/tinytune/e6a/e6a_bf16fwd.json`.
- Train with SQ: `CUDA_VISIBLE_DEVICES=g examples/dreambooth/train.sh OUT w8a8g8 500 SEED DATA "a photo of sks <class>" --sq_calib out/tinytune/sq/calib_can.pt --sq_alpha 0.5`.

## Running now
- Nothing of mine. GPU 4/5 free after the SQ runs; E6b (DA, can seeds 5-9) on GPU 6/7.

## Next
1. Await PI's call on #10 (QX 00:59): proposed next is grouped scales along K (e.g. 128 channels), same two steps (per-layer error -> can train-only loss, line <= +0.0007). Any arm that passes needs `gate1.sh` to pass `--sq_calib/--sq_alpha` (calibrated per subject) before images.
2. Per-layer-type alpha (out/ff_out like 0.5, q/k/v like 0.7) is untested; the step-1 table suggests little gain over a uniform 0.5.
3. Deferred by PI: SR random-stream alignment and #16 conversion.

## Pitfalls
- CUDA turns `tensor / python_scalar` into a multiply by the rounded reciprocal; divide by a tensor to stay IEEE (scales would be 1 ulp off).
- The trainer casts the model to bf16 at the end; `Int8Linear` asserts fp32 scales, so train with `--skip_final_inference` (train.sh does) and generate with `generate.py`.
- Others write untracked files into `~/inkling_dm/tinytune` (`docs/handoff/DA.md`, `DB.md`), which blocks `git pull`; I commit from a worktree of origin/main instead of touching them.
- Quantized training loss includes the forward error; compare LoRAs under one forward (`benchmark/heldout_loss.py`) before reading it as underfitting.
- GPU rule: <= 4 processes per card; DA/H2 share 4-7, so check `nvidia-smi --query-compute-apps` first.
