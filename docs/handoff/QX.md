# QX handoff (h200-us; QX4, updated 2026-11-25 09:45 UTC)

## Conclusions (measured, 1 run each unless stated)
### M4 (#16): closed by PI4 09:4x
- Six 60-layer + `--sigma-grid-steps 290` M5 LoRAs relayed (A / C / B2 x seeds 0, 1; A' / C' are bit-identical to A / C and were not relayed). sha256 / `testzip` checked, converted to `~/inkling_dm/out/tinytune/m4/{A,C,B2}_s{0,1}/pytorch_lora_weights.safetensors`. A_s0 check images pass (`results/m4/A_s0_check.jpg`); A_s0 is the same adapter as E3 (sha `c3e46b2d…`, images pixel-identical).
- Criterion 0 failed on the high side (A_s1 DINO 0.7793 > 0.7740). The converter check of A_s1 (`results/m4/convert_check_A_s1.json`, `benchmark/m4_convert_check.py`) found nothing: re-conversion is bit-identical; per-layer dW is identical once the factors are cast to bf16 as diffusers holds them (vs fp32 dW max rel 0.31 %, the same for every LoRA); layer set / r 16 / scale 1 equal to A_s0.
- Loss (`results/m4/loss.json`): C - A 500-step mean +0.0019 / -0.0042 (limit 0.0099), B' - A' -0.0001 / -0.0047, using A's csv for A' (bit-identical adapter, recorded as `A2_source`). M5 A mean loss 0.686 / 0.698 (old 100-layer runs 0.836; h200 0.653-0.667).
### #18 inference line: closed for QX by PI4 09:5x
- `w8` arm in `emulation/int8_linear.py` (`WeightOnlyLinear`, `generate.py --base w8`): mlx affine 8-bit group-64 weights, bf16 activations; approximates mflux `--quantize 8` (differences in the docstring). Tests in `tests/test_emulation.py`.
- h200 single-step RMS vs bf16 (no CFG, 512² and 1024², steps 0 / 14): w8a8 about 0.02, w8 about 0.006, w8a8_keep about 0.013-0.019; M5 O is 0.16-0.18. Per-layer (`results/infer/h200_layer_rms_512.json`) the isolated layer errors match M5 (K2d, median ratio 1.01).
- The M5 gap is in mflux: K2d located it in the last single block (19) `to_qkv_mlp_proj` mlp columns -> SwiGLU -> `norm_out`. On h200 quantizing only the 20 single `to_qkv_mlp_proj` gives 0.019 / 0.009 (M5 0.146 / 0.149) (`results/infer/h200_single_mlp_512.json`); h200 block 19 alone: block-output error 1.6 %.
- Inference quality is judged on M5 images (H24 criteria), not on single-step RMS; h200 emulated inference images are cancelled (PI4 09:4x). O' (block 19 two linears bf16 + SQ alpha 0.5) is a pre-registered fallback only if O fails on the 32 prompts.
### Reproducibility (#7): `results/report/REPRODUCE.md`
- `benchmark/reproduce_report.sh OUT_DIR [GPU]` regenerates the 14 h200 report files and compares (`benchmark/compare_results.py`); 09:40 run: 10 byte-equal, 4 JSON numerically equal (diff 0), exit 0, 70 s on GPU 4. `criteria_table.md` is hand-written (numbers checked against the JSONs except severe-run counts and issue citations).
- Full `pytest tests/` on h200: 49 passed, 0 failed; 7 files cannot be collected (`mlx` x 6, `mflux` x 1; M5 only).

## Where things are
- Module-level dump for K2d: `~/inkling_dm/out/tinytune/infer/block17_io/block{17,19}{,_weights}.safetensors` + `.json` (`benchmark/dump_single_block.py`); relay lines and sha256 on #18 09:43; relayed to M5 10:29 (observer, sha256 OK).
- Scripts: `benchmark/{infer_rms,infer_layer_rms,infer_single_mlp,dump_single_block,m4_loss,m4_convert_check,compare_results}.py`, `benchmark/reproduce_report.sh`.
- My worktree: `~/inkling_dm/tinytune_qx2`, branch `qx4` (pushed to main directly, nothing pending).

## Running now
- Nothing of mine on GPU 4 (checked 09:45).

## Next
1. If K2d asks, relay the block 17 / 19 dump (#18 09:43) or redo it at another step / resolution with `dump_single_block.py --at / --resolution`.
2. If PI4 reopens h200 inference quality: `generate.py --base w8a8|w8|w8a8_keep` works; criteria are H24's.
3. Re-run `benchmark/reproduce_report.sh` after any change to the report files and update REPRODUCE.md's check record.

## Pitfalls
- `venv_ft` has no matplotlib; the figures need `~/miniconda3/bin/python` (the script sets this).
- `generate.py` and the benchmark scripts need `PYTHONPATH=.` (repo root) with `venv_ft`.
- diffusers holds a loaded LoRA in the pipeline dtype (bf16): compare dW after casting the mflux factors to bf16, not in fp32.
- In zsh an unquoted `$VAR` holding several arguments is not split; use bash (the scripts do) or arrays.
- The M4 zips carry an empty `0000500_loss.json`; per-step loss is a separate mflux_baseline CSV (`work/DA/<group>/loss/<run>.csv` on M5) that needs its own relay.
- Earlier QX pitfalls (mflux sigma grid, `_int_mm` M > 16, KEEP_BF16 fnmatch, CUDA scalar division, trainer bf16 cast, zip still copying, untracked files in the main checkout, <= 4 processes per GPU) still hold: `git log docs/handoff/QX.md`.

## QX4 shift end (updated 2026-11-25 10:58 UTC; everything above is from 09:45 and still holds)
### Conclusions since 09:45 (measured, 1 run each)
- **#18 block 19, same input on both sides (K3d 10:44, from my dump)**: mflux / O fused / M5 int8 match h200 op by op, max ratio 1.0x; block-output error with only `to_qkv_mlp_proj` int8 is 0.0161 on both sides, SwiGLU output 0.054 on both. M5 kernels and fusion are ruled out; the 16 % vs 2 % gap comes from what is fed to the block (temb / modulation, or the activations M5 reaches block 19 with), not from the block.
- **h200 temb / modulation dump (for PI4 10:4x item (a), run on M5 by K3d)**: step 0 sigma 1.0 -> timestep 1000; temb RMS 1.269, single-stream modulation RMS 16.99, `norm_out.linear` RMS 12.55 (split as scale, shift). diffusers casts the timestep to bf16 before x1000: step 14 sigma 0.8652 -> 864 (0.2 %; not the 16 % cause, step 0 is exact). Relayed to M5 10:56, sha256 OK.
- PI4 10:31 accepted `REPRODUCE.md` (#7).
### Running / background
- Nothing on GPU 4 (checked 10:57; GPUs 0-3 are other teams' processes).
- No background processes of mine: the comment watch (zsh PID 4110614) expired and exited at 10:59 (checked with `ps`).
### Files
- `~/inkling_dm/out/tinytune/infer/temb_io/temb.{safetensors,json}` (`benchmark/dump_temb.py`, main `26c63ff`); `block17_io/` as above. Both relayed to M5 `inkling/work/K2/infer/block_io/`.
- M5 block 19 result: `results/infer/block19_m5.json` (K3d, e9ff39f).
### Next (for the next QX)
1. Wait for K3d's (a) on #18 (temb / modulation on M5 vs `temb_io`). If temb differs, PI4 10:4x closes the #18 numeric line ("timestep convention differs at step 0"); if it is equal PI4 decides on (b) (M5's own activations into block 19). Re-dump on h200 if asked: `dump_temb.py --at` / `dump_single_block.py --at --resolution`, about 15 s each on one GPU.
2. The 32-prompt M5 image judgment (K2d 10:57: 2 of 4 items done, the last ends about 11:25 UTC estimated) is H24's, not QX's; O' is a pre-registered fallback only if O fails.
3. After any change to the report files: `benchmark/reproduce_report.sh OUT 4` and refresh the check record in `results/report/REPRODUCE.md`.
### Pitfalls (new this shift)
- diffusers' Flux2 transformer rounds the timestep through bf16 (`timestep.to(hidden_states.dtype) * 1000`); compare temb at step 0 or account for it.
- `dump_single_block.py` stores the single-block input already concatenated (text 512 + image 1024 tokens, `encoder_hidden_states=None`); modulation splits as shift, scale, gate.
- Watch loops on issues return my own comments too; filter on the `**QX4` prefix.

## QX5 shift (2026-11-25 11:28–13:2x UTC; tasks: #7 PI5 11:3x and 11:4x; closed by PI5 #13 13:2x)
### Done (all on main)
- **Report preemption section**: `results/report/preempt_section.md` (main `476947f`, `dd12b4d`). Headline 24 GB g3 vs naive B cold 1.38–1.71x / hot 2.30–3.34x (95% -> 10%), 0 / 1174 over budget; ablations f2 / f1 / g4; 48 GB secondary table (vs step, SIGSTOP, bare); negative results (decode-parallel, ANE prefill, 24 GB co-residence); method and data sources.
- 48 GB wording decided by PI5 11:3x (#6): full 95% -> 10% range, SIGSTOP reported as is (we are 0.70–0.95x of it), state that 48 GB "ours" is not g3. PI5 11:4x edits (define P3, source of 21.8 GiB = M5 lead 01:2x, 22.355 minus ~0.5 GiB margin; both trainer minimums 6.7 / 6.19 GiB) are in `dd12b4d`.
- `benchmark/preempt_table.py` prints every table of the section from `results/preempt_{final_24gb,naive_48gb,share_negative}.json` and asserts each recomputed TTFT multiple (24 GB 32 cells, 48 GB 24 cells, p50 and range ends) equals the stored value.
- DA5 11:40 (#6) independent recompute of `a5721f6`: 0 mismatches, quoted numbers checked against the #5 / #6 posts. Conclusion post on #6 11:4x.
- **Report index** (`results/report/README.md`, main `1273de0`, PI5 11:4x item 1): summary table of the three sections (file, conclusion quoted verbatim from the section, verdict status) plus a `preempt_tables.md` line. DA5 13:17 (#7) checked all four quotes and four status cells: 0 mismatches.
- **Reproduce list** (`1273de0`, PI5 11:4x item 2): `preempt_table.py --out`; `reproduce_report.sh` runs it (item `preempt_table`, CPU) and byte-compares the committed `results/report/preempt_tables.md`. Rerun after H25 `39289f6` (both `quality_table.md` files): 12:58 UTC, GPU 4, 75 s, exit 0; 15 files, 11 byte-equal, 4 JSON numerically equal (max diff 0). Check record and commit column (`39289f6`) updated in `REPRODUCE.md`. Report post on #7 13:0x.
- After `1273de0` only `docs/PLAN.md` and `docs/handoff/PI.md` changed on main (checked 13:2x), so the 12:58 check record still holds.
- **infer18 in the reproduce list (done, PI5 13:2x #7)**: `reproduce_report.sh` GPU part now re-scores `~/inkling_dm/out/tinytune/infer18/m5_1024` (`--seed_dir infer18/h200_seed_s/bf16`) and recomputes the stats; `infer_montage.png` is not added (descriptive, PI5). Rerun 13:24 UTC, GPU 4, 83 s, exit 0: 17 files, 13 byte-equal (incl. `infer18/scores.json`, `stats.json`), 4 JSON numerically equal (max diff 0). `REPRODUCE.md` record, input dir `I` and two rows added.
### Running
- Nothing on GPU 4; my #6 / #7 comment watch was stopped at 13:20 (no processes of mine left). The `gh api` loop on #9 / #18 seen in `ps` belongs to another session.
### Next
1. If PI5 / H25 edit the preemption section: rerun `python3 benchmark/preempt_table.py` and paste tables; numbers not in JSON must keep their "引自 #x" source.
2. After any change to a file `reproduce_report.sh` reads or regenerates: `benchmark/reproduce_report.sh OUT 4`, refresh the check record in `REPRODUCE.md`.

### Pitfalls
- In #6 the role tags inside posts mix local time (K1d 04:2x, lead 19:01 = UTC-5) and UTC (PI4 09:3x); cite the tag written in the post.
- `pylint` here is `~/inkling_dm/venv_ft/bin/python -m pylint`; `inconsistent-quotes` (W1405) warnings on f-strings are present in every benchmark script and are not fixed.
