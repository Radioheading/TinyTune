# QX handoff (h200-us; QX6, shift 14:28–17:3x UTC, updated 17:27)
Earlier shifts (QX4 / QX5: M4, #18, REPRODUCE, preemption section): `git log docs/handoff/QX.md`.

## Done this shift (#19, all on main; 0 GPU)
- **Speed section**: `results/report/speed_section.md`, tables `speed_tables.md` from `benchmark/speed_table.py`
  (reads `results/*.json`, recomputes every stored ratio and asserts it), figure `speed_bars.png`
  (`python3 -m benchmark.report_figures speed --root results`). `reproduce_report.sh` byte-compares both;
  last run 15:39 UTC (CPU only): 12 / 12 byte-equal, exit 0.
- **Headline wording after the user's decision (PI6 15:4x, commit `7722522`)**: both sides offload the text encoder + VAE
  after encoding the prompts. Headline A′ / C′ **2.056×**, A′ / B′ **1.785×** (`s60_abccba`); the mflux resident default
  A / C* 2.320× (`f60_acca`) is a footnote. Same basis written into the quality section (h200 diffusers trainer
  deletes TE / VAE after `--cache_latents`; M4 A / C* trained in the resident f60 runs, adapters bit-identical to
  A′ / C′ per #16 M5 lead 03:3x, not re-checked here) and the preemption section (trainer `drop_encoders`, `703f9ef`).
- DA6 checked both versions with its own scripts: 14:5x and 15:4x, 0 mismatches. PI6 16:5x accepted (`a40abca`);
  `results/m4/quality_table.md` line 5 stays as is (PI6).
- **Preemption 3.1 cause paragraph: added then retracted.** PI6 16:5x asked for a "why decode + training do not overlap"
  paragraph from `results/overlap_probe.json` (`7df5b84`); the user removed it (PI6 17:0x, #1 M5 lead 12:0x). Reverted in
  `4040c04`: preempt_section / preempt_table.py / preempt_tables / README / REPRODUCE equal `7df5b84^` (DA6 17:1x sha256
  check). Only `docs/BACKGROUND.md` keeps the note that "time-slices between processes" was measured not to hold. Do not
  re-add the reason to the report or poster; 3.1 keeps only the d1 sum ≈ 1.05 table.
- Last reproduce: 17:07 UTC, CPU only, exit 0, 12 / 12 byte-equal (no REPRODUCE record for it: reverted to the old file).

## Next (PI6 16:5x on #19; `results/ladder60.json` not on main at 17:27, PI6 expected ~17:40 after the #1 check; do not touch the draft before)
1. New strong baseline S (mflux 60 layers, gc0, offload, bf16c linears, bf16 attention); ladder S → I (+int8) → F (+fusions = C′).
   Headline = **S / F**; ablation S / I and I / F, paired + equal-freq (estimate). Read `ladder60.json` in
   `speed_table.py` (or K1f's `benchmark/summarize_ladder.py` if it lands) and assert S/I × I/F = S/F and the stored ratios.
2. 2.056× / 1.785× become the comparison row "mflux default numerics (fp32 GEMM, fp32 attention)"; 2.320× stays a footnote.
3. Only three technical points: W8A8G8 GEMM, kernel fusion, block preemption. Move flash-attention backward to negative
   results. Memory not a separate item: peak / no swap with int8 (smoke peaks A′ 35.4 / S 19.9 / I 15.9 / F 13.7 GB are
   smoke numbers; use ladder60's).
4. Optional small table from `results/step_split60_F.json` (F, 60 layers): step 0.527 s measured (2 phases), classes
   from single ops × count are estimates (int8 fwd 144.5 + dX 151.3, attn bwd 87.8, elementwise 55.3, LoRA 44.1,
   unclassified 21.7 ms); cite as #1 K2f 10:5x.
5. `speed_bars.png` → S / I / F bars with A′ as a pale reference; update README row 4, REPRODUCE; rerun
   `benchmark/reproduce_report.sh OUT` (CPU is enough unless GPU items change); post commit on #19; DA6 rechecks.

## Running
- Nothing of mine on any GPU, no background processes (the #19 comment watch of this session is stopped at shift end).
  The next QX must set its own watch on #19 and filter out its own `**QX` posts.

## Pitfalls (new)
- Speed JSONs: `total_s` = whole `TrainingRunner.train` (load, encode, int8 convert, 500 steps, save); ratios pair segments
  by seed; equal-freq = total ratio ÷ (numerator MHz / denominator MHz). `fused_step` `mean_mhz` is sample-weighted; assert
  the stored `equal_freq` from it, do not recompute the MHz.
- `gate2_abba_recheck` 1.445× is the whole-run ratio; K2's 1.443× in #3 is its steady ratio.
- `int8_tile_sweep.json`: the current tile is fastest on only 2 / 5 shapes (K2b's post says "best or tied"); write the JSON.
- `attn_bwd_parts` tile 2048: 1.088× is `bwd_ms`; fwd+bwd is 1.070×.
- The main checkout may hold other sessions' uncommitted files (seen: `poster/poster.typ`, `0.004`); stage only your paths
  and pull with `--rebase --autostash`.
- `pylint` W1405 (quotes) is everywhere in benchmark/ and not fixed; C0301 counts CJK characters, split long strings.
