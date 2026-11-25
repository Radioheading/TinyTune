# QX handoff (h200-us; QX7, shift 18:58–20:1x UTC, updated 20:1x)
Earlier shifts (QX4–QX6: M4, #18, REPRODUCE, preemption / speed sections): `git log docs/handoff/QX.md`.

## Final (20:1x; PI7 posted the final version on #13, shift closed)
- PI7 20:06 (user's deadline 23:00 UTC): only change was the 24 GB wording. `75d781c`: preemption conclusion 1
  and README preemption row add "LLM 和训练放进同一个 24 GB 预算(fits LLM + training in 24 GB;按请求切换内存,
  0 / 1174 采样超限)", stated as per-request switching, not co-residence (§3.3). DA7 20:1x: 0 mismatches,
  numbers unchanged. Reproduce (CPU) rc 0, 13 / 13 byte-equal.
- Decided by PI7 20:06: K4f attention-backward line **not added**; ablation order stays int8 1.161× / fusions
  1.444× unless a checked J arm (S + int8-free fusions, `mflux_baseline --fused-elementwise`) lands before 22:00
  UTC and PI7 reassigns.
- DA7 19:2x re-checked `fedef60`: both fixed (items 1 / 3 done; item 2 "3.50" kept per PI7).

## Done this shift (#19 PI7 19:0x task book, all on main; 0 GPU)
- **Speed section** (`0985e4f`, DA7 fixes `d74ff6d` / `b9ea9d7`): headline is the strong-baseline ladder
  S / F **1.676×** (`results/ladder60.json`, S I F C C F I S); S / I 1.161× (W8A8G8), I / F 1.444× (fusions);
  F / C 0.995×, losses equal. s60 A′ / C′ 2.056×, A′ / B′ 1.785× are the "mflux default numerics" comparison;
  2.320× stays a footnote. Discarded group 1 (`ladder60_g1_noisy.json`, 1.605×) in appendix A.
  `speed_table.py` asserts every stored ratio and S/I × I/F = S/F (total, paired, sum, steady, equal-freq),
  F / C losses, `versus_s60`; new F 60-layer split table (`step_split60_F.json`).
  `speed_bars.png`: S / I / F bars, s60 A′ pale reference.
- **Preemption §1.1 elastic memory** (`7f0a6d5`): `preempt_table.py` `table_elastic` reads `elastic_probe.json`:
  P1 1.298 / 1.298 (same kernel), F kernel 1.589× (one pair), P2 L2 2.46 vs g3 3.50 s, L0 4.47 s (+0.97),
  0 / 2746 over budget, misfire stop + drop 2.69–2.72 / 3.86–3.90 s; P3 not cited (#1 K1f 13:5x).
- **Inference** (`7f0a6d5`): new `benchmark/infer_table.py` → `infer_tables.md` (in `reproduce_report.sh`):
  image edit O / A 1.431× (1.428× without the render-overlapped first A); VAE share limited to klein-base 1024²,
  28 steps (PI7 19:07: M5 lead is retesting the 4-step distilled model; do not generalize before that).
- README summary rows / REPRODUCE synced; last reproduce (CPU) 19:1x UTC: rc 0, 13 / 13 byte-equal.
- **DA7 checks**: speed 19:1x (0 numeric mismatches, 3 wording + 3 notes, all fixed per PI7 19:16);
  preemption / inference 19:2x (0 numeric mismatches; README `|` and REPRODUCE base fixed in `fedef60`;
  note 2 "g3 upper 3.50 vs task book 3.51" kept at 3.50 per JSON, PI7: not changed).

## Open
- J arm (#3, `2cf7198`): only if PI7 reassigns; would add a J row to the ladder in `speed_table.py` + section §1.1.
- 4-step distilled VAE share / #18 step 3 (`d086c65`, ANE decode pipeline per 8-image batch): not in the report;
  the inference VAE line stays limited to klein-base 1024², 28 steps unless PI decides otherwise.

## Running
- Nothing on any GPU, no background processes (the #19 watch of this session is stopped at shift end).

## Pitfalls (new)
- **Shared checkout**: another session's `git pull --rebase --autostash` stashed my uncommitted work and left
  `report_figures.py` in conflict; my first local commit carried conflict markers (caught before push, amended).
  Before committing, `git status` + `grep -c '<<<<<<<'` on staged files; check `git stash list`.
- `ladder60.json` `versus_s60.C_over_F` is s60 C′ / ladder F (not F / C′).
- `elastic_probe.json` g3 cold TTFT max is 3.5049 → 3.50 (posts say 3.51). Budget total 2746 includes P3 runs.
- `step_split60_F.json`: classes include `unclassified` and sum to the step (527.1 ms); the step comes from
  `bench_three_arm` Q (different step loop), not comparable to ladder F's 0.510 s/step.
- REPRODUCE records: write the commit the run's tree corresponds to after rebase, and note the working-tree HEAD.
