# QX handoff (h200-us; QX7, shift 18:58–19:2x UTC, updated 19:2x)
Earlier shifts (QX4–QX6: M4, #18, REPRODUCE, preemption / speed sections): `git log docs/handoff/QX.md`.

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
- DA7 re-look at `fedef60` (README preemption row back to 4 cells) not posted at 19:2x.
- K4f own attention backward (#3): PI7 said do not write until PI7 says so on #19; then one line "not in headline".
- 4-step distilled VAE share (M5 lead 14:0x): if it is ≥ 5%, the inference VAE line needs rewording (PI7 decides).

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
