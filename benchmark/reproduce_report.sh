#!/bin/bash
# Regenerate every h200 number of the report into OUT_DIR and compare with
# results/ (#7, PI4 09:4x; table in results/report/REPRODUCE.md).
#
# usage: benchmark/reproduce_report.sh OUT_DIR [GPU]
#   Without GPU only the CPU items run (stats, tables, figures); with GPU the
#   inference RMS tables and the M4 converter check run on that card too.
# Inputs: results/*.json (preemption, speed), ~/inkling_dm/out/tinytune/gate1
# (Gate 1 / 1' runs with scores.json) and ~/inkling_dm/out/tinytune/m4 (M5 LoRAs, scores.json, loss csv); with
# GPU also ~/inkling_dm/out/tinytune/infer18 (#18 M5 1024^2 images, h200 bf16
# seed-distance images).
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
out=$1
gpu=${2:-}
py=${PY:-$HOME/inkling_dm/venv_ft/bin/python}
# venv_ft has no matplotlib; the figures use the base conda python.
py_fig=${PY_FIG:-$HOME/miniconda3/bin/python}
gate1=$HOME/inkling_dm/out/tinytune/gate1
m4=$HOME/inkling_dm/out/tinytune/m4
infer18=$HOME/inkling_dm/out/tinytune/infer18
mkdir -p "$out"/{gate1p,report,m4,infer,infer18}
export PYTHONPATH=. HF_HUB_OFFLINE=1

scores=()
for a in A C B2; do
  for s in 0 1; do scores+=("$a:$s:$m4/${a}_s$s/scores.json"); done
done
loss=()
for a in A C; do
  for s in 0 1; do loss+=("$a:$s:$(ls "$m4/${a}_s$s"/*.csv)"); done
done
# The M4 footnote and conclusion are prose from PI4 / H24 passed as arguments;
# take them from the committed table.
note=$(sed -n 's/^注://p' results/m4/quality_table.md)
conclusion=$(sed -n 's/^\*\*结论\*\*://p' results/m4/quality_table.md)

run() {
  local name=$1
  shift
  local t0=$SECONDS
  "$@" >"$out/$name.log" 2>&1
  echo "RUN $name rc=$? $((SECONDS - t0)) s"
}

run naive "$py" benchmark/gate1p_stats.py gate1p --root "$gate1" \
  --cand w8a8g8 --out "$out/gate1p/naive.json"
run sensitivity "$py" -m benchmark.gate1p_sensitivity --root "$gate1" \
  --cand w8a8g8 --out "$out/gate1p/sensitivity.json"
run quality_table "$py" -m benchmark.quality_table --root "$gate1" \
  --check results/report/runs.csv --m4 "${scores[@]}" --with_main \
  --m4_note "$note" --m4_conclusion "$conclusion" \
  --out "$out/report/quality_table.md"
run m4_table "$py" -m benchmark.quality_table --root "$gate1" \
  --m4 "${scores[@]}" --m4_note "$note" --m4_conclusion "$conclusion" \
  --out "$out/m4/quality_table.md"
run m4_stats "$py" -m benchmark.m4_stats --h200_root "$gate1" \
  --scores "${scores[@]/B2:/B:}" --loss "${loss[@]}" --out "$out/m4/stats.json"
run m4_loss "$py" benchmark/m4_loss.py --m4 "$m4" --gate1 "$gate1/dog" \
  --out "$out/m4/loss.json"
run fig_paired "$py_fig" -m benchmark.report_figures paired --root "$gate1" \
  --out "$out/report/gate1p_paired.png"
run fig_montage "$py_fig" -m benchmark.report_figures montage --root "$gate1" \
  --out "$out/report/montage.png"
run fig_delta "$py_fig" -m benchmark.report_figures delta --root "$gate1" \
  --m4 "${scores[@]}" --out "$out/report/quality_delta.png"
# Preemption tables: M5 measurements already in results/*.json; the script
# re-derives every multiple from per-request TTFTs and asserts the stored ones.
run preempt_table "$py" benchmark/preempt_table.py \
  --out "$out/report/preempt_tables.md"
# Training-speed tables and figure (#19): M5 timings already in results/*.json;
# the script recomputes every stored ratio from the segments and asserts it.
run speed_table "$py" benchmark/speed_table.py \
  --out "$out/report/speed_tables.md"
run fig_speed "$py_fig" -m benchmark.report_figures speed --root results \
  --out "$out/report/speed_bars.png"
# Inference-section additions (#19): image-edit speed and VAE decode share,
# M5 timings in results/*.json, stored ratios and shares asserted.
run infer_table "$py" benchmark/infer_table.py \
  --out "$out/report/infer_tables.md"
files=(gate1p/naive.json gate1p/sensitivity.json report/quality_table.md
  m4/quality_table.md m4/stats.json m4/loss.json report/gate1p_paired.png
  report/montage.png report/quality_delta.png report/preempt_tables.md
  report/speed_tables.md report/speed_bars.png report/infer_tables.md)

if [ -n "$gpu" ]; then
  export CUDA_VISIBLE_DEVICES=$gpu
  for r in 512 1024; do
    run rms$r "$py" benchmark/infer_rms.py --resolution $r \
      --bases bf16,w8a8,w8,w8a8_keep --out "$out/infer/h200_rms_$r.json"
  done
  run layer_rms "$py" benchmark/infer_layer_rms.py \
    --out "$out/infer/h200_layer_rms_512.json"
  run single_mlp "$py" benchmark/infer_single_mlp.py \
    --out "$out/infer/h200_single_mlp_512.json"
  run convert_check "$py" benchmark/m4_convert_check.py --run "$m4/A_s1" \
    --ref "$m4/A_s0" --out "$out/m4/convert_check_A_s1.json"
  # #18 inference-quality verdict (PI5 13:2x on #7); the montage is
  # descriptive and not compared.
  run infer18_score "$py" -m benchmark.infer_quality score \
    --root "$infer18/m5_1024" --prompts benchmark/infer_prompts_32.txt \
    --seed_dir "$infer18/h200_seed_s/bf16" --out "$out/infer18/scores.json"
  run infer18_stats "$py" -m benchmark.infer_quality stats \
    --scores "$out/infer18/scores.json" --out "$out/infer18/stats.json"
  files+=(infer/h200_rms_512.json infer/h200_rms_1024.json
    infer/h200_layer_rms_512.json infer/h200_single_mlp_512.json
    m4/convert_check_A_s1.json infer18/scores.json infer18/stats.json)
fi
"$py" benchmark/compare_results.py --new "$out" "${files[@]}"
