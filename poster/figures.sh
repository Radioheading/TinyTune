#!/bin/bash
# Re-render the report figures the poster uses at 300 dpi into poster/fig/
# (#20 PI7 19:0x). results/report/*.png keep their own dpi: reproduce_report.sh
# compares them byte for byte.
# Usage: poster/figures.sh   (inputs as in benchmark/reproduce_report.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PY_FIG:-$HOME/miniconda3/bin/python}
gate1=$HOME/inkling_dm/out/tinytune/gate1
m4=$HOME/inkling_dm/out/tinytune/m4
infer18=$HOME/inkling_dm/out/tinytune/infer18
out=poster/fig
mkdir -p "$out"
export PYTHONPATH=.
scores=()
for a in A C B2; do
  for s in 0 1; do scores+=("$a:$s:$m4/${a}_s$s/scores.json"); done
done
fig() { "$py" -m benchmark.report_figures "$@" --dpi 300; }
fig paired --root "$gate1" --out "$out/gate1p_paired.png"
fig montage --root "$gate1" --out "$out/montage.png"
fig delta --root "$gate1" --m4 "${scores[@]}" --out "$out/quality_delta.png"
fig infer --root "$infer18/m5_1024" --scores results/infer18/scores.json \
  --out "$out/infer_montage.png"
