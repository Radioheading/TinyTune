#!/bin/bash
# Score all E3 arms and run gate_stats. Arms: C0/C0s1 = bf16 train, C1/C1s1 = old STE W8A8G8 train;
# _bf = bf16 inference, _q = old fq.py w8a8 inference; BASE_bf = no LoRA.
set -e
H=$HOME/inkling_dm; E=$H/out/tinytune/e3; W=$H/tinytune_h2; PY=$H/venv_ft/bin/python
export CUDA_VISIBLE_DEVICES=6 NUMPY_MADVISE_HUGEPAGE=0
arms=(); outs=()
for d in $E/imgs/*; do a=$(basename $d); arms+=($d); outs+=($E/scores/$a.json); done
[ ${#arms[@]} -gt 0 ] && $PY $W/benchmark/dreambooth_score.py --images ${arms[@]} \
  --subject_dir $H/work/DM2x3/fourtune/ext/dreambooth/dataset/dog --class_name dog --out ${outs[@]} 2>&1 | grep -v Loading || true
# 2x2 arms only have inference seeds 0,1: write seed-0,1 subsets of every arm.
$PY - <<'PYEOF'
import json, glob, os
for f in glob.glob(os.path.expanduser('~/inkling_dm/out/tinytune/e3/scores/*.json')):
    if '.s01' in f: continue
    d = json.load(open(f)); d['records'] = [r for r in d['records'] if r['seed'] in (0, 1)]
    json.dump(d, open(f.replace('.json', '.s01.json'), 'w'))
PYEOF
S=$E/scores
m() { printf 'subject\ttrain_seed\tarm\tscores\n'; printf 'dog\t-\tbase\t%s\n' $S/BASE_bf$1.json
  for t in 0 1; do if [ $t = 1 ]; then sfx=s1; else sfx=; fi; for arm in bf16_bf:C0${sfx}_bf int8_q:C1${sfx}_q bf16_q:C0${sfx}_q int8_bf:C1${sfx}_bf; do
    f=$S/${arm#*:}$1.json; if [ -f $f ]; then printf 'dog\t%s\t%s\t%s\n' $t ${arm%%:*} $f; fi; done; done; }
m "" | grep -v "bf16_q\|int8_bf" > $E/manifest_main.tsv
m .s01 > $E/manifest_2x2.tsv
$PY $W/benchmark/gate_stats.py --manifest $E/manifest_main.tsv --compare int8_q:bf16_bf --out $E/stats_main.json
$PY $W/benchmark/gate_stats.py --manifest $E/manifest_2x2.tsv --design 9,25,2 \
  --compare int8_q:bf16_bf bf16_q:bf16_bf int8_bf:bf16_bf int8_q:int8_bf int8_q:bf16_q --out $E/stats_2x2.json
