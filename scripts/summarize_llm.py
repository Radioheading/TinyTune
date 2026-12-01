"""Mean quality, training time and peak memory per arm for the LLM tasks.

usage: python scripts/summarize_llm.py [ROOT]   (default results/llm_lora)
Reads the runs of scripts/run_llm_lora.sh, ROOT/<task>_<arm>_s<seed>/
{trainer.jsonl, eval.json}, and the base-model evaluations
ROOT/<task>_base/eval.json. Quality: medical accuracy %, code project-name
exact %. Training time: sum of the step times; peak memory: the largest
per-step MLX peak. Each is averaged over seeds.
"""
import glob
import json
import os
import re
import sys

ARMS = ('base', 'bf16c', 'int8', 'int8_fused')
RUN = re.compile(r'^(medical|code)_(base|bf16c|int8_fused|int8)(?:_s(\d+))?$')


def quality(task, path):
    result = json.load(open(path, encoding='utf-8'))
    return 100 * (result['accuracy'] if task == 'medical' else result['exact_rate'])


def training(path):
    steps = [json.loads(line) for line in open(path, encoding='utf-8')]
    steps = [e for e in steps if e['kind'] == 'step']
    return sum(e['s'] for e in steps), max(e['mlx_peak_gb'] for e in steps), len(steps)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else 'results/llm_lora'
    runs = {}
    for run_dir in sorted(glob.glob(os.path.join(root, '*'))):
        m = RUN.match(os.path.basename(run_dir))
        if m and os.path.exists(os.path.join(run_dir, 'eval.json')):
            runs.setdefault((m.group(1), m.group(2)), []).append(run_dir)
    for task in ('medical', 'code'):
        print(f'{task}: {"accuracy %" if task == "medical" else "project-name exact %"}')
        print(f"  {'arm':11s} {'runs':>4s} {'quality':>8s} {'train s':>8s} {'peak GB':>8s}")
        for arm in ARMS:
            dirs = runs.get((task, arm))
            if not dirs:
                continue
            q = mean([quality(task, os.path.join(d, 'eval.json')) for d in dirs])
            logs = [os.path.join(d, 'trainer.jsonl') for d in dirs]
            if arm == 'base' or not all(os.path.exists(p) for p in logs):
                print(f'  {arm:11s} {len(dirs):4d} {q:8.2f}')
                continue
            t = [training(p) for p in logs]
            print(f'  {arm:11s} {len(dirs):4d} {q:8.2f} {mean([x[0] for x in t]):8.0f} '
                  f'{mean([x[1] for x in t]):8.1f}')


if __name__ == '__main__':
    main()
