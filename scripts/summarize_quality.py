"""Mean DINO / CLIP-I / CLIP-T per arm over the runs of scripts/run_quality.sh.

usage: python scripts/summarize_quality.py [ROOT]   (default results/quality)
A run's score is the mean over its images; an arm's score is the mean over
runs (subjects x training seeds). ROOT/<subject>/<arm>_s<seed>/scores.json
and ROOT/<subject>/base/scores.json.
"""
import glob
import json
import os
import sys

METRICS = ('dino', 'clip_i', 'clip_t')


def run_means(path):
    records = json.load(open(path, encoding='utf-8'))['records']
    return {m: sum(r[m] for r in records) / len(records) for m in METRICS}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else 'results/quality'
    arms = {}
    for path in sorted(glob.glob(os.path.join(root, '*', '*', 'scores.json'))):
        run = os.path.basename(os.path.dirname(path))
        arms.setdefault(run.split('_s')[0], []).append(run_means(path))
    print(f"{'arm':10s} {'runs':>4s} " + ' '.join(f'{m:>7s}' for m in METRICS))
    for arm in ('base', 'mflux', 'tinytune'):
        runs = arms.get(arm)
        if runs:
            print(f'{arm:10s} {len(runs):4d} ' + ' '.join(
                f'{sum(r[m] for r in runs) / len(runs):7.3f}' for m in METRICS))


if __name__ == '__main__':
    main()
