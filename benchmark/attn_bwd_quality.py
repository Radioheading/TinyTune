#!/usr/bin/env python3
"""Quality statistics of the own attention backward (O) against F.

Inputs are dreambooth_score.py jsons laid out like a gate1.sh tree:
  <root>/<subject>/<arm>_s<seed>/scores.json   (arm F / O)
  <root>/<subject>/base/scores.json            (no-LoRA base)

Main analysis (lead 02:5x): 3+3 paired runs (can train seeds 5-7, clock 3-5),
25 prompts x inference seed 0 = 25 images per run, DINO loss threshold 0.3.
Reports, for --cand O against --control F:
  1. Gate 1' reading (gate1p_stats.py, PI2 01:28): per-run loss rate = images
     with DINO < 0.3 / 25; paired O - F per train seed; mean within a subject,
     the subjects weighted equally; 95% CI by the stratified bootstrap that
     resamples train seeds within each subject (10^4 draws); pass if the upper
     bound < 5 pp.
  2. DINO / CLIP-I / CLIP-T: per-image paired Delta O - F, 95% CI by
     gate_stats.py's hierarchical bootstrap (resample subject x train-seed
     clusters, then prompts within a cluster), raw and divided by each
     subject's control-over-base gain.
  3. Per-run means and lost counts. Runs whose scores.json has all four
     inference seeds (can s5 pilot) also get the 100-image description, to
     check that the 25-image (seed 0) rate tracks the 100-image rate.

Usage:
  PYTHONPATH=. python benchmark/attn_bwd_quality.py \
      --root ~/inkling/work/K4h/score --out results/attn_bwd_quality.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..'))
from benchmark import gate1p_stats, gate_stats  # noqa: E402  # pylint: disable=wrong-import-position

METRICS = gate_stats.METRICS
LOST = gate1p_stats.LOST_DINO


def load_scores(root, subject, arm, seed):
    if arm == 'base':
        path = os.path.join(root, subject, 'base', 'scores.json')
    else:
        path = os.path.join(root, subject, f'{arm}_s{seed}', 'scores.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)['records']


def run_seeds(root, subject, arms):
    seeds = set()
    sdir = os.path.join(root, subject)
    for name in os.listdir(sdir):
        for arm in arms:
            if name.startswith(f'{arm}_s'):
                seeds.add(int(name[len(arm) + 2:]))
    return sorted(seeds)


def keep_seeds(recs, inf_seeds):
    return [r for r in recs if r['seed'] in inf_seeds]


def run_summary(recs):
    return {
        'n_images': len(recs),
        'lost': int(sum(r['dino'] < LOST for r in recs)),
        **{
            m: float(np.mean([r[m] for r in recs])) for m in METRICS
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--cand', default='O')
    ap.add_argument('--control', default='F')
    ap.add_argument('--inf-seeds', default='0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    inf_seeds = {int(s) for s in args.inf_seeds.split(',')}
    rng = np.random.default_rng(args.seed)
    subjects = sorted(
        d for d in os.listdir(args.root)
        if os.path.isdir(os.path.join(args.root, d)) and d != 'smoke')
    out = {
        'cand':
            args.cand,
        'control':
            args.control,
        'n_boot':
            args.n_boot,
        'bootstrap_seed':
            args.seed,
        'inference_seeds':
            sorted(inf_seeds),
        'lost_dino':
            LOST,
        'subjects': {},
        'runs': {},
        'notes': [
            'M5 real kernel (Metal int8 + fused S*dP), reduced set: 3+3 '
            'paired runs, 25 images per run (25 prompts x inference seed 0), '
            'not the h200 Gate 1\' set (can 5-24 + clock 3-22, 100 images).',
            '498 steps = 83 epochs x 6 images (mflux counts epochs x images);'
            ' the h200 Gate 1\' used 500.',
            'Inference: mflux bf16, LoRA unbaked, 512^2, 28 steps, '
            'guidance 4.0 (gate1.sh defaults), same for F and O.',
        ],
    }
    diffs = {}
    tables = {}
    missing = []
    n_per_run = None
    for subject in subjects:
        seeds = run_seeds(args.root, subject, (args.control, args.cand))
        sblock = {'seeds': seeds, 'runs': {}}
        lost = {args.control: {}, args.cand: {}}
        for seed in seeds:
            for arm in (args.control, args.cand):
                recs = load_scores(args.root, subject, arm, seed)
                if recs is None:
                    missing.append(f'{subject}/{arm}_s{seed}')
                    continue
                recs = keep_seeds(recs, inf_seeds)
                if n_per_run is None:
                    n_per_run = len(recs)
                assert len(recs) == n_per_run, (
                    f'{subject}/{arm}_s{seed}: {len(recs)} images, '
                    f'expected {n_per_run}')
                sblock['runs'][f'{arm}_s{seed}'] = run_summary(recs)
                lost[arm][seed] = int(sum(r['dino'] < LOST for r in recs))
                # pylint: disable=protected-access
                tables[(subject, str(seed), arm)] = gate_stats._grid(recs)
        base = load_scores(args.root, subject, 'base', 0)
        if base is not None:
            base = keep_seeds(base, inf_seeds)
            sblock['runs']['base'] = run_summary(base)
            tables[(subject, '-', 'base')] = gate_stats._grid(base)  # pylint: disable=protected-access
        paired = sorted(set(lost[args.control]) & set(lost[args.cand]))
        if paired:
            sblock['paired_seeds'] = paired
            d = np.array([
                100.0 * (lost[args.cand][k] - lost[args.control][k]) / n_per_run
                for k in paired
            ])
            diffs[subject] = d
            sblock['gate1p'] = gate1p_stats.stratified_bootstrap({subject: d},
                                                                 args.n_boot,
                                                                 rng)
            sblock['gate1p']['diff_pp'] = [float(x) for x in d]
            sblock['gate1p']['lost'] = {
                args.control: [lost[args.control][k] for k in paired],
                args.cand: [lost[args.cand][k] for k in paired],
            }
        out['subjects'][subject] = sblock
        out['runs'][subject] = sblock['runs']

    out['images_per_run'] = n_per_run
    if diffs:
        pooled = gate1p_stats.stratified_bootstrap(diffs, args.n_boot, rng)
        pooled['pass'] = bool(pooled['ci_pp'][1] < gate1p_stats.MARGIN_PP)
        pooled['reading'] = ('pass: upper bound < 5 pp' if pooled['pass'] else
                             'non-inferiority not shown (not evidence of harm)')
        pooled['subjects'] = sorted(diffs)
        out['gate1p'] = pooled

    has_base = all(
        any(t[0] == s and t[2] == 'base' for t in tables) for s in subjects)
    if tables and has_base:
        comp = gate_stats.compare(tables, (args.cand, args.control),
                                  base='base',
                                  n_boot=args.n_boot,
                                  rng=rng)
        out['margins'] = comp['margins']
        out['metrics'] = {
            m: {
                'raw': res['raw'],
                'normalized': res['normalized'],
                'aa_raw': res.get('aa_raw'),
                'by_subject': {
                    s: {
                        'mean': v['mean'],
                        'ci': v['ci']
                    } for s, v in res['subjects'].items()
                },
            } for m, res in comp['metrics'].items()
        }

    # Descriptive: the 100-image pilot runs (all four inference seeds).
    full = {}
    for subject in subjects:
        for arm in (args.control, args.cand):
            for seed in run_seeds(args.root, subject, (arm,)):
                recs = load_scores(args.root, subject, arm, seed)
                if recs is not None and len(recs) == 100:
                    full[f'{subject}/{arm}_s{seed}'] = {
                        '100_images': run_summary(recs),
                        '25_images_seed0': run_summary(keep_seeds(recs, {0})),
                    }
    if full:
        out['descriptive_100_image_runs'] = full

    out['missing'] = missing
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
        f.write('\n')
    print(
        json.dumps({k: out[k] for k in ('gate1p', 'missing') if k in out},
                   indent=1))


if __name__ == '__main__':
    main()
