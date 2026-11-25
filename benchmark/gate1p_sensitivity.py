"""Gate 1' post-hoc sensitivity (#9 task book H23; description only).

The Gate 1' verdict (#8 PI2 01:28) uses a fixed lost threshold of DINO < 0.3.
This script asks one question after the fact: does "upper bound < 5 pp" hold
only at 0.3? It recomputes, on the same primary runs and with the same paired
stratified bootstrap as gate1p_stats.py, (a) the per-run loss-rate difference
at other thresholds and (b) a threshold-free reading, the paired difference of
each run's mean subject DINO. Nothing here changes the verdict.

Usage (from the repo root):
  python -m benchmark.gate1p_sensitivity --root ~/inkling_dm/out/tinytune/gate1 \
      --cand w8a8g8 --out results/gate1p/sensitivity.json
"""
import argparse
import json
import os

import numpy as np

from benchmark import gate1p_stats as g1p


def load_runs(root, subject, arm, seeds):
    """{seed: array of the 100 per-image DINO scores}; all runs must exist."""
    out = {}
    for k in seeds:
        recs = g1p.read_records(g1p.scores_path(root, subject, arm, k))
        assert recs is not None, f'{subject}/{arm}_s{k}: incomplete scores'
        out[k] = np.array([r['dino'] for r in recs])
    return out


def paired(cand, ctrl, stat):
    """Per-seed stat(cand) - stat(ctrl), ordered by seed."""
    return np.array([stat(cand[k]) - stat(ctrl[k]) for k in sorted(ctrl)])


def reading(diffs, n_boot, seed, margin=None):
    """Per-subject and pooled bootstrap means / CIs (same method as Gate 1').

    Subjects are drawn before the pool, the order gate1p_stats uses, so at
    the 0.3 threshold the result reproduces results/gate1p/naive.json.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for s, d in diffs.items():
        out[s] = g1p.stratified_bootstrap({s: d}, n_boot, rng)
        out[s]['diff'] = [round(float(x), 4) for x in d]
    out['pooled'] = g1p.stratified_bootstrap(diffs, n_boot, rng)
    if margin is not None:
        out['pooled']['upper_below_margin'] = bool(
            out['pooled']['ci_pp'][1] < margin)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    ap.add_argument('--root', required=True, help='gate1 tree root')
    ap.add_argument('--cand', default='w8a8g8')
    ap.add_argument('--thresholds',
                    type=float,
                    nargs='+',
                    default=[0.25, 0.3, 0.35])
    ap.add_argument('--n_boot', type=int, default=g1p.N_BOOT)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out')
    args = ap.parse_args()

    runs = {
        s: {
            arm: load_runs(args.root, s, arm, seeds)
            for arm in (g1p.CONTROL, args.cand)
        } for s, seeds in g1p.PRIMARY.items()
    }
    res = {
        'note': 'post-hoc sensitivity, description only; verdict unchanged',
        'cand': args.cand,
        'control': g1p.CONTROL,
        'n_boot': args.n_boot,
        'seed': args.seed,
        'n_runs_per_arm': {s: len(v) for s, v in g1p.PRIMARY.items()},
        'lost_threshold': {},
    }
    for t in args.thresholds:
        lost = lambda x, t=t: 100.0 * float(np.sum(x < t)) / g1p.N_IMAGES
        diffs = {
            s: paired(r[args.cand], r[g1p.CONTROL], lost)
            for s, r in runs.items()
        }
        block = reading(diffs, args.n_boot, args.seed, g1p.MARGIN_PP)
        for s, r in runs.items():
            block[s]['mean_rate_pp'] = {
                arm: float(np.mean([lost(x) for x in r[arm].values()]))
                for arm in r
            }
        res['lost_threshold'][str(t)] = block
    # Threshold-free: diff in mean DINO, reported in DINO units (x 1, the
    # 'mean_pp' / 'ci_pp' keys keep the bootstrap helper's names).
    diffs = {
        s: paired(r[args.cand], r[g1p.CONTROL], lambda x: float(x.mean()))
        for s, r in runs.items()
    }
    res['mean_dino'] = reading(diffs, args.n_boot, args.seed)
    res['mean_dino']['units'] = 'DINO (cand - control), not pp'
    for s, r in runs.items():
        res['mean_dino'][s]['arm_mean'] = {
            arm: float(np.mean([x.mean() for x in r[arm].values()]))
            for arm in r
        }
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
