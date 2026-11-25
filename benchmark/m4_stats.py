"""M4 statistics (#16, PI3 05:0x): M5-trained LoRAs vs the h200 emulation.

Implements the criteria fixed before any M4 number, nothing else. Arms
(M5 queue A B C C B A, seeds 0 0 0 1 1 1, subject dog; the official
group A C C A has no B, which is then left out): A = mflux bf16,
B = int8 fused, C = int8 fused + bf16 attention. Each M5 LoRA is converted
to diffusers and generates the Gate 1 grid (25 prompts x inference seeds
0-3) scored by dreambooth_score.py.

  0. Conversion check: mean DINO of each M5 A run lies within
     [min - 0.03, max + 0.03] of h200 dog none_s0-2. If not, stop here.
  1. Binding failure: every M5 run loses <= 5 / 100 images (DINO < 0.3).
  2. Paired difference C - A per seed (B - A description): DINO / CLIP-I
     Delta / delta and CLIP-T Delta each within [min, max] of the h200 Gate 1
     15 clusters (naive - bf16). delta = h200 dog delta (gate_stats.margins).
  3. Loss: |mean over 500 steps of the per-step C - A loss| <= 3 x 0.0033.

Usage (from the repo root):
  python -m benchmark.m4_stats --h200_root ~/inkling_dm/out/tinytune/gate1 \
      --scores A:0:path/scores.json ... C:1:path/scores.json \
      --loss A:0:path/loss.csv ... --out results/m4/stats.json
"""
import argparse
import csv
import json

import numpy as np

from benchmark import gate1p_stats as g1p
from benchmark import gate_stats

CONVERT_TOL = 0.03
MAX_LOST = 5
LOSS_NOISE = 0.0033  # h200 #7
LOSS_K = 3
STEPS = 500
SEEDS = (0, 1)
METRICS = ('dino', 'clip_i', 'clip_t')


def parse_runs(specs):
    """{(arm, seed): path} from ARM:SEED:PATH; A and C required, B optional."""
    out = {}
    for spec in specs:
        arm, seed, path = spec.split(':', 2)
        out[(arm, int(seed))] = path
    need = {(a, s) for a in ('A', 'C') for s in SEEDS}
    with_b = need | {('B', s) for s in SEEDS}
    assert set(out) in (need, with_b), (
        f'need {sorted(need)} (+ B for both seeds), got {sorted(out)}')
    return out


def grid(path):
    """{metric: [prompt, inference seed] array} of one complete run."""
    recs = g1p.read_records(path)
    assert recs is not None, f'{path}: not a complete 100-record scores.json'
    return gate_stats._grid(recs)  # pylint: disable=protected-access


def h200_reference(root):
    """Dog none_s0-2 DINO means, dog delta, and the 15-cluster ranges."""
    rows = [{
        'subject': 'dog',
        'train_seed': '-',
        'arm': 'base',
        'scores': f'{root}/dog/base/scores.json'
    }] + [{
        'subject': 'dog',
        'train_seed': str(k),
        'arm': 'none',
        'scores': g1p.scores_path(root, 'dog', 'none', k)
    } for k in range(3)]
    table = gate_stats.load_table(rows)
    dog_means = [
        float(table[('dog', str(k), 'none')]['dino'].mean()) for k in range(3)
    ]
    delta = {
        m: v['delta']
        for m, v in gate_stats.margins(table, 'none', 'base')['dog'].items()
    }
    with open('results/gate1p/naive.json', encoding='utf-8') as f:
        old = json.load(f)['old_15_cluster']
    ranges = {}
    for m in METRICS:
        key = 'raw' if m == 'clip_t' else 'normalized'
        c = old[m][key]['clusters'].values()
        ranges[m] = [float(min(c)), float(max(c))]
    return {'dog_none_dino': dog_means, 'dog_delta': delta, 'ranges': ranges}


def paired(grids, arm, seed, ref):
    """Delta (and Delta / delta) of arm - A for one seed, checked vs range."""
    out = {}
    for m in METRICS:
        d = float((grids[(arm, seed)][m] - grids[('A', seed)][m]).mean())
        val = d if m == 'clip_t' else d / ref['dog_delta'][m]
        lo, hi = ref['ranges'][m]
        out[m] = {'delta': d, 'compared': val, 'in_range': lo <= val <= hi}
    return out


def read_loss(path):
    """Per-step loss of an M5 run (mflux_baseline CSV: step,...,loss)."""
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    steps = [int(r['step']) for r in rows]
    assert steps == list(range(1, STEPS + 1)), f'{path}: steps not 1..{STEPS}'
    return np.array([float(r['loss']) for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    ap.add_argument('--h200_root', required=True, help='gate1 tree root')
    ap.add_argument('--scores', nargs='+', required=True, help='ARM:SEED:PATH')
    ap.add_argument('--loss',
                    nargs='+',
                    help='ARM:SEED:PATH (M5 per-step loss CSV)')
    ap.add_argument('--out')
    args = ap.parse_args()

    ref = h200_reference(args.h200_root)
    grids = {k: grid(p) for k, p in parse_runs(args.scores).items()}
    res = {'h200_reference': ref}

    lo = min(ref['dog_none_dino']) - CONVERT_TOL
    hi = max(ref['dog_none_dino']) + CONVERT_TOL
    a_means = {s: float(grids[('A', s)]['dino'].mean()) for s in SEEDS}
    res['c0_conversion'] = {
        'interval': [lo, hi],
        'A_mean_dino': a_means,
        'pass': all(lo <= v <= hi for v in a_means.values())
    }
    lost = {
        f'{a}_s{s}': int((grids[(a, s)]['dino'] < g1p.LOST_DINO).sum())
        for a, s in sorted(grids)
    }
    res['c1_binding'] = {
        'lost': lost,
        'max_allowed': MAX_LOST,
        'pass': all(v <= MAX_LOST for v in lost.values())
    }
    c2 = {f'C-A_s{s}': paired(grids, 'C', s, ref) for s in SEEDS}
    res['c2_paired'] = c2
    res['c2_paired']['pass'] = all(
        v['in_range'] for blk in c2.values() for v in blk.values())
    if ('B', 0) in grids:
        res['description_B-A'] = {
            f's{s}': paired(grids, 'B', s, ref) for s in SEEDS
        }
    if args.loss:
        loss = {k: read_loss(p) for k, p in parse_runs(args.loss).items()}
        diff = {
            f's{s}': float((loss[('C', s)] - loss[('A', s)]).mean())
            for s in SEEDS
        }
        res['c3_loss'] = {
            'mean_C-A': diff,
            'limit': LOSS_K * LOSS_NOISE,
            'pass': all(abs(v) <= LOSS_K * LOSS_NOISE for v in diff.values())
        }
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
