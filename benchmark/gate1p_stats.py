"""Gate 1' statistics (#8, PI2 01:28 UTC): per-run subject-loss rates.

The criterion was fixed before any can seed 5-9 score was seen; this file
implements it and nothing else. A run is one LoRA (subject, arm, train seed)
with 100 images (25 prompts x inference seeds 0-3, gate1.sh); an image whose
DINO score is below 0.3 counts as lost, and the run's loss rate is lost / 100.

Subcommands
  gate1p   The Gate 1' verdict for one candidate arm against bf16 ('none').
           1. Primary: can train seeds 5-24 and clock 3-22 (unseen seeds).
           3. Paired difference candidate - none per train seed; mean within
              a subject, then the two subjects weighted equally. 95% CI by a
              bootstrap that resamples train seeds within each subject
              (10^4 draws, 2.5 / 97.5 percentiles). Pass if the upper bound
              < 5 percentage points; otherwise "non-inferiority not shown"
              (never "harmful": one severe run costs 13-20 pp, so 5 pp only
              rules out large gaps).
           Description only: can 0-4 and clock 0-2 (the seeds that prompted
           the new criterion); 4. severe runs (can >= 18 lost, clock >= 10,
           fixed thresholds); 5. guard rail dog / cat / dog6 seeds 0-2, FLAG
           any run with >= 5 lost; 6. the old 15-cluster criterion
           (gate_stats.compare on the five subjects' seeds 0-2).
           7. No run is dropped: an incomplete primary set is an error.
  e6b      E6b (#8, 00:40): can seeds 5-9, candidate - none paired by run,
           bootstrap 95% CI (same method), upper bound < 5 pp; plus the exact
           two-sided sign-flip permutation p. Seeds 0-9 as description.
  progress Completion counts only (no loss counts, no effect sizes), for
           reporting while runs are still being trained or scored.

Usage:
  python benchmark/gate1p_stats.py gate1p \
      --root ~/inkling_dm/out/tinytune/gate1 \
      --cand w8a8g8 --out results/gate1p/naive.json
  python benchmark/gate1p_stats.py e6b --root ... \
      --cand w8a8g8 w8a8g8_sr --out ...
  python benchmark/gate1p_stats.py progress --root ... --cand w8a8g8
"""
import argparse
import itertools
import json
import os

import numpy as np

LOST_DINO = 0.3
N_IMAGES = 100
MARGIN_PP = 5.0
N_BOOT = 10000
CONTROL = 'none'
PRIMARY = {'can': range(5, 25), 'clock': range(3, 23)}
EXPLORED = {'can': range(0, 5), 'clock': range(0, 3)}
SEVERE = {'can': 18, 'clock': 10}
GUARD = {'dog': range(3), 'cat': range(3), 'dog6': range(3)}
GUARD_FLAG = 5
OLD_SUBJECTS = ('dog', 'cat', 'can', 'dog6', 'clock')
E6B_SEEDS = range(5, 10)
E6B_DESCRIPTIVE = range(0, 10)


def scores_path(root, subject, arm, seed):
    return os.path.join(root, subject, f'{arm}_s{seed}', 'scores.json')


def read_records(path):
    """Records of a complete 25 x 4 run, or None if missing / incomplete."""
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        recs = json.load(f)['records']
    keys = {(r['prompt'], r['seed']) for r in recs}
    if len(recs) != N_IMAGES or len(keys) != N_IMAGES:
        return None
    return recs


def lost_count(recs):
    return int(sum(r['dino'] < LOST_DINO for r in recs))


def load_lost(root, subject, arm, seeds):
    """{seed: lost count}; raises if any run is missing or incomplete."""
    out, missing = {}, []
    for k in seeds:
        recs = read_records(scores_path(root, subject, arm, k))
        if recs is None:
            missing.append(k)
        else:
            out[k] = lost_count(recs)
    if missing:
        raise SystemExit(f'{subject}/{arm}: no complete scores.json for '
                         f'seeds {missing} (rule 7: no run is dropped)')
    return out


def paired_pp(cand, ctrl):
    """Per-seed difference in percentage points, ordered by seed."""
    assert sorted(cand) == sorted(ctrl)
    return np.array(
        [100.0 * (cand[k] - ctrl[k]) / N_IMAGES for k in sorted(ctrl)])


def stratified_bootstrap(diffs, n_boot, rng):
    """Equal-weight mean over subjects of within-subject mean diffs.

    diffs: {subject: 1-d array of paired per-seed diffs (pp)}. Train seeds
    are resampled with replacement within each subject.
    """
    point = float(np.mean([d.mean() for d in diffs.values()]))
    draws = np.zeros(n_boot)
    for d in diffs.values():
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        draws += d[idx].mean(axis=1)
    draws /= len(diffs)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {'mean_pp': point, 'ci_pp': [float(lo), float(hi)]}


def sign_flip_p(d):
    """Exact two-sided sign-flip permutation p of the mean paired diff."""
    obs = abs(d.mean())
    stats = [
        abs((d * np.array(s)).mean())
        for s in itertools.product((1, -1), repeat=len(d))
    ]
    return float(np.mean(np.array(stats) >= obs - 1e-12))


def describe_runs(lost, threshold=None):
    vals = [lost[k] for k in sorted(lost)]
    out = {
        'seeds': sorted(lost),
        'lost': vals,
        'mean_rate_pp': float(np.mean(vals)) * 100.0 / N_IMAGES
    }
    if threshold is not None:
        n = sum(v >= threshold for v in vals)
        out['severe'] = {
            'threshold': threshold,
            'count': int(n),
            'of': len(vals),
            'fraction': n / len(vals)
        }
    return out


def subject_block(root, subject, cand, seeds, *, n_boot, rng):
    ctrl = load_lost(root, subject, CONTROL, seeds)
    trt = load_lost(root, subject, cand, seeds)
    d = paired_pp(trt, ctrl)
    block = {
        'n_pairs': len(d),
        'diff_pp': d.tolist(),
        CONTROL: describe_runs(ctrl, SEVERE.get(subject)),
        cand: describe_runs(trt, SEVERE.get(subject))
    }
    block.update(stratified_bootstrap({subject: d}, n_boot, rng))
    return block, d


def old_criterion(root, cand, n_boot, rng):
    """gate_stats.compare on the 15 clusters (5 subjects x seeds 0-2)."""
    # pylint: disable=import-outside-toplevel
    try:
        from benchmark import gate_stats
    except ImportError:  # run as a script: benchmark/ itself is on sys.path
        import gate_stats
    rows = []
    for s in OLD_SUBJECTS:
        rows.append({
            'subject': s,
            'train_seed': '-',
            'arm': 'base',
            'scores': os.path.join(root, s, 'base', 'scores.json')
        })
        for arm, k in itertools.product((CONTROL, cand), range(3)):
            rows.append({
                'subject': s,
                'train_seed': str(k),
                'arm': arm,
                'scores': scores_path(root, s, arm, k)
            })
    res = gate_stats.compare(gate_stats.load_table(rows), (cand, CONTROL),
                             base='base',
                             n_boot=n_boot,
                             rng=rng)
    return {
        m: {
            'normalized': r['normalized'],
            'raw': r['raw'],
            'pass': r['pass']
        } for m, r in res['metrics'].items()
    }


def run_gate1p(args):
    rng = np.random.default_rng(args.seed)
    out = {
        'cand': args.cand,
        'control': CONTROL,
        'lost_dino': LOST_DINO,
        'margin_pp': MARGIN_PP,
        'n_boot': args.n_boot,
        'primary': {},
        'explored': {},
        'guard': {}
    }
    diffs = {}
    for s, seeds in PRIMARY.items():
        out['primary'][s], diffs[s] = subject_block(args.root,
                                                    s,
                                                    args.cand,
                                                    seeds,
                                                    n_boot=args.n_boot,
                                                    rng=rng)
    pooled = stratified_bootstrap(diffs, args.n_boot, rng)
    pooled['pass'] = bool(pooled['ci_pp'][1] < MARGIN_PP)
    pooled['reading'] = ('pass: upper bound < 5 pp' if pooled['pass'] else
                         'non-inferiority not shown (not evidence of harm)')
    out['verdict'] = pooled
    for s, seeds in EXPLORED.items():
        out['explored'][s], _ = subject_block(args.root,
                                              s,
                                              args.cand,
                                              seeds,
                                              n_boot=args.n_boot,
                                              rng=rng)
    if not args.skip_descriptive:
        for s, seeds in GUARD.items():
            g = {}
            for arm in (CONTROL, args.cand):
                lost = load_lost(args.root, s, arm, seeds)
                g[arm] = {
                    'lost': [lost[k] for k in seeds],
                    'flag': any(v >= GUARD_FLAG for v in lost.values())
                }
            out['guard'][s] = g
        out['old_15_cluster'] = old_criterion(args.root, args.cand, args.n_boot,
                                              rng)
    return out


def run_e6b(args):
    rng = np.random.default_rng(args.seed)
    out = {
        'control': CONTROL,
        'lost_dino': LOST_DINO,
        'margin_pp': MARGIN_PP,
        'n_boot': args.n_boot,
        'subject': 'can',
        'arms': {}
    }
    for cand in args.cand:
        res = {}
        for name, seeds in (('main', E6B_SEEDS), ('descriptive_0_9',
                                                  E6B_DESCRIPTIVE)):
            block, d = subject_block(args.root,
                                     'can',
                                     cand,
                                     seeds,
                                     n_boot=args.n_boot,
                                     rng=rng)
            block['sign_flip_p'] = sign_flip_p(d)
            if name == 'main':
                block['pass'] = bool(block['ci_pp'][1] < MARGIN_PP)
            res[name] = block
        out['arms'][cand] = res
    return out


def run_progress(args):
    """Counts of complete runs only; no score is read beyond its length."""
    out = {}
    for s, seeds in PRIMARY.items():
        for arm in [CONTROL] + args.cand:
            scored = [
                k for k in seeds
                if read_records(scores_path(args.root, s, arm, k)) is not None
            ]
            imgs = 0
            for k in seeds:
                d = os.path.join(args.root, s, f'{arm}_s{k}')
                if os.path.isdir(d) and sum(
                        f.endswith('.png') for f in os.listdir(d)) >= N_IMAGES:
                    imgs += 1
            out[f'{s}/{arm}'] = {
                'seeds': f'{seeds.start}-{seeds.stop - 1}',
                'images_complete': imgs,
                'scored': len(scored),
                'of': len(seeds)
            }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    ap.add_argument('cmd', choices=('gate1p', 'e6b', 'progress'))
    ap.add_argument('--root', required=True, help='gate1 tree root')
    ap.add_argument('--cand', nargs='+', default=['w8a8g8'])
    ap.add_argument('--n_boot', type=int, default=N_BOOT)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip_descriptive',
                    action='store_true',
                    help='gate1p without guard rail / old criterion')
    ap.add_argument('--out')
    args = ap.parse_args()
    if args.cmd == 'gate1p':
        assert len(args.cand) == 1, 'gate1p takes one candidate arm'
        args.cand = args.cand[0]
        res = run_gate1p(args)
    elif args.cmd == 'e6b':
        res = run_e6b(args)
    else:
        res = run_progress(args)
    text = json.dumps(res, indent=1)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
