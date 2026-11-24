"""Gate 1 statistics (E2 #8): paired non-inferiority of a quantized arm.

Criterion as revised by the PI on #8 (23:15 UTC), fixed before any Gate 1
result. Inputs are dreambooth_score.py jsons, listed either in a TSV manifest
(columns subject, train_seed, arm, scores; the no-LoRA base arm uses
train_seed '-') or found in a gate1.sh output tree,
<root>/<subject>/{<arm>_s<seed>,base}/scores.json. For each
--compare TREAT:CONTROL and each metric:
  - Delta = TREAT - CONTROL per image, paired on (subject, train seed, prompt,
    inference seed).
  - 95% CI of the mean Delta by hierarchical bootstrap: resample
    subject x train-seed clusters, then prompts within each cluster; the
    inference seeds of a drawn prompt stay together.
  - DINO / CLIP-I pass if the CI lower bound > -delta, where delta is 5% of
    the subject's CONTROL-over-base gain. Each cluster's Delta is divided by
    its subject's delta, so with several subjects the pooled bound is
    compared with -1.
  - CLIP-T passes if the whole CI lies within +-0.01 (+-0.005 would fail
    about 6-35% of equal arms, #8; the cost is no power against 0.005 shifts).
  - Per subject (3 clusters each) the same numbers are reported as
    description only; a subject whose point estimate is below -delta
    (CLIP-T: outside +-margin) is flagged for a look at its images.
  - A/A: the same statistic for CONTROL(seed a) - CONTROL(seed b) over all
    train-seed pairs of a subject, as a secondary reference.
It also reports the variance components of Delta (cluster / prompt /
inference seed) and the CI half-width they predict for a design, to check
whether an arm has enough images.

Usage:
  python benchmark/gate_stats.py --manifest m.tsv --compare int8:bf16 \
      --base base --out stats.json
  python benchmark/gate_stats.py --tree ~/inkling_dm/out/tinytune/gate1 \
      --compare w8a8g8:none --out stats.json
"""
import argparse
import csv
import itertools
import json
import os
import re

import numpy as np

METRICS = ('dino', 'clip_i', 'clip_t')
RELATIVE = ('dino', 'clip_i')
CLIP_T_MARGIN = 0.01
GAIN_FRACTION = 0.05


def _grid(records):
    prompts = sorted({r['prompt'] for r in records})
    seeds = sorted({r['seed'] for r in records})
    assert len(records) == len(prompts) * len(seeds), 'incomplete grid'
    grid = {m: np.full((len(prompts), len(seeds)), np.nan) for m in METRICS}
    for r in records:
        for m in METRICS:
            grid[m][prompts.index(r['prompt']), seeds.index(r['seed'])] = r[m]
    return grid


def load_table(rows):
    """{(subject, train_seed, arm): {metric: [prompt, inference seed] arr}}."""
    table = {}
    for row in rows:
        with open(row['scores'], encoding='utf-8') as g:
            grid = _grid(json.load(g)['records'])
        table[(row['subject'], row['train_seed'], row['arm'])] = grid
    shapes = {g['dino'].shape for g in table.values()}
    # A run still generating would otherwise enter as a smaller grid.
    assert len(shapes) == 1, f'arms have different prompt x seed grids {shapes}'
    return table


def read_manifest(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def manifest_from_tree(root):
    """Manifest rows for every scores.json in a gate1.sh output tree."""
    rows = []
    for subject in sorted(os.listdir(root)):
        sdir = os.path.join(root, subject)
        if not os.path.isdir(sdir):
            continue
        for run in sorted(os.listdir(sdir)):
            scores = os.path.join(sdir, run, 'scores.json')
            m = re.fullmatch(r'(.+)_s(\d+)', run)
            if not os.path.exists(scores):
                continue
            if run == 'base':
                rows.append({
                    'subject': subject,
                    'train_seed': '-',
                    'arm': 'base',
                    'scores': scores
                })
            elif m:
                rows.append({
                    'subject': subject,
                    'train_seed': m.group(2),
                    'arm': m.group(1),
                    'scores': scores
                })
    return rows


def train_seeds(table, subject, arm):
    return sorted(t for s, t, a in table if s == subject and a == arm)


def subjects(table):
    return sorted({s for s, t, _ in table if t != '-'})


def deltas(table, treat, control, metric):
    """Paired Delta arrays for every (subject, train seed) with both arms."""
    out = {}
    for subject in subjects(table):
        for t in train_seeds(table, subject, control):
            if (subject, t, treat) not in table:
                continue
            x = table[(subject, t, treat)][metric]
            y = table[(subject, t, control)][metric]
            assert x.shape == y.shape, f'{subject}/{t}: grids differ'
            out[(subject, t)] = x - y
    return out


def aa_deltas(table, control, metric):
    """A/A Delta: CONTROL(seed a) - CONTROL(seed b) for train seeds a < b."""
    out = {}
    for subject in subjects(table):
        seeds = train_seeds(table, subject, control)
        for a, b in itertools.combinations(seeds, 2):
            x = table[(subject, a, control)][metric]
            y = table[(subject, b, control)][metric]
            out[(subject, f'{a}-{b}')] = x - y
    return out


def hier_bootstrap(clusters, n_boot, rng):
    """Bootstrap grand means: resample clusters, then prompts within each."""
    pm = np.stack([c.mean(axis=1) for c in clusters])  # [cluster, prompt]
    n_c, n_p = pm.shape
    ci = rng.integers(0, n_c, size=(n_boot, n_c))
    pi = rng.integers(0, n_p, size=(n_boot, n_c, n_p))
    return pm[ci[:, :, None], pi].mean(axis=(1, 2))


def variance_components(clusters):
    """Moment estimates of the cluster, prompt and inference-seed variances."""
    x = np.stack(clusters)  # [cluster, prompt, seed]
    n_c, n_p, n_s = x.shape
    seed_var = x.var(axis=2, ddof=1).mean() if n_s > 1 else np.nan
    prompt_means = x.mean(axis=2)
    prompt_var = prompt_means.var(axis=1, ddof=1).mean() - seed_var / n_s
    prompt_var = max(prompt_var, 0.0)
    cluster_var = np.nan
    if n_c > 1:
        cluster_var = prompt_means.mean(axis=1).var(ddof=1)
        cluster_var -= (prompt_var + seed_var / n_s) / n_p
        cluster_var = max(cluster_var, 0.0)
    return {
        'cluster': float(cluster_var),
        'prompt': float(prompt_var),
        'seed': float(seed_var),
    }


def predicted_halfwidth(var, n_clusters, n_prompts, n_seeds):
    """95% CI half-width of the mean Delta for a design."""
    v = var['cluster'] / n_clusters
    v += var['prompt'] / (n_clusters * n_prompts)
    v += var['seed'] / (n_clusters * n_prompts * n_seeds)
    return 1.96 * float(np.sqrt(v))


def margins(table, control, base):
    """delta per subject and metric (CLIP-T: the fixed margin)."""
    out = {}
    for subject in subjects(table):
        b = table[(subject, '-', base)]
        ctrl = [
            table[(subject, t, control)]
            for t in train_seeds(table, subject, control)
        ]
        assert ctrl, f'{subject}: no {control} arm'
        out[subject] = {}
        for m in METRICS:
            gain = float(np.mean([c[m].mean() for c in ctrl]) - b[m].mean())
            delta = CLIP_T_MARGIN
            if m in RELATIVE:
                assert gain > 0, f'{subject} {m}: {control} <= {base}'
                delta = GAIN_FRACTION * gain
            out[subject][m] = {'gain': gain, 'delta': delta}
    return out


def summarize(clusters, scale, n_boot, rng):
    """Mean Delta / scale[subject] and its bootstrap 95% CI."""
    keys = sorted(clusters)
    xs = [clusters[k] / scale[k[0]] for k in keys]
    lo, hi = np.percentile(hier_bootstrap(xs, n_boot, rng), [2.5, 97.5])
    return {
        'mean': float(np.mean([x.mean() for x in xs])),
        'ci': [float(lo), float(hi)],
        'clusters': {
            f'{s}/{t}': float(x.mean()) for (s, t), x in zip(keys, xs)
        },
        'n_images': int(sum(x.size for x in xs)),
    }


def by_subject(clusters, scale, n_boot, rng):
    """summarize() per subject; descriptive only (few clusters each)."""
    out = {}
    for subject in sorted({s for s, _ in clusters}):
        sub = {k: v for k, v in clusters.items() if k[0] == subject}
        out[subject] = summarize(sub, scale, n_boot, rng)
        out[subject]['flag'] = bool(out[subject]['mean'] < -1.0)
    return out


def passes(metric, normalized):
    """Gate verdict on a CI already divided by the margin."""
    lo, hi = normalized['ci']
    if metric in RELATIVE:
        return bool(lo > -1.0)
    return bool(lo > -1.0 and hi < 1.0)


def compare(table, pair, *, base, n_boot, rng):
    """All statistics for one (TREAT, CONTROL) pair."""
    treat, control = pair
    marg = margins(table, control, base)
    unit = {s: 1.0 for s in marg}
    out = {'treat': treat, 'control': control, 'margins': marg, 'metrics': {}}
    for m in METRICS:
        d = deltas(table, treat, control, m)
        assert d, f'no clusters with both {treat} and {control}'
        norm = {s: mm[m]['delta'] for s, mm in marg.items()}
        res = {
            'raw': summarize(d, unit, n_boot, rng),
            'normalized': summarize(d, norm, n_boot, rng),
            'variance': variance_components(list(d.values())),
        }
        res['pass'] = passes(m, res['normalized'])
        res['subjects'] = by_subject(d, norm, n_boot, rng)
        if m not in RELATIVE:
            for s in res['subjects'].values():
                s['flag'] = bool(abs(s['mean']) > 1.0)
        aa = aa_deltas(table, control, m)
        if aa:
            res['aa_raw'] = summarize(aa, unit, n_boot, rng)
            res['aa_normalized'] = summarize(aa, norm, n_boot, rng)
            res['aa_variance'] = variance_components(list(aa.values()))
        out['metrics'][m] = res
    return out


def _print(result):
    for m, res in result['metrics'].items():
        raw, nrm = res['raw'], res['normalized']
        print(f"{result['treat']}-{result['control']} {m}: "
              f"mean {raw['mean']:+.4f} "
              f"CI [{raw['ci'][0]:+.4f}, {raw['ci'][1]:+.4f}] "
              f"/delta [{nrm['ci'][0]:+.2f}, {nrm['ci'][1]:+.2f}] "
              f"pass={res['pass']}")
        for s, sub in res['subjects'].items():
            print(f"  {s}: /delta mean {sub['mean']:+.2f} "
                  f"[{sub['ci'][0]:+.2f}, {sub['ci'][1]:+.2f}]"
                  f"{'  FLAG' if sub['flag'] else ''}")
        if 'aa_normalized' in res:
            aa = res['aa_normalized']
            print(f"  A/A /delta mean {aa['mean']:+.2f} "
                  f"[{aa['ci'][0]:+.2f}, {aa['ci'][1]:+.2f}]")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--manifest', help='TSV: subject, train_seed, arm, scores')
    src.add_argument('--tree', help='gate1.sh output root')
    ap.add_argument('--compare',
                    required=True,
                    nargs='+',
                    help='TREAT:CONTROL arm names')
    ap.add_argument('--base', default='base', help='no-LoRA base arm name')
    ap.add_argument('--design',
                    default='15,25,4',
                    help='clusters,prompts,seeds for the predicted half-width')
    ap.add_argument('--n_boot', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = read_manifest(a.manifest) if a.manifest else manifest_from_tree(
        a.tree)
    table = load_table(rows)
    design = [int(x) for x in a.design.split(',')]
    rng = np.random.default_rng(a.seed)
    results = []
    for pair in a.compare:
        r = compare(table,
                    pair.split(':'),
                    base=a.base,
                    n_boot=a.n_boot,
                    rng=rng)
        for res in r['metrics'].values():
            res['predicted_halfwidth'] = predicted_halfwidth(
                res['variance'], *design)
        results.append(r)
        _print(r)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump({
            'design': design,
            'n_boot': a.n_boot,
            'results': results
        },
                  f,
                  indent=1)


if __name__ == '__main__':
    main()
