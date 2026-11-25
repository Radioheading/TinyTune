"""Image-quality main table in the FourTune layout (#8, PI3 06:1x on #9).

Description only, no verdict. One row per subject: mean DINO / CLIP-I /
CLIP-T of bf16 train + bf16 inference ('none') and naive W8A8G8 train + W8A8
inference ('w8a8g8'), plus the no-LoRA base as reference. Each arm cell is
the mean over train-seed runs of the run mean over its 100 images; Delta is
w8a8g8 - none paired by train seed with a paired-t 95% CI across seeds
(a percentile bootstrap is too narrow at 3 seeds). Secondary: the Gate 1'
per-run loss-rate difference and its post-hoc threshold sensitivity, read
from results/gate1p/{naive,sensitivity}.json.

Every number is recomputed from the scores.json files; --check compares each
run with DB3's runs.csv and fails on any mismatch.

Usage (from the repo root):
  python -m benchmark.quality_table --root ~/inkling_dm/out/tinytune/gate1 \
      --check results/report/runs.csv --out results/report/quality_table.md
"""
import argparse
import csv
import json

import numpy as np

from benchmark import gate1p_stats as g1p

SEEDS = {
    'dog': range(3),
    'cat': range(3),
    'dog6': range(3),
    'can': range(25),
    'clock': range(23)
}
ARMS = ('none', 'w8a8g8')
METRICS = ('dino', 'clip_i', 'clip_t')
CSV_COLS = {
    'dino': 'mean_dino',
    'clip_i': 'mean_clip_i',
    'clip_t': 'mean_clip_t'
}
# Two-sided 95% t quantiles (t_0.975) for the degrees of freedom used here.
T975 = {2: 4.302653, 22: 2.073873, 24: 2.063899}
CSV_TOL = 1e-6


def run_stats(path):
    """Mean of each metric and the lost count of one complete run."""
    recs = g1p.read_records(path)
    assert recs is not None, f'{path}: not a complete 100-record scores.json'
    out = {m: float(np.mean([r[m] for r in recs])) for m in METRICS}
    out['lost'] = g1p.lost_count(recs)
    return out


def load(root):
    """{(subject, arm, seed or None): run stats} for the table's runs."""
    runs = {}
    for s, seeds in SEEDS.items():
        runs[(s, 'base', None)] = run_stats(f'{root}/{s}/base/scores.json')
        for arm in ARMS:
            for k in seeds:
                runs[(s, arm, k)] = run_stats(g1p.scores_path(root, s, arm, k))
    return runs


def check_csv(runs, path):
    """Assert DB3's runs.csv agrees with the recomputed value of every run."""
    with open(path, encoding='utf-8') as f:
        rows = {(r['subject'], r['arm'], int(r['seed']) if r['seed'] else None):
                r for r in csv.DictReader(f)}
    for key, st in runs.items():
        assert key in rows, f'{key} missing from {path}'
        row = rows[key]
        assert int(row['n_images']) == g1p.N_IMAGES, f'{key}: n_images'
        assert int(row['lost_dino_lt_0.3']) == st['lost'], f'{key}: lost'
        for m, col in CSV_COLS.items():
            assert abs(float(row[col]) - st[m]) < CSV_TOL, f'{key}: {col}'
    return len(runs)


def paired_t(d):
    """Mean and paired-t 95% CI of per-seed differences."""
    n = len(d)
    half = T975[n - 1] * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def table(runs):
    """Markdown lines: one table per metric, one row per subject."""
    names = {'dino': 'DINO', 'clip_i': 'CLIP-I', 'clip_t': 'CLIP-T'}
    lines = []
    for m in METRICS:
        lines += [
            f'### {names[m]}', '',
            '| 主体 | n run / 臂 | base | bf16 | naive | Δ naive − bf16 [95% CI] |',
            '|---|---|---|---|---|---|'
        ]
        for s, seeds in SEEDS.items():
            arm = {a: np.array([runs[(s, a, k)][m] for k in seeds]) for a in ARMS}
            mean, lo, hi = paired_t(arm['w8a8g8'] - arm['none'])
            lines.append(f'| {s} | {len(seeds)}(种子 {seeds.start}–'
                         f'{seeds.stop - 1}) | {runs[(s, "base", None)][m]:.4f} | '
                         f'{arm["none"].mean():.4f} | {arm["w8a8g8"].mean():.4f} | '
                         f'{mean:+.4f} [{lo:+.4f}, {hi:+.4f}] |')
        lines.append('')
    return lines


def secondary():
    """Markdown lines of the Gate 1' loss-rate difference and sensitivity."""
    with open('results/gate1p/sensitivity.json', encoding='utf-8') as f:
        sens = json.load(f)['lost_threshold']
    lines = [
        '| 丢失阈值(单图 DINO <) | naive − bf16 丢失率差 | 95% CI | can | clock |',
        '|---|---|---|---|---|'
    ]
    for t, b in sens.items():
        tag = '(Gate 1′ 判据)' if float(t) == g1p.LOST_DINO else '(事后敏感度)'
        p = b['pooled']
        lines.append(
            f'| {t} {tag} | {p["mean_pp"]:+.3f} pp | '
            f'[{p["ci_pp"][0]:+.2f}, {p["ci_pp"][1]:+.2f}] | '
            f'{b["can"]["mean_pp"]:+.2f} | {b["clock"]["mean_pp"]:+.2f} |')
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    ap.add_argument('--root', required=True, help='gate1 tree root')
    ap.add_argument('--check', help="DB3's runs.csv to verify against")
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    runs = load(args.root)
    checked = check_csv(runs, args.check) if args.check else 0
    md = [
        '# 画质主表(FourTune 口径,只作描述)', '',
        'bf16 = bf16 训练 + bf16 推理(`none`);naive = naive W8A8G8 训练 + W8A8 '
        '推理(`w8a8g8`);base = 不挂 LoRA 的底座(1 个 run)。每个 run 100 张图'
        '(25 prompt × 推理种子 0–3),各训练、出图 1 次,实测。臂的格子 = 各 run 均值'
        '再对训练种子取平均。Δ = naive − bf16,按训练种子配对,95% CI 是跨种子的'
        '配对 t 区间。只作描述,不做判决。can 的种子 0–24 和 clock 的 0–22 含'
        '促成 Gate 1′ 的探索种子(can 0–4、clock 0–2)。', ''
    ] + table(runs) + [
        '', '## 次要:逐 run 丢失率差(Gate 1′,can 种子 5–24、clock 3–22,每臂 40 个 run)',
        '', '分层 bootstrap 10⁴ 次,两主体等权;0.3 是写死的判据,0.25 / 0.35 是事后做的,只作描述。', ''
    ] + secondary() + [
        '', f'来源:各 run 的 `scores.json`(`--root` 下)。'
        f'DB3 的 `runs.csv` 已逐行复核 {checked} 个 run(均值误差 < {CSV_TOL},丢失数相等)。'
        '生成:`python -m benchmark.quality_table`。'
    ]
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
