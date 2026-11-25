"""Report figures for the image-quality section (#9 task book H23).

Subcommands
  paired   Gate 1' per-run lost counts (DINO < 0.3), bf16 vs naive W8A8G8,
           one line per train seed, can and clock primary seeds; bf16 runs
           at or above the fixed severe threshold (gate1p_stats.SEVERE) are
           labelled with their seed.
  montage  5 subjects x {base, bf16, naive}, same prompt and inference seed.
           Selection rule, fixed before looking at any image: train seed 0
           (the first seed of every subject), prompts 0 / 5 / 10, inference
           seed 0. Each tile is captioned with its DINO score.

Usage (from the repo root):
  python -m benchmark.report_figures paired --root ~/inkling_dm/out/tinytune/gate1 \
      --out results/report/gate1p_paired.png
  python -m benchmark.report_figures montage --root ... \
      --out results/report/montage.png
"""
import argparse
import json
import os

import matplotlib
import numpy as np
from PIL import Image

from benchmark import gate1p_stats as g1p

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position,ungrouped-imports

# Categorical slots 1-2 of the dataviz reference palette (as plot_loss.py).
BF16_COLOR = '#2a78d6'
NAIVE_COLOR = '#eb6834'
INK = '#333333'
MUTED = '#9a9a9a'
CAND = 'w8a8g8'
SUBJECTS = ('dog', 'cat', 'can', 'dog6', 'clock')
ARMS = (('base', 'base (no LoRA)'), ('none_s0', 'bf16 LoRA'),
        ('w8a8g8_s0', 'naive W8A8G8 LoRA'))
PROMPTS = (0, 5, 10)
INFER_SEED = 0
TILE = 224


def plot_paired(root, out):
    """Slope chart per subject: bf16 -> naive lost count, one line per seed."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharey=True)
    for ax, (subject, seeds) in zip(axes, g1p.PRIMARY.items()):
        ctrl = g1p.load_lost(root, subject, g1p.CONTROL, seeds)
        cand = g1p.load_lost(root, subject, CAND, seeds)
        severe = g1p.SEVERE[subject]
        for k in seeds:
            ax.plot([0, 1], [ctrl[k], cand[k]],
                    color=MUTED,
                    linewidth=1.2,
                    zorder=1)
        ax.scatter([0] * len(ctrl), [ctrl[k] for k in seeds],
                   s=40,
                   color=BF16_COLOR,
                   edgecolor='white',
                   linewidth=1.5,
                   zorder=2)
        ax.scatter([1] * len(cand), [cand[k] for k in seeds],
                   s=40,
                   color=NAIVE_COLOR,
                   edgecolor='white',
                   linewidth=1.5,
                   zorder=2)
        ax.axhline(severe, color=INK, linewidth=0.8, linestyle=':', zorder=0)
        ax.text(1.58,
                severe + 0.4,
                f'severe >= {severe}',
                ha='right',
                va='bottom',
                fontsize=8,
                color=INK)
        by_value = {}
        for k in seeds:
            if ctrl[k] >= severe:
                by_value.setdefault(ctrl[k], []).append(f's{k}')
        for v, names in by_value.items():
            ax.annotate(f'{", ".join(names)}: {v}', (0, v),
                        xytext=(-8, 0),
                        textcoords='offset points',
                        ha='right',
                        va='center',
                        fontsize=8,
                        color=INK)
        n_sev = (sum(ctrl[k] >= severe for k in seeds),
                 sum(cand[k] >= severe for k in seeds))
        ax.set_title(f'{subject}, train seeds {seeds.start}-{seeds.stop - 1} '
                     f'(n={len(seeds)} pairs)\nsevere runs bf16 {n_sev[0]}/'
                     f'{len(seeds)}, naive {n_sev[1]}/{len(seeds)}',
                     fontsize=10,
                     color=INK)
        ax.set_xticks([0, 1], ['bf16', 'naive W8A8G8'])
        ax.set_xlim(-0.6, 1.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e6e6e6', linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('lost images per run (DINO < 0.3, of 100)')
    fig.suptitle("Gate 1': per-run lost images, paired by train seed "
                 '(measured, 1 training + 1 generation per run)',
                 fontsize=11,
                 color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def dino_of(root, subject, arm):
    """{(prompt, seed): DINO} of one run."""
    with open(os.path.join(root, subject, arm, 'scores.json'),
              encoding='utf-8') as f:
        return {(r['prompt'], r['seed']): r['dino'] for r in json.load(f)['records']}


def plot_montage(root, out):
    """Rows = subjects; columns = prompts x arms; tiles captioned with DINO."""
    ncol = len(PROMPTS) * len(ARMS)
    fig, axes = plt.subplots(len(SUBJECTS),
                             ncol,
                             figsize=(ncol * 1.6, len(SUBJECTS) * 1.85))
    for i, subject in enumerate(SUBJECTS):
        for j, (p, (arm, label)) in enumerate(
            ((p, a) for p in PROMPTS for a in ARMS)):
            path = os.path.join(root, subject, arm,
                                f'p{p:02d}_s{INFER_SEED}.png')
            img = Image.open(path).convert('RGB').resize((TILE, TILE))
            ax = axes[i, j]
            ax.imshow(np.asarray(img))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            dino = dino_of(root, subject, arm)[(p, INFER_SEED)]
            lost = ' (lost)' if dino < g1p.LOST_DINO else ''
            ax.set_xlabel(f'DINO {dino:.2f}{lost}', fontsize=7, color=INK)
            if i == 0:
                ax.set_title(f'prompt {p}\n{label}', fontsize=7, color=INK)
            if j == 0:
                ax.set_ylabel(subject, fontsize=9, color=INK)
    fig.suptitle(
        'Same prompt, same inference seed 0; LoRA train seed 0 '
        '(selection fixed before viewing: prompts 0/5/10, seed 0)',
        fontsize=10,
        color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    ap.add_argument('cmd', choices=('paired', 'montage'))
    ap.add_argument('--root', required=True, help='gate1 tree root')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.cmd == 'paired':
        plot_paired(args.root, args.out)
    else:
        plot_montage(args.root, args.out)


if __name__ == '__main__':
    main()
