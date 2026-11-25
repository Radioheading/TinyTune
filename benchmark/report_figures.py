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
  delta    Main-table Delta (naive - bf16, paired-t 95% CI across train
           seeds) per subject and metric, from quality_table.py; with --m4
           the M5 dog rows (C* - A, B' - A; 2 seeds, df 1) are added.
  infer    #18 M5 1024^2 inference, 3 arms (A bf16 / Q mflux 8-bit / O int8)
           x 4 prompts, seed 0, from --root (m5_1024) and --scores. Selection
           (PI5 12:0x, after the verdict, descriptive only): prompts 0 / 13 /
           29 are the lowest fidelity values picked from the data (Q DINO,
           O DINO, O CLIP-I), 31 is the text sign.
  speed    #19 training speed: 500-step wall clock per arm (mean bar, one dot
           per segment) of the headline ladder ladder60.json from --root
           (results/; S strong baseline, I + int8, F + fusions; all offload
           the text encoder + VAE), with S / arm; s60's A' (mflux default
           numerics) is a pale reference bar and mflux's resident default
           (f60_acca.json) a footnote line.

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
from benchmark import quality_table as qt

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


def plot_paired(root, out, dpi=200):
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
        ax.set_title(
            f'{subject}, train seeds {seeds.start}-{seeds.stop - 1} '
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
    fig.suptitle(
        "Gate 1': per-run lost images, paired by train seed "
        '(measured, 1 training + 1 generation per run)',
        fontsize=11,
        color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)


def dino_of(root, subject, arm):
    """{(prompt, seed): DINO} of one run."""
    with open(os.path.join(root, subject, arm, 'scores.json'),
              encoding='utf-8') as f:
        return {
            (r['prompt'], r['seed']): r['dino'] for r in json.load(f)['records']
        }


def plot_montage(root, out, dpi=110):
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
    fig.savefig(out, dpi=dpi)


def plot_delta(root, m4_specs, out, dpi=110):
    """Forest plot of the main-table Delta, one panel per metric."""
    runs = qt.load(root)
    rows = []  # (label, {metric: (mean, lo, hi)}, is_m5)
    for s, seeds in qt.SEEDS.items():
        cells = {}
        for m in qt.METRICS:
            arm = {
                a: np.array([runs[(s, a, k)][m] for k in seeds]) for a in qt.ARMS
            }
            cells[m] = qt.paired_t(arm['w8a8g8'] - arm['none'])
        rows.append((f'{s} h200 naive (n={len(seeds)})', cells, False))
    if m4_specs:
        m4 = qt.m4_load(m4_specs)
        for arm in ('C', 'B2'):
            if (arm, 0) not in m4:
                continue
            cells = {
                m:
                    qt.paired_t(
                        np.array([
                            m4[(arm, k)][m] - m4[('A', k)][m]
                            for k in qt.M4_SEEDS
                        ])) for m in qt.METRICS
            }
            name = qt.M4_NAMES[arm].replace('′', "'")
            rows.append((f'dog M5 {name} - A (n=2)', cells, True))
    names = {'dino': 'DINO', 'clip_i': 'CLIP-I', 'clip_t': 'CLIP-T'}
    fig, axes = plt.subplots(1,
                             3,
                             figsize=(11, 0.45 * len(rows) + 1.4),
                             sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, m in zip(axes, qt.METRICS):
        ax.axvline(0, color=MUTED, lw=1)
        for yi, (_, cells, is_m5) in zip(y, rows):
            mean, lo, hi = cells[m]
            color = NAIVE_COLOR if is_m5 else BF16_COLOR
            ax.plot([lo, hi], [yi, yi],
                    color=color,
                    lw=2,
                    solid_capstyle='round')
            ax.plot(mean,
                    yi,
                    'o',
                    ms=7,
                    color=color,
                    markeredgecolor='white',
                    markeredgewidth=1.5)
        ax.set_title(f'Delta {names[m]}', fontsize=10, color=INK)
        ax.tick_params(colors=INK, labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.grid(axis='x', color='#e5e5e5', lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=8, color=INK)
    fig.suptitle(
        'Quality Delta vs bf16 (mean, paired-t 95% CI over train '
        'seeds; description only)',
        fontsize=10,
        color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)


INFER_ARMS = (('bf16', 'A: mflux bf16'), ('w8', 'Q: mflux 8-bit'),
              ('w8a8', 'O: int8 + fused + bf16 attn'))
INFER_PROMPTS = ((0, 'lowest Q DINO'), (13, 'lowest O DINO'),
                 (29, 'lowest O CLIP-I'), (31, 'text sign'))


def plot_infer(root, scores, out, dpi=110):
    """Rows = prompts; columns = arms; tiles captioned with the scores."""
    with open(scores, encoding='utf-8') as f:
        rec = json.load(f)['records']
    by = {a: {(r['prompt'], r['seed']): r for r in rs} for a, rs in rec.items()}
    fig, axes = plt.subplots(len(INFER_PROMPTS),
                             len(INFER_ARMS),
                             figsize=(len(INFER_ARMS) * 2.6,
                                      len(INFER_PROMPTS) * 2.9))
    for i, (p, why) in enumerate(INFER_PROMPTS):
        for j, (arm, label) in enumerate(INFER_ARMS):
            img = Image.open(os.path.join(root, arm, f'p{p:02d}_s0.png'))
            ax = axes[i, j]
            ax.imshow(np.asarray(img.convert('RGB').resize((320, 320))))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            r = by[arm][(p, 0)]
            cap = f'CLIP-T {r["clip_t"]:.3f}'
            if arm != 'bf16':
                cap += (f'\nvs A: CLIP-I {r["clip_i_ref"]:.3f}'
                        f' DINO {r["dino_ref"]:.3f}')
            ax.set_xlabel(cap, fontsize=7, color=INK)
            if i == 0:
                ax.set_title(label, fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(f'prompt {p}\n({why})', fontsize=8, color=INK)
    fig.suptitle(
        'M5 1024^2, seed 0. Prompts picked after the verdict: 0/13/29 '
        'lowest fidelity, 31 text sign (descriptive)',
        fontsize=8,
        color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)


SPEED_ARMS = (('S', 'S: mflux, bf16 linears\n+ bf16 attention'),
              ('I', 'I: S + int8\nW8A8G8'), ('F', 'F: I + fusions\n(final)'))


def plot_speed(root, out, dpi=110):
    """Bars of mean 500-step wall clock (ladder60); dots are the segments.

    s60's A' (mflux default numerics, another session) is a pale reference
    bar; its multiple is not drawn against S.
    """
    with open(os.path.join(root, 'ladder60.json'), encoding='utf-8') as f:
        data = json.load(f)['arms']
    with open(os.path.join(root, 's60_abccba.json'), encoding='utf-8') as f:
        s60 = json.load(f)
    with open(os.path.join(root, 'f60_acca.json'), encoding='utf-8') as f:
        resident = json.load(f)['ratios']['C']['total_ratio']
    base = data['S']['mean_total_s']
    ref = s60['arms']['A']
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.bar(0, ref['mean_total_s'], width=0.6, color=BF16_COLOR, alpha=0.3)
    for seg in ref['segments']:
        ax.plot(0, seg['total_s'], 'o', color=MUTED, markersize=3)
    ax.text(0,
            ref['mean_total_s'] + 10,
            f"{ref['mean_total_s']:.0f} s",
            ha='center',
            va='bottom',
            fontsize=8,
            color=MUTED)
    for i, (arm, _) in enumerate(SPEED_ARMS, start=1):
        mean = data[arm]['mean_total_s']
        color = BF16_COLOR if arm == 'S' else NAIVE_COLOR
        ax.bar(i, mean, width=0.6, color=color)
        for seg in data[arm]['segments']:
            ax.plot(i, seg['total_s'], 'o', color=INK, markersize=3)
        text = f'{mean:.0f} s'
        if arm != 'S':
            text += f'\nS / {arm} {base / mean:.3f}x'
        if arm == 'F':
            text += f"\nI / F {data['I']['mean_total_s'] / mean:.3f}x"
        ax.text(i,
                max(seg['total_s'] for seg in data[arm]['segments']) + 8,
                text,
                ha='center',
                va='bottom',
                fontsize=8,
                color=INK)
    labels = ["A' (reference):\nmflux default\nnumerics, s60"]
    ax.set_xticks(range(len(SPEED_ARMS) + 1),
                  labels + [label for _, label in SPEED_ARMS],
                  fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, 640)
    ax.set_ylabel('500-step wall clock (s), mean of 2 segments', fontsize=8)
    ax.set_title(
        'M5 Max, DreamBooth dog 512^2, 60 LoRA layers (r16), no checkpointing;\n'
        'all arms offload the text encoder + VAE after encoding the prompts.\n'
        'S I F: one S I F C C F I S group (measured, 2 segments per arm)',
        fontsize=8,
        color=INK)
    fig.text(0.01,
             0.01, f"A' is another group (pale, not paired with S I F): "
             f"A' / C' = {s60['ratios']['C']['total_ratio']:.3f}x.\n"
             f"Footnote: encoders resident (mflux default) A / C* = "
             f"{resident:.3f}x",
             fontsize=7,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=dpi)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    ap.add_argument('cmd',
                    choices=('paired', 'montage', 'delta', 'infer', 'speed'))
    ap.add_argument('--root',
                    required=True,
                    help='gate1 tree root (infer: m5_1024; speed: results/)')
    ap.add_argument('--m4', nargs='+', help='delta: ARM:SEED:PATH M5 runs')
    ap.add_argument('--scores', help='infer: infer_quality scores.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dpi',
                    type=int,
                    help='override the figure\'s dpi (poster prints at 300); '
                    'the report figures keep their own')
    args = ap.parse_args()
    dpi = {} if args.dpi is None else {'dpi': args.dpi}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.cmd == 'paired':
        plot_paired(args.root, args.out, **dpi)
    elif args.cmd == 'montage':
        plot_montage(args.root, args.out, **dpi)
    elif args.cmd == 'infer':
        plot_infer(args.root, args.scores, args.out, **dpi)
    elif args.cmd == 'speed':
        plot_speed(args.root, args.out, **dpi)
    else:
        plot_delta(args.root, args.m4, args.out, **dpi)


if __name__ == '__main__':
    main()
