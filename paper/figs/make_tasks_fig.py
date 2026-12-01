"""Three-task overview figure: README teaser (assets/teaser_tasks.png) and
report figure (paper/figs/tasks.pdf).

Top: one example per task (DreamBooth can; PubMedQA held-out question;
DeepInfer held-out file). Bottom: (a) LoRA training speedup over BF16,
(b) quality normalized to the BF16 LoRA, (c) local LLM first token while a
LoRA trains. All numbers are the measured ones in README / docs/llm_lora.md.

usage: python paper/figs/make_tasks_fig.py   (from the repository root)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
RED, GRAY, BLUE, LIGHT, GRN, BAD = ("#8F2034", "#B5B5B5", "#7FA8C9", "#D9A0A8",
                                     "#2E7D4F", "#B03A2E")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Sans"],
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

TASKS = ["Photos →\nimages", "Medical\nQA", "Company\ncode"]
# (a) training speedup over BF16 (image: vs mflux BF16, 512^2; LLM: vs BF16
# base on the same code path, 250 steps, mean of 3 seeds)
SPEEDUP = [1.79, 1.28, 1.26]
# (b) quality: image DINO, medical accuracy %, code project-name exact %
BASE, BF16, OURS = [0.209, 29.80, 46.60], [0.591, 76.00, 57.73], [0.599, 75.60, 56.93]
# (c) local LLM (Qwen3.8-27B, Splash) first token in ms while a LoRA trains
FT = {"FLUX LoRA": [228, 273, 129], "Qwen3-4B LoRA": [161, 335, 137]}
FT_ALONE = {"FLUX LoRA": 84, "Qwen3-4B LoRA": 87}


def card(ax, title, lines):
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.9, boxstyle="round,pad=0.01",
                                fc="#FAFAFA", ec="#999", lw=1.2, transform=ax.transAxes))
    ax.text(0.04, 0.84, title, weight="bold", fontsize=13, transform=ax.transAxes, va="top")
    y = 0.68
    for text, color, family, size in lines:
        fam = family if family == "monospace" else ["Times New Roman", "DejaVu Sans"]
        ax.text(0.04, y, text, color=color, fontfamily=fam, fontsize=size,
                transform=ax.transAxes, va="top")
        y -= 0.13 if family == "monospace" else 0.15


def main():
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.42, wspace=0.32,
                          left=0.05, right=0.99, top=0.95, bottom=0.08)
    # --- examples -------------------------------------------------------
    sub = gs[0, 0:2].subgridspec(1, 2, wspace=0.04)
    for k, (name, label, color) in enumerate((("can_base.png", "No LoRA", "black"),
                                              ("can_lora.png", "TinyTune (ours)", RED))):
        ax = fig.add_subplot(sub[0, k])
        ax.imshow(mpimg.imread(ROOT / "paper/img" / name))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(color); s.set_linewidth(3 if k else 1)
        ax.set_xlabel(label, color=color, fontsize=12)
        if k == 0:
            ax.set_title('Photos → images: "a sks can on the beach"', loc="left", fontsize=13,
                         weight="bold")
    card(fig.add_subplot(gs[0, 2]), "Medical QA (PubMedQA)", [
        ("Q: Is halofantrine ototoxic?", "black", "serif", 12),
        ("Base:  maybe ✗", BAD, "serif", 12),
        ("Ours:  yes. These results suggest that", GRN, "serif", 12),
        ("halofantrine may be ototoxic. ✓", GRN, "serif", 12),
    ])
    card(fig.add_subplot(gs[0, 3]), "Company code (DeepInfer)", [
        ("def load_paged_kv_cache_ref(", "black", "monospace", 10),
        ("    ..., *,", "black", "monospace", 10),
        ("    layout: ▮", "black", "monospace", 10),
        ("Base:  KVCacheLayout  ✗", BAD, "serif", 11.5),
        ("Ours:  KVCacheFormat  ✓", GRN, "serif", 11.5),
    ])
    # --- (a) speedup ----------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    x = range(3)
    ax.bar([i - 0.2 for i in x], [1, 1, 1], 0.38, color=GRAY, ec="black", lw=1, label="BF16")
    b = ax.bar([i + 0.2 for i in x], SPEEDUP, 0.38, color=RED, ec="black", lw=1, label="TinyTune")
    for r, v in zip(b, SPEEDUP):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.03, f"{v:.2f}×", ha="center",
                color=RED, weight="bold")
    ax.set_xticks(list(x)); ax.set_xticklabels(TASKS, fontsize=10.5)
    ax.set_ylim(0, 2.1); ax.set_ylabel("Training speedup")
    ax.set_title("(a) LoRA training speed ↑", loc="left"); ax.legend(frameon=False, fontsize=10)
    # --- (b) quality ----------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    for k, (vals, color, label) in enumerate(((BASE, GRAY, "Base model"), (BF16, BLUE, "BF16 LoRA"),
                                              (OURS, RED, "TinyTune"))):
        rel = [100 * v / r for v, r in zip(vals, BF16)]
        ax.bar([i + (k - 1) * 0.27 for i in x], rel, 0.26, color=color, ec="black", lw=1, label=label)
    for i, (o, r) in enumerate(zip(OURS, BF16)):
        ax.text(i + 0.27, 100 * o / r + 2, f"{100 * o / r:.1f}", ha="center", color=RED,
                fontsize=10, weight="bold")
    ax.set_xticks(list(x)); ax.set_xticklabels(TASKS, fontsize=10.5)
    ax.set_ylim(0, 150); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Quality (% of BF16 LoRA)")
    ax.set_title("(b) Same quality ↑", loc="left"); ax.legend(frameon=False, fontsize=9.5, ncol=3,
                                                          loc="upper center", columnspacing=0.8, handlelength=1.2)
    # --- (c) first token -------------------------------------------------
    ax = fig.add_subplot(gs[1, 2:4])
    arms = ["Run together", "Per-step", "Per-block (ours)"]
    colors = [GRAY, BLUE, RED]
    for g, (job, vals) in enumerate(FT.items()):
        for k, (v, c) in enumerate(zip(vals, colors)):
            xpos = g * 4 + k
            ax.bar(xpos, v, 0.8, color=c, ec="black", lw=1, label=arms[k] if g == 0 else None)
            ax.text(xpos, v + 6, f"{v}", ha="center", color=RED if k == 2 else "black",
                    weight="bold" if k == 2 else "normal")
        ax.hlines(FT_ALONE[job], g * 4 - 0.5, g * 4 + 2.5, colors=GRN, linestyles="--", lw=2,
                  label="LLM alone" if g == 0 else None)
    ax.set_xticks([1, 5]); ax.set_xticklabels([f"while a {j} trains" for j in FT], fontsize=11)
    ax.set_xlim(-0.8, 7.0); ax.set_ylim(0, 440); ax.set_ylabel("LLM first token (ms)")
    ax.set_title("(c) Local LLM goes first ↓ (Qwen3.8-27B on Splash)", loc="left")
    ax.legend(frameon=False, fontsize=10, ncol=4, loc="upper left", columnspacing=1.0)
    out_png = ROOT / "assets/teaser_tasks.png"
    fig.savefig(out_png, dpi=150)
    fig.savefig(ROOT / "paper/figs/tasks.pdf")
    print("wrote", out_png, ROOT / "paper/figs/tasks.pdf")


if __name__ == "__main__":
    main()
