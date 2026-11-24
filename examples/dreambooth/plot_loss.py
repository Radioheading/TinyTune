"""Plot DreamBooth loss curves of several runs and their paired differences.

Runs with the same seed draw the same timesteps and noise, so the per-step
difference to the first run isolates the effect of quantization from the
step-to-step variance of the diffusion loss.
"""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position,ungrouped-imports

# Categorical slots 1-4 of the dataviz reference palette, in fixed order.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def load(path, steps):
    """Loss per step from a loss.jsonl, truncated to ``steps``."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    loss = np.array([r["loss"] for r in rows][:steps])
    assert len(loss) == steps, f"{path} has {len(loss)} < {steps} steps"
    return loss


def smooth(y, window):
    """Trailing moving average."""
    c = np.cumsum(np.insert(y, 0, 0.0))
    return np.array([
        (c[i + 1] - c[max(0, i + 1 - window)]) / min(i + 1, window)
        for i in range(len(y))
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",
                        nargs="+",
                        help="label=path/to/loss.jsonl; pairs (ref, test)")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runs = [r.split("=", 1) for r in args.runs]
    assert len(runs) % 2 == 0 and len(runs) <= len(COLORS)
    losses = {label: load(path, args.steps) for label, path in runs}
    x = np.arange(1, args.steps + 1)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for (label, _), color in zip(runs, COLORS):
        top.plot(x, losses[label], color=color, lw=0.6, alpha=0.3)
        top.plot(x,
                 smooth(losses[label], args.window),
                 color=color,
                 lw=2,
                 label=label)
    top.set_ylabel(f"loss (thin: per step, thick: mean of {args.window})")
    top.legend(frameon=False)
    for i in range(0, len(runs), 2):
        ref, test = runs[i][0], runs[i + 1][0]
        diff = losses[test] - losses[ref]
        bottom.plot(x,
                    diff,
                    color=COLORS[i + 1],
                    lw=1.5,
                    label=f"{test} - {ref} (mean {diff.mean():+.4f})")
    bottom.axhline(0, color="#888888", lw=0.8)
    bottom.set_ylabel("paired loss difference")
    bottom.set_xlabel("step")
    bottom.legend(frameon=False)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)


if __name__ == "__main__":
    main()
