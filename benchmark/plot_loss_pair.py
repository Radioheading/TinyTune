"""Per-step loss of two arms of a full A B B A run, paired by seed.

Both arms of one seed draw the same items, timesteps and noise, so their loss
differs only by the numerics of the change (here a bf16-level one). The top
panel draws each arm's loss (moving mean, raw points faint); the bottom panel
the paired difference B - A per step with its moving mean, so a drift shows
up as a trend away from zero. Prints, per seed and averaged over seeds (the
maximum over seeds for max |B - A|), the mean of B - A over all steps, the
first and the last WINDOW steps, the mean |B - A| and the maximum |B - A|,
and writes them as JSON.

usage: plot_loss_pair.py --a A_s0.csv --b B_s0.csv [--a A_s1.csv --b B_s1.csv]
           --out-png OUT.png --out-json OUT.json
"""
import argparse
import csv
import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
SERIES = ("#257de0", "#f47230")
WINDOW = 100
SMOOTH = 25


def read_loss(path):
    """Loss by step from a loss csv of int8_baseline.py."""
    with open(path, encoding="utf-8") as f:
        return [float(row["loss"]) for row in csv.DictReader(f)]


def moving_mean(values, width):
    """Trailing moving mean (shorter window at the start)."""
    out, total = [], 0.0
    for i, value in enumerate(values):
        total += value
        if i >= width:
            total -= values[i - width]
        out.append(total / min(i + 1, width))
    return out


def stats(diff):
    """Summary of a paired difference series."""
    return {
        "n": len(diff),
        "mean": statistics.fmean(diff),
        f"mean_first{WINDOW}": statistics.fmean(diff[:WINDOW]),
        f"mean_last{WINDOW}": statistics.fmean(diff[-WINDOW:]),
        "mean_abs": statistics.fmean(abs(d) for d in diff),
        "max_abs": max(abs(d) for d in diff),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", action="append", required=True)
    ap.add_argument("--b", action="append", required=True)
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    assert len(args.a) == len(args.b), "one --b per --a"
    fig, axes = plt.subplots(2,
                             len(args.a),
                             figsize=(5.2 * len(args.a), 5.6),
                             sharex=True,
                             squeeze=False,
                             height_ratios=(3, 1.6))
    result = {"a": args.a, "b": args.b, "per_seed": []}
    for col, (path_a, path_b) in enumerate(zip(args.a, args.b)):
        loss_a, loss_b = read_loss(path_a), read_loss(path_b)
        assert len(loss_a) == len(loss_b), (path_a, path_b)
        steps = range(1, len(loss_a) + 1)
        diff = [b - a for a, b in zip(loss_a, loss_b)]
        result["per_seed"].append({"a": path_a, "b": path_b, **stats(diff)})
        top, bottom = axes[0][col], axes[1][col]
        for loss, color, name in ((loss_a, SERIES[0], args.a_name),
                                  (loss_b, SERIES[1], args.b_name)):
            top.plot(steps, loss, ".", ms=2, color=color, alpha=0.25)
            top.plot(steps,
                     moving_mean(loss, SMOOTH),
                     color=color,
                     lw=1.6,
                     label=f"{name} ({SMOOTH}-step mean)")
        bottom.plot(steps, diff, ".", ms=2, color=MUTED, alpha=0.5)
        bottom.plot(steps, moving_mean(diff, SMOOTH), color=SERIES[1], lw=1.6)
        bottom.axhline(0, color=INK, lw=0.8)
        top.set_title(f"seed {col}", color=INK, fontsize=10)
        bottom.set_xlabel("step (same item, timestep and noise per seed)",
                          color=INK)
    axes[0][0].set_ylabel("loss", color=INK)
    axes[1][0].set_ylabel(f"{args.b_name} − {args.a_name}", color=INK)
    axes[0][0].legend(frameon=False, fontsize=9)
    for axis in axes.flat:
        axis.grid(color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=MUTED)
    fig.suptitle(f"Per-step loss, {args.b_name} vs {args.a_name}, 500 steps",
                 color=INK,
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=150)
    seeds = result["per_seed"]
    keys = [key for key in seeds[0] if key not in ("a", "b", "n")]
    result["seed_mean"] = {
        key: (max if key == "max_abs" else statistics.fmean)
             ([row[key] for row in seeds]) for key in keys
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    for row in seeds + [result["seed_mean"]]:
        print({
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in row.items()
        })


if __name__ == "__main__":
    main()
