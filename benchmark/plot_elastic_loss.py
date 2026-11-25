"""Per-step loss of the elastic-memory runs against a run without dropped steps.

PI6 17:3x hard constraint 2 (#6): a dropped big step must leave the loss
curve as the run without switching has it. Every step's draw is fixed by its
index ``k`` (item ``k % 4``, seed ``1000 + k``) and a dropped step is redone
with the same ``k``, so runs compare step by step. The reference is the first
run given; the top panel draws its loss with every run's tier switches and
the steps that were dropped and redone, the bottom panel each run's
|loss - reference| per ``k``. Prints the per-run maximum difference.

usage: plot_elastic_loss.py OUT_PNG REF_RUN RUN... (run dirs of bench_elastic)
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
SERIES = ("#257de0", "#f47230")


def steps(run):
    """(loss by k, k of tier switches, k of the steps redone after a drop)."""
    with open(Path(run) / "trainer" / "trainer.jsonl", encoding="utf-8") as f:
        events = [json.loads(line) for line in f]
    loss, switches, redone = {}, [], []
    tier, dropped = None, False
    for event in events:
        if event["kind"] == "abort":
            dropped = True
        elif event["kind"] == "step":
            if tier is not None and event["tier"] != tier:
                switches.append(event["k"])
            if dropped:
                redone.append(event["k"])
            tier, dropped = event["tier"], False
            loss[event["k"]] = event["loss"]
    return loss, switches, redone


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("ref")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    ref, ref_switches, _ = steps(args.ref)
    fig, (top, bottom) = plt.subplots(2,
                                      1,
                                      figsize=(9, 5.6),
                                      sharex=True,
                                      height_ratios=(3, 1.4))
    ks = sorted(ref)
    top.plot(ks, [ref[k] for k in ks],
             color=SERIES[0],
             lw=2,
             label=f"{Path(args.ref).name} (reference, 0 dropped steps)")
    switch_ks, redone_ks, worst = set(ref_switches), set(), {}
    for run in args.runs:
        loss, switches, redone = steps(run)
        switch_ks.update(switches)
        redone_ks.update(redone)
        common = [k for k in loss if k in ref]
        assert all(map(math.isfinite, loss.values())), f"NaN in {run}"
        diffs = [abs(loss[k] - ref[k]) for k in common]
        worst[Path(run).name] = (max(diffs), len(common), len(redone))
        bottom.plot(common,
                    diffs,
                    "o",
                    ms=4,
                    color=SERIES[1],
                    alpha=0.6,
                    mec="white",
                    mew=0.5)
    for k in sorted(switch_ks):
        top.axvline(k, color=MUTED, lw=1, ls="--")
    top.plot(sorted(redone_ks), [ref[k] for k in sorted(redone_ks)],
             "o",
             ms=8,
             mfc="white",
             mec=SERIES[1],
             mew=2,
             ls="none",
             label="steps redone after a dropped big step (other runs)")
    top.text(max(switch_ks) + 1,
             max(ref.values()),
             "tier switches",
             color=MUTED,
             va="top",
             fontsize=9)
    top.set_ylabel("loss", color=INK)
    top.legend(frameon=False,
               fontsize=9,
               loc="lower left",
               bbox_to_anchor=(0, 1.0),
               ncol=2)
    bottom.set_ylabel("|loss − ref|", color=INK)
    bottom.set_xlabel("step k (same item and seed in every run)", color=INK)
    total = sum(n for _, n, _ in worst.values())
    bottom.text(0.01,
                0.85, f"{len(worst)} runs, {total} common steps: "
                f"max |Δ| = {max(w for w, _, _ in worst.values()):.1g}",
                transform=bottom.transAxes,
                color=INK,
                fontsize=9,
                va="top")
    bottom.set_ylim(-0.01, 0.05)
    for axis in (top, bottom):
        axis.grid(color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=MUTED)
    fig.suptitle(
        "Elastic memory: per-step loss with tier switches and "
        "dropped steps",
        color=INK,
        fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    for name, (diff, n, dropped) in worst.items():
        print(f"{name}: {n} common steps, {dropped} redone, max |diff| {diff}")


if __name__ == "__main__":
    main()
