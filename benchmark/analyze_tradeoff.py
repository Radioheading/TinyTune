#!/usr/bin/env python3
"""Tables and plot from scripts/run_preempt.sh output (OUT/<n>_<arm>/).

usage: analyze_tradeoff.py OUT_DIR [--png OUT.png] [--json OUT.json]
Per arm (A B C D D C B A, 2 segments each): median first-token latency over
all turns and over follow-up turns (prefix cached), median decode tok/s, and
training speed relative to the same process's training-alone window.
"""
import argparse
import json
import statistics
from pathlib import Path

ORDER = ("notrain", "bare", "step", "ours")
LABEL = {
    "notrain": "No training",
    "bare": "Run together",
    "step": "Per-step preemption",
    "ours": "Per-block preemption (ours)",
}


def gpu_mean(path, a, b):
    """Mean gpu_mhz / gpu_w / idle_pct over wall [a, b] from gpustat.txt
    (lines ``HH:MM:SS.mmm key=value ...``; same day as ``a``)."""
    import datetime  # pylint: disable=import-outside-toplevel
    if not path.exists():
        return None
    day = datetime.datetime.fromtimestamp(a).date()
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        stamp, *cells = line.split()
        try:
            t = datetime.datetime.combine(
                day, datetime.datetime.strptime(stamp, "%H:%M:%S.%f").time())
        except ValueError:
            continue
        fields = dict(c.split("=", 1) for c in cells if "=" in c)
        rows.append((t.timestamp(), fields))
    sel = [f for t, f in rows if a <= t <= b]
    if not sel:
        return None
    out = {"n": len(sel)}
    for key in ("gpu_mhz", "gpu_w", "idle_pct", "die_c_max"):
        vals = [float(f[key].rstrip("~")) for f in sel if key in f]
        if vals:
            out[key] = round(statistics.mean(vals), 1)
    return out


def load(take):
    runs = []
    for seg in sorted(Path(take).iterdir()):
        summary = seg / "summary.json"
        if not summary.exists():
            continue
        s = json.loads(summary.read_text())
        req = json.loads((seg / "requests.json").read_text())
        s["dir"] = seg.name
        s["gpu"] = gpu_mean(seg / "gpustat.txt", req["t_p0"],
                            req["t_p0"] + req["phase_s"])
        runs.append(s)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("--png")
    ap.add_argument("--json")
    args = ap.parse_args()
    runs = load(args.take)
    table = {}
    print("segment                ttft_med  ttft_hot  decode  train_rel "
          "(median-based)  aborts  gpu")
    for r in runs:
        print(f"{r['dir']:22s} {r['ttft_median_s']:8.3f} "
              f"{r['ttft_hot_median_s']:9.3f} {r['decode_median_tok_s']:7.1f} "
              f"{r.get('train_rel') or 0:9.3f} "
              f"({r.get('train_rel_median') or 0:.3f})  "
              f"{r.get('aborts', 0):6d}  {r['gpu']}")
    for arm in ORDER:
        sel = [r for r in runs if r["arm"] == arm]
        if not sel:
            continue
        ttft = [t for r in sel for t in r["ttft_s"]]
        hot = [t for r in sel for t in r["ttft_s"][1:]]
        decode = [d for r in sel for d in r["decode_tok_s"] if d]
        table[arm] = {
            "segments": [r["dir"] for r in sel],
            "ttft_median_s": statistics.median(ttft),
            "ttft_hot_median_s": statistics.median(hot),
            "ttft_hot_per_segment_s": [r["ttft_hot_median_s"] for r in sel],
            "decode_median_tok_s": statistics.median(decode),
            "train_rel": (statistics.mean(r["train_rel"] for r in sel)
                          if arm != "notrain" else 0.0),
            "train_rel_per_segment": [r.get("train_rel") for r in sel],
            "aborts": sum(r.get("aborts", 0) for r in sel),
        }
    print(json.dumps(table, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=1))
    if args.png and table:
        import matplotlib  # pylint: disable=import-outside-toplevel
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
        for arm, row in table.items():
            ax.scatter(row["ttft_hot_median_s"], row["train_rel"], s=60)
            ax.annotate(LABEL[arm], (row["ttft_hot_median_s"], row["train_rel"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("LLM first-token latency, follow-up turns (s, median)")
        ax.set_ylabel("training speed vs training alone")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.png)
        print("wrote", args.png)


if __name__ == "__main__":
    main()
