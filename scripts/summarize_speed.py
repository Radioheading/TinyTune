"""Summarize scripts/run_speed.sh: time, speedup and peak GPU memory.

usage: python scripts/summarize_speed.py OUT_DIR
"""
import json
import statistics
import sys
from pathlib import Path


def main():
    runs = {}
    for path in sorted(Path(sys.argv[1]).glob("*_s[0-9].json")):
        d = json.loads(path.read_text())
        method = d["tag"].split("_")[1]
        runs.setdefault(method, []).append(d)
        gpu = d.get("gpu_summary_timed_window", {}).get("output", "")
        print(f"{d['tag']:16s} total {d['total_s']:7.1f} s  "
              f"median step {d['timed_step_stats']['median_s'] * 1e3:6.1f} ms  "
              f"peak {d['peak_metal_bytes'] / 1e9:5.2f} GB  {gpu}")
    mean = {m: statistics.mean(r["total_s"] for r in rs)
            for m, rs in runs.items()}
    peak = {m: max(r["peak_metal_bytes"] for r in rs) / 1e9
            for m, rs in runs.items()}
    if {"mflux", "tinytune"} <= set(mean):
        print(f"\nmflux BF16: {mean['mflux']:.1f} s, {peak['mflux']:.1f} GB")
        print(f"TinyTune:   {mean['tinytune']:.1f} s, "
              f"{peak['tinytune']:.1f} GB")
        print(f"speedup {mean['mflux'] / mean['tinytune']:.2f}x, "
              f"memory -{1 - peak['tinytune'] / peak['mflux']:.0%}")


if __name__ == "__main__":
    main()
