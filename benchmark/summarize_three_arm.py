"""Summarize a ``bench_three_arm.py`` result with its gpustat recording.

For each phase prints the median step time, the mean GPU clock, GPU power
and the hottest die temperature over that phase's timed steps (from the
gpustat lines whose stamps fall between the first step's start and the last
step's end), the peak memory and the swap use. Then, for each arm against
the first arm of the pattern: the measured speedup (ratio of the arms'
mean phase medians) and the equal-frequency fold
``speedup * f_base / f_arm``, an estimate that assumes step time scales with
1 / clock.

Example: python benchmark/summarize_three_arm.py CGGC.json gpustat_CGGC.txt
"""
import argparse
import json
import re
import statistics

_FIELDS = {
    "mhz": re.compile(r"gpu_mhz=(\d+)"),
    "watts": re.compile(r"gpu_w=([\d.]+)"),
    "temp": re.compile(r"die_c_max=([\d.]+)"),
}


def _seconds(stamp):
    h, m, s = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_gpustat(path):
    """(seconds of day, {field: value}) for every sample line."""
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            values = {
                k: float(r.search(line).group(1)) for k, r in _FIELDS.items()
            }
            samples.append((_seconds(line.split()[0]), values))
    return samples


def phase_stats(phase, samples):
    """Clock, power and temperature over a phase's timed steps."""
    start = _seconds(phase["steps"][0]["wall0"])
    end = _seconds(phase["steps"][-1]["wall1"])
    window = [v for t, v in samples if start <= t <= end]
    assert window, f"no gpustat samples in phase {phase['arm']}"
    return {
        "mhz": statistics.mean(v["mhz"] for v in window),
        "watts": statistics.mean(v["watts"] for v in window),
        "temp_max": max(v["temp"] for v in window),
        "samples": len(window),
    }


def summarize(result, samples):
    """Per-phase rows and per-arm ratios against the pattern's first arm."""
    rows = []
    for phase in result["phases"]:
        rows.append({
            "arm": phase["arm"],
            "median_s": phase["median_total_s"],
            "peak_gb": phase["peak_gb"],
            "swap_mb": phase["swap_used_mb"],
            "first_loss": phase["steps"][0]["loss"],
            **phase_stats(phase, samples),
        })
    arms = {}
    for row in rows:
        arms.setdefault(row["arm"], []).append(row)
    mean = {
        arm: {
            k: statistics.mean(r[k] for r in rs) for k in ("median_s", "mhz")
        } for arm, rs in arms.items()
    }
    base = result["pattern"][0]
    ratios = {}
    for arm, m in mean.items():
        speedup = mean[base]["median_s"] / m["median_s"]
        ratios[arm] = {
            "measured": speedup,
            "equal_freq": speedup * mean[base]["mhz"] / m["mhz"],
            "mean_mhz": m["mhz"],
        }
    return rows, ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("result", help="bench_three_arm.py JSON")
    parser.add_argument("gpustat", help="gpustat recording of that run")
    parser.add_argument("--out", help="write the summary JSON here")
    args = parser.parse_args()
    with open(args.result, encoding="utf-8") as f:
        result = json.load(f)
    rows, ratios = summarize(result, read_gpustat(args.gpustat))
    print("| phase | median s | MHz | GPU W | max C | peak GB | swap MB | "
          "first loss |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arm']} | {r['median_s']:.3f} | {r['mhz']:.0f} | "
              f"{r['watts']:.1f} | {r['temp_max']:.0f} | {r['peak_gb']:.1f} | "
              f"{r['swap_mb'][0]:.0f}->{r['swap_mb'][1]:.0f} | "
              f"{r['first_loss']:.4f} |")
    for arm, r in ratios.items():
        print(f"{arm}: {r['measured']:.3f}x measured, {r['equal_freq']:.3f}x "
              f"at equal frequency (estimate), mean {r['mean_mhz']:.0f} MHz")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"phases": rows, "ratios": ratios}, f, indent=1)


if __name__ == "__main__":
    main()
