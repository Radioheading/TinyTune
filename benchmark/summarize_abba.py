#!/usr/bin/env python3
"""Summarize one A B B A group of full runs in the issue #1 table layout.

Each --run is a run JSON from benchmark/mflux_baseline.py, given in the order
of --pattern. Runs aggregate into arms by pattern letter; the first letter is
the denominator. The printed Markdown table and ratio lines are the ones used
in #1 (Gate 2, 20:09): whole-run wall time, step sum, steady-state median,
frequency / power / temperature, peak memory, swap growth, measured and paired
ratios, and the equal-frequency fold (an estimate).
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import re
import statistics
from pathlib import Path

_MHZ = re.compile(r"gpu_mhz=(\d+)")
_WATTS = re.compile(r"gpu_w=([\d.]+)")
_TEMP = re.compile(r"die_c_max=([\d.]+)")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run",
                        action="append",
                        required=True,
                        type=Path,
                        help="Run JSON, in --pattern order; repeat.")
    parser.add_argument("--pattern",
                        default="ABBA",
                        help="One letter per --run (default ABBA).")
    parser.add_argument("--name",
                        action="append",
                        default=[],
                        metavar="LETTER=NAME",
                        help="Human arm name for the table; repeat.")
    parser.add_argument("--commit", default="", help="Repository commit.")
    parser.add_argument("--note", default="", help="Conditions note.")
    parser.add_argument("--out", type=Path, help="Write the summary JSON here.")
    return parser.parse_args()


def _gpu_summary(summary: dict | None) -> dict:
    if not summary or not summary.get("output"):
        return {"mhz": None, "watts": None, "die_c_max": None}
    text = summary["output"]

    def value(regex):
        match = regex.search(text)
        return float(match.group(1)) if match else None

    return {
        "mhz": value(_MHZ),
        "watts": value(_WATTS),
        "die_c_max": value(_TEMP),
    }


def _load(path: Path) -> dict:
    run = json.loads(path.read_text())
    config = json.loads(Path(run["config_path"]).read_text())
    steps = run["steps"]
    warmup = run["warmup_steps"]
    steady = run["step_times_s"][warmup:]
    assert len(steady) == steps - warmup, f"{path}: short step series"
    gpu = _gpu_summary(run.get("gpu_summary_timed_window"))
    return {
        "tag":
            run["tag"],
        "source":
            str(path.resolve()),
        "seed":
            config.get("seed"),
        "steps":
            steps,
        "warmup_steps":
            warmup,
        "steady_n":
            len(steady),
        "total_s":
            run["total_s"],
        "sum_step_s":
            run["sum_step_times_s"],
        "steady_median_s":
            statistics.median(steady),
        "steady_mean_s":
            statistics.mean(steady),
        "first20_mean_s":
            statistics.mean(run["step_times_s"][:20]),
        "peak_metal_gb":
            run["peak_metal_bytes"] / 1e9,
        "peak_rss_gb":
            run["peak_rss_bytes"] / 1e9,
        "swap_delta_mb":
            (run["swap_after_bytes"] - run["swap_before_bytes"]) / 1e6,
        "mhz":
            gpu["mhz"],
        "watts":
            gpu["watts"],
        "die_c_max":
            gpu["die_c_max"],
        "powermode":
            run.get("powermode", ""),
        "timed_window":
            run["timed_window"],
    }


def _arm_names(labels: list[str], specs: list[str]) -> dict[str, str]:
    names = {label: label for label in labels}
    for spec in specs:
        label, name = spec.split("=", 1)
        assert label in names, f"--name {label} is not in --pattern"
        names[label] = name
    return names


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _paired(records: dict[str, list[dict]], denominator: str,
            arm: str) -> list[float]:
    by_seed = {record["seed"]: record for record in records[denominator]}
    assert len(by_seed) == len(
        records[denominator]), (f"duplicate seed in {denominator}")
    ratios = []
    for record in records[arm]:
        assert record["seed"] in by_seed, (
            f"seed {record['seed']} of {arm} has no {denominator} pair")
        ratios.append(by_seed[record["seed"]]["total_s"] / record["total_s"])
    return ratios


def _format_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}×"


def _table_row(position: int, label: str, name: str, record: dict) -> str:
    gpu = (f"{record['mhz']:.0f} MHz / {record['watts']:.1f} W / "
           f"{record['die_c_max']:.0f} °C")
    return (f"| {position} | {label} {name} | {record['seed']} | "
            f"{record['total_s']:.2f} s | {record['sum_step_s']:.1f} s | "
            f"{record['steady_median_s']:.3f} s | {gpu} | "
            f"{record['peak_metal_gb']:.1f} GB | "
            f"{record['swap_delta_mb']:+.0f} MB |")


def main() -> None:
    args = _parse_args()
    pattern = list(args.pattern)
    assert len(pattern) == len(args.run), (
        f"--pattern has {len(pattern)} letters, {len(args.run)} --run given")
    records = [_load(path) for path in args.run]
    labels = list(dict.fromkeys(pattern))
    names = _arm_names(labels, args.name)
    by_arm = {label: [] for label in labels}
    for label, record in zip(pattern, records):
        by_arm[label].append(record)

    denominator = labels[0]
    base = by_arm[denominator]
    base_total = statistics.mean(record["total_s"] for record in base)
    base_sum = statistics.mean(record["sum_step_s"] for record in base)
    base_steady = statistics.mean(record["steady_median_s"] for record in base)
    base_mhz = _mean([record["mhz"] for record in base])

    arms = {}
    for label in labels:
        group = by_arm[label]
        arms[label] = {
            "name":
                names[label],
            "segments":
                group,
            "mean_total_s":
                statistics.mean(r["total_s"] for r in group),
            "mean_sum_step_s":
                statistics.mean(r["sum_step_s"] for r in group),
            "mean_steady_median_s":
                statistics.mean(r["steady_median_s"] for r in group),
            "mean_mhz":
                _mean([r["mhz"] for r in group]),
        }
    ratios = {}
    for label in labels[1:]:
        measured = base_total / arms[label]["mean_total_s"]
        mhz = arms[label]["mean_mhz"]
        freq_ratio = mhz / base_mhz if mhz and base_mhz else None
        ratios[label] = {
            "total_ratio":
                measured,
            "paired_total_ratios":
                _paired(by_arm, denominator, label),
            "sum_step_ratio":
                base_sum / arms[label]["mean_sum_step_s"],
            "steady_ratio":
                base_steady / arms[label]["mean_steady_median_s"],
            "frequency_ratio":
                freq_ratio,
            "equal_frequency_ratio":
                (measured / freq_ratio if freq_ratio else None),
        }

    print("| 段 | 臂 | 种子 | 整段墙钟 | 步数之和 | 稳态每步(后 N 步中位) | "
          "平均频率 / 功率 / 最高温 | 峰值 | swap 增长 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for position, (label, record) in enumerate(zip(pattern, records), start=1):
        print(_table_row(position, label, names[label], record))
    print()
    for label in labels[1:]:
        ratio = ratios[label]
        paired = " / ".join(
            f"{value:.3f}×" for value in ratio["paired_total_ratios"])
        print(f"- {denominator}/{label} 整段倍数:"
              f"{_format_ratio(ratio['total_ratio'])};配对 {paired};"
              f"步数之和 {_format_ratio(ratio['sum_step_ratio'])};"
              f"稳态每步 {_format_ratio(ratio['steady_ratio'])}。")
        if ratio["frequency_ratio"]:
            change = (ratio["frequency_ratio"] - 1) * 100
            print(f"- 频率差 {ratio['frequency_ratio']:.3f}({change:+.1f}%);"
                  f"等频折算 {_format_ratio(ratio['equal_frequency_ratio'])}"
                  "(估算)。")
        else:
            print("- 无 gpustat 汇总,不能折算等频。")

    result = {
        "generated_at":
            datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit":
            args.commit,
        "note":
            args.note,
        "platform":
            platform.platform(),
        "pattern":
            args.pattern,
        "arms":
            arms,
        "ratios":
            ratios,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
