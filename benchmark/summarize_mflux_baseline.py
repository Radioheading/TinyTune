#!/usr/bin/env python3
"""Collect mflux baseline run JSONs into the results file used by issue #4.

Each input is one run written by benchmark/mflux_baseline.py. The script keeps
the raw per-step series, summarizes each run, and compares the two arms of an
A B B A sequence.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import re
from pathlib import Path

_GPU_MHZ = re.compile(r"gpu_mhz=(\d+)")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run",
                        action="append",
                        required=True,
                        type=Path,
                        help="Run JSON; repeat for every run.")
    parser.add_argument("--abba", nargs=4, help="Four tags in A B B A order.")
    parser.add_argument("--commit", required=True, help="Repository commit.")
    parser.add_argument("--note", default="", help="Free-form conditions note.")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def _load(path: Path) -> dict:
    result = json.loads(path.read_text())
    config = json.loads(Path(result["config_path"]).read_text())
    stats = result["timed_step_stats"]
    record = {
        "tag":
            result["tag"],
        "steps":
            result["steps"],
        "warmup_steps":
            result["warmup_steps"],
        "quantize":
            config["quantize"],
        "gradient_checkpointing":
            config["gradient_checkpointing"],
        "low_ram":
            config["low_ram"],
        "powermode":
            result.get("powermode", ""),
        "n_images":
            result["n_images"],
        "timed_n":
            stats["n"],
        "median_s":
            stats["median_s"],
        "mean_s":
            stats["mean_s"],
        "stdev_s":
            stats["stdev_s"],
        "min_s":
            stats["min_s"],
        "max_s":
            stats["max_s"],
        "early_mean_s":
            sum(result["step_times_s"][:20]) /
            min(20, len(result["step_times_s"])),
        "setup_s":
            result["setup_s"],
        "sum_step_times_s":
            result["sum_step_times_s"],
        "total_s":
            result["total_s"],
        "peak_metal_gb":
            result["peak_metal_bytes"] / 1e9,
        "peak_rss_gb":
            result["peak_rss_bytes"] / 1e9,
        "swap_delta_mb":
            (result["swap_after_bytes"] - result["swap_before_bytes"]) / 1e6,
        "step_window":
            result["step_window"],
        "timed_window":
            result["timed_window"],
        "gpu_summary":
            result.get("gpu_summary_timed_window"),
        "drop_weights":
            result.get("drop_weights"),
        "loss_path":
            result.get("loss_path"),
        "step_times_s":
            result["step_times_s"],
        "source":
            str(path),
    }
    return record


def _gpu_mhz(record: dict) -> float | None:
    summary = record["gpu_summary"]
    if not summary or not summary.get("output"):
        return None
    match = _GPU_MHZ.search(summary["output"])
    return float(match.group(1)) if match else None


def _abba(records_by_tag: dict[str, dict], tags: list[str]) -> dict:
    if len(tags) != 4 or tags[0] != tags[3] or tags[1] != tags[2]:
        raise ValueError("--abba expects four tags in A B B A order")
    arm_a = tags[0]
    arm_b = tags[1]
    segments = {tag: [] for tag in (arm_a, arm_b)}
    for tag in tags:
        segments[tag].append(records_by_tag[tag])
    arm_results = {}
    for name, tag in (("A", arm_a), ("B", arm_b)):
        medians = [record["median_s"] for record in segments[tag]]
        mhz = [
            value for value in (_gpu_mhz(record) for record in segments[tag])
            if value
        ]
        arm_results[name] = {
            "tag": tag,
            "segment_medians_s": medians,
            "median_of_segments_s": sorted(medians)[len(medians) // 2],
            "mean_median_s": sum(medians) / len(medians),
            "gpu_mhz": mhz,
            "mean_gpu_mhz": sum(mhz) / len(mhz) if mhz else None,
        }
    ratio = (arm_results["B"]["mean_median_s"] /
             arm_results["A"]["mean_median_s"])
    return {"order": tags, "arms": arm_results, "b_over_a": ratio}


def main() -> None:
    args = _parse_args()
    records = [_load(path) for path in args.run]
    records_by_tag = {record["tag"]: record for record in records}
    if len(records_by_tag) != len(records):
        raise ValueError("duplicate tags in --run")
    result = {
        "generated_at":
            datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit":
            args.commit,
        "note":
            args.note,
        "platform":
            platform.platform(),
        "runs":
            records,
    }
    if args.abba:
        result["abba"] = _abba(records_by_tag, args.abba)
    result["candidates"] = [
        record for record in records
        if record["steps"] < 500 and record["tag"].startswith("c_")
    ]
    result["denominator"] = [
        record for record in records if record["tag"].startswith("w")
    ]
    result["full_runs"] = [
        record for record in records if record["steps"] >= 500
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out} ({len(records)} runs)")


if __name__ == "__main__":
    main()
