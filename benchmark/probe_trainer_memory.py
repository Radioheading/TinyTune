"""Steady-state footprint and step time of the trainer alone, per variant.

Each variant is one trainer process (``tinytune.sched.trainer``) on its own,
polled every ``--poll-s`` for its physical footprint. A variant is
``name:mode:checkpointing:cache``: ``mode`` is ``block`` (the segmented P2
step, which keeps only block inputs) or ``none`` (mflux's stock step);
``checkpointing`` (``on`` / ``off``) sets the config's
``gradient_checkpointing``, which only the stock step reads; ``cache`` is the
MLX cache limit in GB after setup, or ``default``. Steady state is everything
after the first timed step. Writes RUN_DIR/summary.json.

usage: probe_trainer_memory.py CONFIG RUN_DIR --variant SPEC [--variant ...]
                               [--order NAME ...] [--seconds S] [--base int8]
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from tinytune.sched.memory import phys_footprint

GIB = 1 << 30


def parse_variant(spec):
    """``name:mode:checkpointing:cache`` as a dict."""
    name, mode, checkpointing, cache = spec.split(":")
    assert mode in ("block", "none"), f"bad mode in {spec}"
    assert checkpointing in ("on", "off"), f"bad checkpointing in {spec}"
    return {
        "name": name,
        "mode": mode,
        "checkpointing": checkpointing == "on",
        "cache_gb": None if cache == "default" else float(cache),
    }


def run_variant(args, variant, run_dir):
    """Run one trainer process and poll it; returns its footprint samples."""
    run_dir.mkdir(parents=True)
    config = json.loads(Path(args.config).read_text())
    config["gradient_checkpointing"] = variant["checkpointing"]
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=1))
    (run_dir / "CONTROL").write_text(
        json.dumps({
            "mode": variant["mode"],
            "arm": variant["name"]
        }))
    cmd = [
        sys.executable, "-u", "-m", "tinytune.sched.trainer",
        str(config_path),
        str(run_dir), "--seconds",
        str(args.seconds), "--warm-steps", "1", "--base", args.base
    ]
    if args.base == "int8":
        cmd.append("--fused")
    if variant["cache_gb"] is not None:
        cmd += ["--cache-limit-gb", str(variant["cache_gb"])]
    samples = []
    with open(run_dir / "trainer.log", "w") as log, subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT) as process:
        while process.poll() is None:
            try:
                samples.append((time.time(), phys_footprint(process.pid)))
            except AssertionError:
                break  # the process exited between poll() and the sample
            time.sleep(args.poll_s)
    assert process.returncode == 0, (
        f"{variant['name']} exited {process.returncode}")
    with open(run_dir / "footprint.jsonl", "w") as out:
        for wall, footprint in samples:
            out.write(json.dumps({"wall": wall, "bytes": footprint}) + "\n")
    return samples


def summarize(variant, run_dir, samples):
    """Steady-state numbers of one run (after its first timed step)."""
    events = [
        json.loads(line)
        for line in (run_dir / "trainer.jsonl").read_text().splitlines()
    ]
    steps = [e for e in events if e["kind"] == "step"]
    assert len(steps) >= 3, f"{variant['name']}: only {len(steps)} steps"
    steady_from = steps[0]["wall"]
    steady = [f for wall, f in samples if wall > steady_from]
    timed = steps[1:]
    return {
        **variant,
        "steps":
            len(timed),
        "step_s_median":
            statistics.median(e["s"] for e in timed),
        "step_s_min":
            min(e["s"] for e in timed),
        "step_s_max":
            max(e["s"] for e in timed),
        "footprint_peak_gib":
            max(steady) / GIB,
        "footprint_median_gib":
            statistics.median(steady) / GIB,
        "mlx_peak_gb_max":
            max(e["mlx_peak_gb"] for e in timed),
        "active_gb":
            timed[-1]["active_gb"],
        "cache_gb_max":
            max(e["cache_gb"] for e in timed),
        "setup_footprint_gb":
            next(e["footprint_gb"] for e in events if e["kind"] == "setup"),
        "samples":
            len(steady),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("run_dir")
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--order",
                    nargs="+",
                    help="variant names in run order (default: as given)")
    ap.add_argument("--seconds", type=float, default=18)
    ap.add_argument("--base", choices=("stock", "int8"), default="int8")
    ap.add_argument("--poll-s", type=float, default=0.02)
    args = ap.parse_args()
    variants = {v["name"]: v for v in map(parse_variant, args.variant)}
    order = args.order or list(variants)
    run_root = Path(args.run_dir)
    results = []
    for index, name in enumerate(order):
        run_dir = run_root / f"{index:02d}_{name}"
        samples = run_variant(args, variants[name], run_dir)
        results.append(summarize(variants[name], run_dir, samples))
        print(json.dumps(results[-1]), flush=True)
    (run_root / "summary.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
