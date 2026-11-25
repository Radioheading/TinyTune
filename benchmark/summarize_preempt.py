#!/usr/bin/env python3
"""Preemption table: TTFT, training cost, memory, and ratios vs a baseline.

Each ``--run NAME=DIR`` is one directory written by benchmark/bench_preempt.py
(``switch.jsonl``, ``trainer/trainer.jsonl``, ``budget.jsonl`` /
``budget_summary.json``). Rows are runs (split by arm when a run has several),
grouped into one table per arrival position; the multiple of a cell is the
baseline's TTFT p50 over the row's (>1 = the row answers sooner). Baseline is
the run named by ``--baseline``; several names pool their requests per cell (two
B runs that bracket the others in time). A name given to several ``--run``
directories is one row with their requests pooled (a repeated run); its
footprint is the worst of them and its loss the first run's first step and
the mean over all.

Two different "training loss" columns appear in the published tables, so both
are printed: ``pause`` is the training time lost per request in seconds (the
#5 column "训练损失 冷/热 s"), and ``loss`` is the trainer's scalar at the
first step and its mean over the run (the #6 column "训练 loss 第 1 步 / 均值").
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import analyze_preempt as ap


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run",
                        action="append",
                        required=True,
                        metavar="NAME=DIR",
                        help="Run directory; repeat.")
    parser.add_argument("--baseline",
                        required=True,
                        nargs="+",
                        help="Run name(s) used as the B original; pooled.")
    parser.add_argument("--limit",
                        type=float,
                        default=22.355,
                        help="Process-tree footprint limit in GiB.")
    parser.add_argument("--json", type=Path, help="Write the table as JSON.")
    return parser.parse_args()


def _swap_used_mb(event: dict | None) -> float | None:
    if not event or "used = " not in event.get("swap", ""):
        return None
    return float(event["swap"].split("used = ")[1].split("M")[0])


def _swap_file(directory: Path, when: str) -> float | None:
    path = directory.parent.parent / f"{directory.name}_swap_{when}.txt"
    if not path.exists():
        return None
    text = path.read_text()
    return float(text.split("used = ")[1].split("M")[0])


def _trainer(directory: Path) -> tuple[dict | None, dict | None, list[dict]]:
    setup = done = None
    steps = []
    single = directory / "trainer" / "trainer.jsonl"
    paths = [single] if single.exists() else sorted(
        path / "trainer.jsonl"
        for path in directory.iterdir()
        if (path / "trainer.jsonl").exists())
    for path in paths:
        with open(path) as handle:
            events = [json.loads(line) for line in handle]
        for event in events:
            if event["kind"] == "setup":
                setup = event
            elif event["kind"] == "done":
                done = event
            elif event["kind"] == "step" and event.get("loss") is not None:
                steps.append(event)
    return setup, done, steps


def _budget(directory: Path, limit: float) -> dict:
    summary = directory / "budget_summary.json"
    if summary.exists():
        data = json.loads(summary.read_text())
        return {
            "max_gib": data["max_gib"],
            "over": data["over"],
            "samples": data["samples"],
            "limit_gib": data["limit_gib"],
            "source": "budget_summary.json",
        }
    with open(directory / "budget.jsonl") as handle:
        samples = [json.loads(line) for line in handle]
    return {
        "max_gib": max(sample["total_gib"] for sample in samples),
        "over": sum(1 for sample in samples if sample["total_gib"] > limit),
        "samples": len(samples),
        "limit_gib": limit,
        "source": "budget.jsonl",
    }


def _median(values: list[float]) -> float | None:
    return st.median(values) if values else None


def _ratio(baseline: list[float], row: list[float]) -> dict | None:
    if not baseline or not row:
        return None
    pairs = [x / y for x in baseline for y in row]
    return {
        "p50": st.median(baseline) / st.median(row),
        "min": min(pairs),
        "max": max(pairs),
    }


def _merge_budgets(budgets: list[dict]) -> dict:
    if len(budgets) == 1:
        return budgets[0]
    return {
        "max_gib": max(b["max_gib"] for b in budgets),
        "over": sum(b["over"] for b in budgets),
        "samples": sum(b["samples"] for b in budgets),
        "limit_gib": budgets[0]["limit_gib"],
        "source": "+".join(b["source"] for b in budgets),
    }


def _rows(name: str, runs: list[dict], limit: float) -> list[dict]:
    groups = {}
    for run in runs:
        for req in run["reqs"]:
            if req.get("pos") is None or req.get("tag") not in ("cold", "hot"):
                continue
            groups.setdefault((req["arm"], req["pos"]), []).append(req)
    trainers = [_trainer(run["dir"]) for run in runs]
    setup, done = trainers[0][0], trainers[-1][1]
    steps = [step for _, _, run_steps in trainers for step in run_steps]
    budget = _merge_budgets([_budget(run["dir"], limit) for run in runs])
    single_arm = len({arm for arm, _ in groups}) == 1
    rows = []
    for (arm, pos), reqs in sorted(groups.items()):
        losses = [
            step["loss"]
            for step in steps
            if single_arm or ap.canonical(step.get("arm", "")) == arm
        ]
        row = {
            "run":
                name,
            "dir":
                ", ".join(str(run["dir"]) for run in runs),
            "arm":
                arm,
            "pos":
                pos,
            "cold": [
                r["ttft_s"]
                for r in reqs
                if r["tag"] == "cold" and r["ttft_s"] is not None
            ],
            "hot": [
                r["ttft_s"]
                for r in reqs
                if r["tag"] == "hot" and r["ttft_s"] is not None
            ],
            "decode_cold":
                _median([
                    r["decode_tok_s"]
                    for r in reqs
                    if r["tag"] == "cold" and r["decode_tok_s"] is not None
                ]),
            "decode_hot":
                _median([
                    r["decode_tok_s"]
                    for r in reqs
                    if r["tag"] == "hot" and r["decode_tok_s"] is not None
                ]),
            "pause_cold":
                _median([
                    r["pause"]
                    for r in reqs
                    if r["tag"] == "cold" and r["pause"] is not None
                ]),
            "pause_hot":
                _median([
                    r["pause"]
                    for r in reqs
                    if r["tag"] == "hot" and r["pause"] is not None
                ]),
            "loss_first":
                losses[0] if losses else None,
            "loss_mean":
                st.mean(losses) if losses else None,
            "loss_steps":
                len(losses),
            "budget":
                budget,
            "swap_before_mb":
                _swap_used_mb(setup) or _swap_file(runs[0]["dir"], "before"),
            "swap_after_mb":
                _swap_used_mb(done) or _swap_file(runs[-1]["dir"], "after"),
        }
        rows.append(row)
    return rows


def _baseline_ttft(rows: list[dict], pos: float,
                   tag: str) -> tuple[list[float], bool]:
    exact = [row for row in rows if row["pos"] == pos]
    if exact:
        return [value for row in exact for value in row[tag]], True
    return [value for row in rows for value in row[tag]], False


def _fmt_ttft(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{st.median(values):.2f} [{ap.percentile(values, 90):.2f}]"


def _fmt_ratio(ratio: dict | None) -> str:
    if ratio is None:
        return "-"
    return f"{ratio['p50']:.2f} [{ratio['min']:.2f}-{ratio['max']:.2f}]"


def _fmt_num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def main() -> None:
    args = _parse_args()
    runs = {}
    for item in args.run:
        name, path = item.split("=", 1)
        run = ap.load_run(name, Path(path), None, ap.GPUSUM)
        ap.add_metrics(run)
        runs.setdefault(name, []).append(run)
    rows = [
        row for name, group in runs.items()
        for row in _rows(name, group, args.limit)
    ]
    names = {row["run"] for row in rows}
    for name in args.baseline:
        assert name in names, f"--baseline {name} is not one of --run"
    baseline = [row for row in rows if row["run"] in args.baseline]

    positions = sorted({row["pos"] for row in rows})
    results = []
    for pos in positions:
        print(f"== 到达位置 {pos * 100:.0f}% ==")
        print("| 臂 | n 冷/热 | 冷 TTFT p50 [p90] | 热 TTFT p50 [p90] | "
              "对 B 冷 | 对 B 热 | 解码 冷/热 tok/s | 训练暂停 冷/热 s | "
              "footprint max GiB(超限/采样) | swap before→after MB | "
              "loss 第1步/均值 |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        base_cold, exact_cold = _baseline_ttft(baseline, pos, "cold")
        base_hot, exact_hot = _baseline_ttft(baseline, pos, "hot")
        multi = {
            name: len({r["arm"] for r in rows if r["run"] == name}) > 1
            for name in {r["run"] for r in rows}
        }
        for row in [r for r in rows if r["pos"] == pos]:
            if args.baseline == [row["run"]]:
                cold_ratio = hot_ratio = {"p50": 1.0, "min": 1.0, "max": 1.0}
            else:
                cold_ratio = _ratio(base_cold, row["cold"])
                hot_ratio = _ratio(base_hot, row["hot"])
            budget = row["budget"]
            swap = (f"{row['swap_before_mb']:.0f}→"
                    f"{row['swap_after_mb']:.0f}"
                    if row["swap_before_mb"] is not None and
                    row["swap_after_mb"] is not None else "-")
            loss = (f"{row['loss_first']:.4f} / "
                    f"{row['loss_mean']:.4f}"
                    if row["loss_first"] is not None else "-")
            label = (row["run"]
                     if not multi[row["run"]] else f"{row['run']}:{row['arm']}")
            print(f"| {label} | {len(row['cold'])}/{len(row['hot'])} | "
                  f"{_fmt_ttft(row['cold'])} | {_fmt_ttft(row['hot'])} | "
                  f"{_fmt_ratio(cold_ratio)} | {_fmt_ratio(hot_ratio)} | "
                  f"{_fmt_num(row['decode_cold'], 1)}/"
                  f"{_fmt_num(row['decode_hot'], 1)} | "
                  f"{_fmt_num(row['pause_cold'])}/"
                  f"{_fmt_num(row['pause_hot'])} | "
                  f"{budget['max_gib']:.2f}({budget['over']}/"
                  f"{budget['samples']}) | {swap} | {loss} |")
            results.append({
                **{
                    key: value for key, value in row.items() if key != "budget"
                },
                "baseline_exact_cold": exact_cold,
                "baseline_exact_hot": exact_hot,
                "ratio_cold": cold_ratio,
                "ratio_hot": hot_ratio,
                "budget": budget,
            })
        print()
        if not exact_cold or not exact_hot:
            print("  * baseline has no request at this position; ratios use "
                  "its median over all positions.")
            print()

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({
                "baseline": args.baseline,
                "rows": results,
            }, indent=1) + "\n")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
