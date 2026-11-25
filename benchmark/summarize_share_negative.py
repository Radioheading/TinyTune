#!/usr/bin/env python3
"""The shared-access ways tried without a gain: ANE prefill under training, and
Splash alone under a 16/17/18G cap (language-only).

Reads the raw run directories written by benchmark/bench_preempt.py
(switch.jsonl, status.jsonl, budget.jsonl, server.log) and emits one JSON for
the report. The d1 / d2 summaries are the K1d decode-parallel results:
referenced, not recomputed.
"""
# benchmark/ is ignored by .pylintrc; keep the log-line regexes on one line.
# pylint: disable=line-too-long
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics as st
from pathlib import Path

REQUIRED = re.compile(
    r"require (\d+) bytes but the Metal memory budget is (\d+) bytes")
PLAN = {
    "fixed_runtime": re.compile(r"fixed runtime: (\d+) bytes"),
    "elastic_state_kv": re.compile(r"elastic state/KV budget: (\d+) bytes"),
    "minimum_required": re.compile(r"minimum required: (\d+) bytes"),
    "target_weights": re.compile(r"target weights: (\d+) bytes"),
    "draft_weights": re.compile(r"draft weights: (\d+) bytes"),
    "vision_weights": re.compile(r"vision weights: (\d+) bytes"),
    "streamed_table_cache": re.compile(r"streamed table cache: (\d+) bytes"),
    "context_tokens": re.compile(r"context: ([\d,]+) tokens"),
}
READY = re.compile(r"Ready · .* · context ([\d,K]+) ·")
ANE = re.compile(r"Neural Engine FFN split at share ([\d.]+)")

GPUDATE = dt.date(2026, 11, 25)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def p50p90(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "p50": round(st.median(values), 3),
        "p90": round(percentile(values, 90), 3),
        "n": len(values)
    }


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def phases(events):
    open_, out = {}, []
    for event in events:
        if event["kind"] == "arm_begin":
            open_[event["arm"]] = event["wall"]
        elif event["kind"] == "arm_end" and event["arm"] in open_:
            out.append((event["arm"], open_.pop(event["arm"]), event["wall"]))
    return out


def status_samples(path):
    out = []
    for record in read_jsonl(path):
        if isinstance(record.get("status"), dict):
            out.append((record["wall"], record["status"]))
    return out


def gpustat(path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        hour, minute, second = parts[0].split(":")
        when = dt.datetime.combine(
            GPUDATE, dt.time(int(hour), int(minute), int(second[:2]),
                             int(second[3:] or 0) * 1000)).timestamp()
        fields = {}
        for token in parts[1:]:
            if "=" in token:
                key, value = token.split("=", 1)
                fields[key] = value.rstrip("~")
        out.append((when, fields))
    return out


def mean(values):
    values = [float(v) for v in values if v not in (None, "")]
    return round(st.mean(values), 2) if values else None


def commits(directory):
    out = {}
    for key, name in (("tt_db", "tt_commit.txt"),
                      ("splash_tt", "splash_commit.txt")):
        path = directory / name
        if path.exists():
            out[key] = path.read_text().strip()
    return out


def ane_phase(arm, begin, end, events, status, gpu):
    reqs = [
        e for e in events
        if e.get("kind") == "request" and e.get("arm") == arm
    ]
    cold = [e["ttft_s"] for e in reqs if e.get("tag") == "cold"]
    hot = [e["ttft_s"] for e in reqs if e.get("tag") == "hot"]
    dcold = [e.get("decode_tok_s") for e in reqs if e.get("tag") == "cold"]
    dhot = [e.get("decode_tok_s") for e in reqs if e.get("tag") == "hot"]
    inside = [
        s.get("ane_ffn") for w, s in status
        if begin <= w <= end and s.get("ane_ffn")
    ]
    ane = None
    if inside:
        ane = {
            "state": sorted({a["state"] for a in inside}),
            "share": [
                round(min(a["share"] for a in inside), 4),
                round(max(a["share"] for a in inside), 4)
            ],
            "split_commands": [
                inside[0]["split_commands"], inside[-1]["split_commands"]
            ],
            "ane_ms": [
                round(inside[0]["ane_ms"], 1),
                round(inside[-1]["ane_ms"], 1)
            ],
            "reruns": [inside[0]["reruns"], inside[-1]["reruns"]],
            "evaluations": [
                inside[0]["evaluations"], inside[-1]["evaluations"]
            ],
        }
    g = [f for w, f in gpu if begin <= w <= end]
    gpu_summary = None
    if g:
        gpu_summary = {
            "gpu_mhz": mean(f.get("gpu_mhz") for f in g),
            "gpu_w": mean(f.get("gpu_w") for f in g),
            "ane_w": mean(f.get("ane_w") for f in g),
            "samples": len(g),
        }
    return {
        "role": ("control" if arm == "solo" else "shared"),
        "seconds": round(end - begin, 1),
        "ttft_cold_s": p50p90(cold),
        "ttft_hot_s": p50p90(hot),
        "decode_tok_s": {
            "cold": round(st.median([v for v in dcold if v is not None]), 1)
            if any(v is not None for v in dcold) else None,
            "hot": round(st.median([v for v in dhot if v is not None]), 1)
            if any(v is not None for v in dhot) else None,
        },
        "ane_ffn": ane,
        "gpu": gpu_summary,
    }


def ane_entry(work, name, config):
    directory = work / "DB" / "runs" / name
    events = read_jsonl(directory / "switch.jsonl")
    status = status_samples(directory / "status.jsonl")
    gpu = gpustat(work / "DB" / f"{name}_gpustat.txt")
    budget = directory / "budget_summary.json"
    peak = json.loads(budget.read_text()) if budget.exists() else {}
    log = (directory / "server.log").read_text() if (
        directory / "server.log").exists() else ""
    ready = READY.search(log)
    ane_line = ANE.search(log)
    entry = {
        "id": name,
        "kind": "ane_prefill",
        "config": config,
        "commit": commits(directory),
        "source_dir": str(directory),
        "budget_peak_gib": round(peak["max_gib"], 2) if peak else None,
        "splash_planned_memory": {
            "context": ready.group(1) if ready else None,
            "ane_share": float(ane_line.group(1)) if ane_line else None,
        },
        "phases": {},
        "failure": None,
    }
    for arm, begin, end in phases(events):
        entry["phases"][arm] = ane_phase(arm, begin, end, events, status,
                                         gpu)
    return entry


def p2m_entry(work, name, cap, source_name):
    directory = work / "DB" / "runs" / name
    log = (directory / "server.log").read_text() if (
        directory / "server.log").exists() else ""
    refusal = REQUIRED.search(log)
    plan = {}
    for key, pattern in PLAN.items():
        match = pattern.search(log)
        if match:
            plan[key] = int(match.group(1).replace(",", ""))
    ready = READY.search(log)
    failure = None
    if refusal:
        failure = {
            "stage": "bootstrap memory_planning",
            "required_bytes": int(refusal.group(1)),
            "budget_bytes": int(refusal.group(2)),
            "verbatim": next(
                line for line in log.splitlines() if REQUIRED.search(line)),
        }
    elif plan.get("context_tokens") is not None and (
            "memory audit failed" in log):
        failure = {
            "stage": "warmup memory audit",
            "verbatim": next(
                line for line in log.splitlines()
                if "memory audit failed" in line),
        }
    entry = {
        "id": source_name,
        "kind": "splash_only_memory_cap",
        "config": f"Splash alone (no trainer); language-only assembly; "
        f"--max-memory {cap}",
        "commit": commits(directory),
        "source_dir": str(directory),
        "cap": cap,
        "splash_planned_memory": plan,
        "served": failure is None and ready is not None,
        "context": ready.group(1) if ready else None,
        "streams_weights_from_ssd": bool(plan.get("streamed_table_cache")),
        "ttft_cold_s": None,
        "ttft_hot_s": None,
        "failure": failure,
    }
    if entry["served"]:
        events = read_jsonl(directory / "switch.jsonl")
        reqs = [
            e for e in events
            if e.get("kind") == "request" and e.get("tag") in ("cold", "hot")
        ]
        entry["ttft_cold_s"] = p50p90(
            [e["ttft_s"] for e in reqs if e.get("tag") == "cold"])
        entry["ttft_hot_s"] = p50p90(
            [e["ttft_s"] for e in reqs if e.get("tag") == "hot"])
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--work",
        type=Path,
        default=Path("/Users/Shared/dev/scratch/inkling/work"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    work = args.work
    trainer = ("Splash resident (no release); trainer int8 --fused, never "
               "yields; ")
    entries = [
        ane_entry(work, "ane1_on", trainer + "ANE default on; 48 GB machine"),
        ane_entry(work, "ane2_off",
                  trainer + "Splash --disable-ane; 48 GB machine"),
        p2m_entry(work, "p2mem_smoke", "16G", "p2mem_16G"),
        p2m_entry(work, "p2m_17G", "17G", "p2m_17G"),
        p2m_entry(work, "p2m_18G", "18G", "p2m_18G"),
    ]
    references = {}
    for name in ("d1_slices", "d2_bgqos"):
        summary = work / "K1" / "dp" / name / "summary.json"
        if summary.exists():
            references[name] = {
                "path": str(summary),
                "note": "K1d decode-parallel summary, referenced not "
                "recomputed",
                "content": json.loads(summary.read_text()),
            }
    payload = {
        "purpose":
        "Shared-access ways tried without a gain (PI4 10:0x report section)",
        "budget_gib": 22.355,
        "note": "48 GB feasibility runs for the ANE rows; the 22.355 GiB "
        "budget does not apply to them.",
        "entries": entries,
        "references": references,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {args.out} ({len(entries)} entries, "
          f"{len(references)} references)")


if __name__ == "__main__":
    main()
