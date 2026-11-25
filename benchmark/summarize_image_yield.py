"""Summary of the chat-while-generating runs (#1, demo v3 beat 4).

Reads the run directories of ``bench_image_yield.py run``:

* the solo run (``--solo-llm``, mode none, no requests during the images):
  the LLM's TTFT on an idle GPU and the compiled step time;
* the block solo run (mode block, no requests): the uncompiled step time;
* the arm runs (``--positions``): one mode and one arrival position each.

Definitions:

* A step lasts from its start to the next step start of the same image;
  step 0 (prompt encoding, compile) and the last step of an image (it runs
  into the VAE decode) have no clean duration and are left out.
* Image delay of a request = sum over the steps that overlap its window
  ``[t0, t_done]`` of (step duration - solo median step), where the solo
  median comes from the block solo run for block and from the solo run for
  none / step (both keep mflux's compiled predict). Pauses (step / block)
  and GPU sharing (none) both land there. Requests that outlived the last
  finished step are left out of the median.
* Block cost = median step of the block solo run / median step of the solo
  run - 1.
* Footprint = max of the 0.25 s ``budget.jsonl`` samples, the whole run and
  each process tree (LLM server, generator).

``verify_image_yield.py`` (K2g) takes the baseline step from the free steps
of the same run instead of the solo run; ``own_free_step_s`` is that number,
so the two can be compared.

Example: python benchmark/summarize_image_yield.py --runs RUNS_DIR \
  --solo 12_solo_r --solo-block 11_soloblock --out summary.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

MODES = ("none", "step", "block")
TAGS = ("cold", "hot")


def read_events(path):
    """Events of one jsonl log."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def step_spans(gen_events):
    """(image, step, start, end) of every step with a clean duration."""
    steps = [e for e in gen_events if e["kind"] == "step"]
    return [(a["image"], a["step"], a["at"], b["at"])
            for a, b in zip(steps, steps[1:])
            if a["image"] == b["image"] and a["step"] >= 1]


def overlaps(span, request):
    return span[2] < request["t_done"] and span[3] > request["t0"]


def gpu_mhz(run_dir, start, end):
    """Mean GPU MHz of the gpustat samples in [start, end] (wall times)."""
    day = time.mktime(time.localtime(start)[:3] + (0, 0, 0, 0, 0, -1))
    values = []
    for line in (run_dir / "gpustat.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        clock, field = line.split()[:2]
        hours, minutes, seconds = clock.split(":")
        at = day + int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if start <= at <= end:
            values.append(float(field.split("=")[1].rstrip("~")))
    return statistics.mean(values) if values else None


def load_run(run_dir):
    """Requests, steps, images, acks and footprint of one run directory."""
    bench = read_events(run_dir / "bench.jsonl")
    gen = read_events(run_dir / "gen" / "gen.jsonl")
    requests = [e for e in bench if e["kind"] == "request"]
    arm = [r for r in requests if r["arm"] not in ("warm", "solo")]
    proxy_log = run_dir / "gen" / "proxy.jsonl"
    acks = []
    if proxy_log.exists():
        proxy = read_events(proxy_log)
        rids = [e["rid"] for e in proxy if e["kind"] == "req_in"]
        waits = {e["rid"]: e["wait_s"] for e in proxy if e["kind"] == "ack"}
        acks = [waits.get(rid) for rid in rids]
        assert len(acks) == len(arm), f"{run_dir}: proxy / request mismatch"
    gen_pid = next(e["pid"] for e in bench if e["kind"] == "gen_ready")
    gen_ready = next(e["wall"] for e in bench if e["kind"] == "gen_ready")
    gen_exit = next(e["wall"] for e in bench if e["kind"] == "gen_exit")
    peak = {"total": 0.0, "llm": 0.0, "gen": 0.0}
    for sample in read_events(run_dir / "budget.jsonl"):
        peak["total"] = max(peak["total"], sample["total_gib"])
        for pid, gib in sample["trees_gib"].items():
            role = "gen" if int(pid) == gen_pid else "llm"
            peak[role] = max(peak[role], gib)
    spans = step_spans(gen)
    free = [s[3] - s[2] for s in spans if not any(overlaps(s, r) for r in arm)]
    return {
        "run": run_dir.name,
        "solo_requests": [r for r in requests if r["arm"] == "solo"],
        "requests": arm,
        "acks": acks,
        "spans": spans,
        "own_free_step_s": statistics.median(free) if free else None,
        "images": [e for e in gen if e["kind"] == "image"],
        "peak_gib": peak,
        "gpu_mhz": gpu_mhz(run_dir, gen_ready, gen_exit),
        "window": (bench[0]["wall"], bench[-1]["wall"]),
    }


def median_step(run):
    return statistics.median(s[3] - s[2] for s in run["spans"])


def request_rows(run, solo_step):
    """One row per request: TTFT, ack wait and image delay."""
    rows = []
    for index, r in enumerate(run["requests"]):
        hit = [s for s in run["spans"] if overlaps(s, r)]
        rows.append({
            "run":
                run["run"],
            "mode":
                r["mode"],
            "pos":
                r["pos"],
            "tag":
                r["tag"],
            "rep":
                r["rep"],
            "ttft_s":
                r["ttft_s"],
            "total_s":
                r["total_s"],
            "ack_s":
                run["acks"][index] if run["acks"] else None,
            "steps_overlapped":
                len(hit),
            # False when the request outlived the run's last step with an
            # end; a request across two images (VAE decode between) counts.
            "covered":
                bool(run["spans"]) and run["spans"][-1][3] >= r["t_done"],
            "delay_s":
                sum(s[3] - s[2] - solo_step for s in hit),
        })
    return rows


def cell_table(rows, solo_ttft):
    """TTFT p50 per (pos, mode, tag), vs none at the same pos and vs solo."""
    cells = {}
    for row in rows:
        cells.setdefault((row["pos"], row["mode"], row["tag"]), []).append(row)
    out = []
    for (pos, mode, tag), group in sorted(
            cells.items(),
            key=lambda kv:
        (kv[0][0], MODES.index(kv[0][1]), TAGS.index(kv[0][2]))):
        ttft = statistics.median(r["ttft_s"] for r in group)
        none = cells.get((pos, "none", tag))
        acks = [r["ack_s"] for r in group if r["ack_s"] is not None]
        out.append({
            "pos":
                pos,
            "mode":
                mode,
            "tag":
                tag,
            "n":
                len(group),
            "ttft_p50_s":
                ttft,
            "ttft_s": [r["ttft_s"] for r in group],
            "vs_none":
                (ttft /
                 statistics.median(r["ttft_s"] for r in none) if none else None
                ),
            "vs_solo":
                ttft / solo_ttft[tag],
            "ack_max_s":
                max(acks) if acks else None,
            "ack_timeouts":
                sum(r["ack_s"] is None for r in group) if mode != "none" else 0,
            # A request that outlived the last finished step misses steps.
            "delay_s": [r["delay_s"] for r in group if r["covered"]],
            "uncovered":
                sum(not r["covered"] for r in group),
        })
        delays = out[-1]["delay_s"]
        out[-1]["delay_p50_s"] = statistics.median(delays) if delays else None
    return out


def print_report(result):
    solo = result["solo"]
    print(f"solo LLM TTFT p50 cold {solo['ttft_p50_s']['cold']:.3f} s, "
          f"hot {solo['ttft_p50_s']['hot']:.3f} s; median step "
          f"compiled {solo['step_s']:.3f} s, block "
          f"{result['solo_block']['step_s']:.3f} s -> block cost "
          f"{100 * result['block_cost']:+.1f}%")
    print("| pos | mode | tag | n | TTFT p50 s | vs none | vs solo "
          "| ack max s | image delay p50 s (n) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in result["cells"]:
        vs_none = f"{c['vs_none']:.2f}" if c["vs_none"] else "-"
        ack = f"{c['ack_max_s']:.3f}" if c["ack_max_s"] is not None else "-"
        delay = (f"{c['delay_p50_s']:+.2f}"
                 if c["delay_p50_s"] is not None else "-")
        print(f"| {c['pos']} | {c['mode']} | {c['tag']} | {c['n']} "
              f"| {c['ttft_p50_s']:.3f} | {vs_none} | {c['vs_solo']:.2f} "
              f"| {ack} | {delay} ({len(c['delay_s'])}) |")
    print("| run | own free step s | GPU MHz | peak GiB total / llm / gen |")
    print("|---|---|---|---|")
    for run in result["runs"]:
        free = run["own_free_step_s"]
        free = f"{free:.3f}" if free is not None else "-"
        mhz = run["gpu_mhz"]
        mhz = f"{mhz:.0f}" if mhz is not None else "-"
        peak = run["peak_gib"]
        print(f"| {run['run']} | {free} | {mhz} | "
              f"{peak['total']:.1f} / {peak['llm']:.1f} / {peak['gen']:.1f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--solo", default="12_solo_r")
    ap.add_argument("--solo-block", default="11_soloblock")
    ap.add_argument("--arms",
                    nargs="*",
                    default=None,
                    help="arm run names (default: every [23]?_p* directory)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    solo = load_run(args.runs / args.solo)
    solo_block = load_run(args.runs / args.solo_block)
    names = args.arms or sorted(p.name for p in args.runs.glob("[23]?_p*"))
    arms = [load_run(args.runs / name) for name in names]
    solo_ttft = {
        tag:
            statistics.median(r["ttft_s"]
                              for r in solo["solo_requests"]
                              if r["tag"] == tag) for tag in TAGS
    }
    step = {
        "none": median_step(solo),
        "step": median_step(solo),
        "block": median_step(solo_block)
    }
    rows = [
        row for run in arms
        for row in request_rows(run, step[run["requests"][0]["mode"]])
    ]
    keep = ("run", "own_free_step_s", "images", "peak_gib", "gpu_mhz", "window")
    result = {
        "solo": {
            "run": solo["run"],
            "ttft_p50_s": solo_ttft,
            "step_s": step["none"]
        },
        "solo_block": {
            "run": solo_block["run"],
            "step_s": step["block"]
        },
        "block_cost": step["block"] / step["none"] - 1,
        "cells": cell_table(rows, solo_ttft),
        "requests": rows,
        "runs": [{
            k: run[k] for k in keep
        } for run in [solo, solo_block] + arms],
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    print_report(result)


if __name__ == "__main__":
    main()
