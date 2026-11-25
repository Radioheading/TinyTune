"""Tables and JSON for ``bench_elastic.py`` runs (#6, P1 / P2).

P1 (``tiers`` runs): per segment the steady s/step (the first ``--skip``
steps after a switch dropped), the trainer's and both trees' peak footprint,
budget overruns and the mean GPU MHz of the busy gpustat samples
(idle_pct < 50). Switches: how long each took and the footprints around it.

P2 (``signal`` runs): per cell the TTFT, when the server's restore began and
ended relative to the request (``restore_begin`` / ``restore_end`` of
SPLASH_RESTORE_TIMING), the trainer's ack after the signal or request, the
training lost to a dropped big step, and budget overruns in the cell.

P3 (``agent`` runs): per strategy the round's wall time, its TTFTs, the
server's restores and releases, and the training steps finished inside the
round (steps / s of round wall time), with budget overruns.

Typing runs (misfire path): per cell the key count, when the flag came down
and the first big step ended after the last key, the trainer's pause, the
step dropped at the first key, the restores, and budget overruns.

usage: summarize_elastic.py RUN_DIR... [--out JSON]
"""
import argparse
import datetime
import json
import statistics
from pathlib import Path

BUSY_IDLE_PCT = 50


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.startswith("{")]


def restore_events(run):
    """(kind, wall) of the server's restore_begin / restore_end lines."""
    out = []
    with open(run / "server.log", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("[restore-timing]"):
                continue
            event = json.loads(line.split(" ", 1)[1])
            if event["event"] in ("restore_begin", "restore_end"):
                out.append((event["event"], event["t"]))
    return out


def gpustat(run, day):
    """[(wall, mhz, idle_pct, die_c_max)] from gpustat.txt."""
    rows = []
    with open(run / "gpustat.txt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or "gpu_mhz=" not in line:
                continue
            stamp, *fields = line.split()
            values = dict(field.split("=", 1) for field in fields)
            clock = datetime.datetime.strptime(stamp, "%H:%M:%S.%f").time()
            wall = datetime.datetime.combine(day, clock).timestamp()
            rows.append((wall, float(values["gpu_mhz"].rstrip("~")),
                         float(values["idle_pct"]), float(values["die_c_max"])))
    return rows


def window_stats(budget, pid, gpu, t0, t1):
    """Budget and frequency figures inside [t0, t1]."""
    samples = [b for b in budget if t0 <= b["wall"] <= t1]
    busy = [g for g in gpu if t0 <= g[0] <= t1 and g[2] < BUSY_IDLE_PCT]
    temps = [g[3] for g in gpu if t0 <= g[0] <= t1]
    return {
        "budget_samples":
            len(samples),
        "over":
            sum(b["over"] for b in samples),
        "max_total_gib":
            max((b["total_gib"] for b in samples), default=None),
        "max_trainer_gib":
            max((b["trees_gib"].get(pid, 0.0) for b in samples), default=None),
        "busy_mhz":
            statistics.mean(g[1] for g in busy) if busy else None,
        "busy_samples":
            len(busy),
        "die_c_first_last": [temps[0], temps[-1]] if temps else None,
    }


def trainer_pid(budget):
    """The trainer tree is the one that is not there from the start."""
    first = set(budget[0]["trees_gib"])
    for sample in budget:
        new = set(sample["trees_gib"]) - first
        if new:
            return new.pop()
    raise AssertionError("no trainer tree in budget.jsonl")


def tiers(run, skip):
    switch = read_jsonl(run / "switch.jsonl")
    steps = [
        e for e in read_jsonl(run / "trainer" / "trainer.jsonl")
        if e["kind"] == "step"
    ]
    budget = read_jsonl(run / "budget.jsonl")
    pid = trainer_pid(budget)
    gpu = gpustat(run, datetime.date.fromtimestamp(switch[0]["wall"]))
    segments = []
    begins = [e for e in switch if e["kind"] == "seg_begin"]
    ends = [e for e in switch if e["kind"] == "seg_end"]
    for begin, end in zip(begins, ends):
        seg = [
            s for s in steps if begin["wall"] <= s["wall"] <= end["wall"] and
            s["tier"] == begin["tier"]
        ][skip:]
        t0, t1 = seg[0]["wall"] - seg[0]["s"], seg[-1]["wall"]
        times = [s["s"] for s in seg]
        segments.append({
            "seg": begin["seg"],
            "tier": begin["tier"],
            "steps": len(seg),
            "median_s": statistics.median(times),
            "min_s": min(times),
            "max_s": max(times),
            "forward_median_s": (statistics.median(
                s["forward_s"] for s in seg) if seg[0]["forward_s"] else None),
            "window": [t0, t1],
            **window_stats(budget, pid, gpu, t0, t1),
        })
    switches = []
    for begin, end in zip([e for e in switch if e["kind"] == "switch_begin"],
                          [e for e in switch if e["kind"] == "switch_end"]):
        switches.append({
            "to": begin["tier"],
            "begin": begin["wall"],
            "s": end["wall"] - begin["wall"],
            **window_stats(budget, pid, gpu, begin["wall"], end["wall"] + 2.0),
        })
    return {
        "segments": segments,
        "switches": switches,
        "run_budget": json.loads((run / "budget_summary.json").read_text()),
    }


def signal(run):
    switch = read_jsonl(run / "switch.jsonl")
    proxy = read_jsonl(run / "trainer" / "proxy.jsonl")
    trainer = read_jsonl(run / "trainer" / "trainer.jsonl")
    budget = read_jsonl(run / "budget.jsonl")
    pid = trainer_pid(budget)
    gpu = gpustat(run, datetime.date.fromtimestamp(switch[0]["wall"]))
    restores = restore_events(run)
    requests = [
        e for e in switch if e["kind"] == "request" and e["arm"] == "ours"
    ]
    signals = [e for e in switch if e["kind"] == "signal_sent"]
    cells = []
    for i, req in enumerate(requests):
        start = (next(
            (s["wall"] for s in signals if s["cell"] == req["cell"] and
             req["t0"] - req["lead_s"] - 0.5 <= s["wall"] <= req["t0"]),
            req["t0"]))
        end = requests[i + 1]["t0"] - 1.0 if i + 1 < len(
            requests) else req["t_done"] + 3.0
        begin = [
            t for kind, t in restores
            if kind == "restore_begin" and start <= t <= req["t_done"]
        ]
        finish = [
            t for kind, t in restores
            if kind == "restore_end" and start <= t <= req["t_done"]
        ]
        abort = [
            e for e in trainer
            if e["kind"] == "abort" and start <= e["wall"] <= req["t0"] + 2.0
        ]
        acks = [
            e for e in proxy
            if e["kind"] == "ack" and start <= e["wall"] <= req["t_done"]
        ]
        cells.append({
            "cell": req["cell"],
            "lead_s": req["lead_s"],
            "tier": req["tier"],
            "ttft_s": req["ttft_s"],
            "signal_to_request_s": req["t0"] - start,
            "ack_wait_s": acks[0]["wait_s"] if acks else None,
            "restore_begin_rel_request_s":
                (begin[0] - req["t0"] if begin else None),
            "restore_end_rel_request_s":
                (finish[0] - req["t0"] if finish else None),
            "restore_s": finish[0] - begin[0] if begin and finish else None,
            "dropped_step": abort[0]["where"] if abort else None,
            "dropped_s": abort[0]["lost_s"] if abort else None,
            "t_signal": start,
            "t_request": req["t0"],
            "t_first_token": req["t0"] + req["ttft_s"],
            "t_done": req["t_done"],
            **window_stats(budget, pid, gpu, start, end),
        })
    return {
        "cells": cells,
        "run_budget": json.loads((run / "budget_summary.json").read_text()),
    }


def agent(run):
    switch = read_jsonl(run / "switch.jsonl")
    trainer = read_jsonl(run / "trainer" / "trainer.jsonl")
    proxy = read_jsonl(run / "trainer" / "proxy.jsonl")
    budget = read_jsonl(run / "budget.jsonl")
    pid = trainer_pid(budget)
    gpu = gpustat(run, datetime.date.fromtimestamp(switch[0]["wall"]))
    restores = restore_events(run)
    rounds = []
    for begin, end in zip([e for e in switch if e["kind"] == "round_begin"],
                          [e for e in switch if e["kind"] == "round_end"]):
        t0, t1 = begin["wall"], end["wall"]
        requests = [
            e for e in switch if e["kind"] == "request" and
            e.get("strategy") == begin["strategy"] and t0 <= e["t0"] <= t1
        ]
        # An answer of only the end token has no content delta: its first
        # (and only) token arrives with the end of the response.
        ttft = [e["ttft_s"] or e["total_s"] for e in requests]
        steps = [
            e for e in trainer if e["kind"] == "step" and t0 <= e["wall"] <= t1
        ]
        rounds.append({
            "strategy":
                begin["strategy"],
            "linger_s":
                begin["linger_s"],
            "tools_s":
                begin["tools_s"],
            "round_s":
                end["s"],
            "answered_s":
                end["answered_s"],
            "turns":
                len(ttft),
            "empty_answers":
                sum(e["ttft_s"] is None for e in requests),
            "ttft_s":
                ttft,
            "ttft_median_s":
                statistics.median(ttft),
            "ttft_sum_s":
                sum(ttft),
            "restores":
                sum(kind == "restore_begin" and t0 <= t <= t1
                    for kind, t in restores),
            "releases":
                sum(e["kind"] == "llm_release" and t0 <= e["wall"] <= t1
                    for e in proxy),
            "steps":
                len(steps),
            "steps_per_s":
                len(steps) / end["s"],
            "dropped_steps":
                sum(e["kind"] == "abort" and t0 <= e["wall"] <= t1
                    for e in trainer),
            "window": [t0, t1],
            **window_stats(budget, pid, gpu, t0, t1),
        })
    return {
        "rounds": rounds,
        "run_budget": json.loads((run / "budget_summary.json").read_text()),
    }


def typing(run):
    switch = read_jsonl(run / "switch.jsonl")
    trainer = read_jsonl(run / "trainer" / "trainer.jsonl")
    budget = read_jsonl(run / "budget.jsonl")
    pid = trainer_pid(budget)
    gpu = gpustat(run, datetime.date.fromtimestamp(switch[0]["wall"]))
    restores = restore_events(run)
    cells = []
    for begin, action, end in zip(
        [e for e in switch if e["kind"] == "typing_begin"],
        [e for e in switch if e["kind"] == "typing_action"],
        [e for e in switch if e["kind"] == "typing_end"]):
        t0, t1 = begin["wall"], end["wall"]
        inside = [e for e in trainer if t0 <= e["wall"] <= t1]
        request = [
            e for e in switch
            if e["kind"] == "request" and t0 <= e["t0"] <= action["wall"]
        ]
        cells.append({
            "cell":
                begin["cell"],
            "keys":
                action["keys"],
            "flag_down_after_last_key_s":
                end["flag_down_after_last_key_s"],
            "first_big_step_after_last_key_s":
                end["first_big_step_after_last_key_s"],
            "paused_s":
                sum(e["paused_s"] for e in inside if e["kind"] == "yield"),
            "dropped_s":
                sum(e["lost_s"] for e in inside if e["kind"] == "abort"),
            "restores":
                sum(kind == "restore_begin" and t0 <= t <= t1
                    for kind, t in restores),
            "restore_end_after_last_key_s":
                next((t - action["last_key"]
                      for kind, t in restores
                      if kind == "restore_end" and t0 <= t <= t1), None),
            "ttft_s":
                request[0]["ttft_s"] if request else None,
            "window": [t0, t1],
            **window_stats(budget, pid, gpu, t0, t1),
        })
    return {
        "cells": cells,
        "run_budget": json.loads((run / "budget_summary.json").read_text()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--out")
    args = ap.parse_args()
    out = {}
    for name in args.runs:
        run = Path(name)
        kinds = {e["kind"] for e in read_jsonl(run / "switch.jsonl")}
        if "seg_begin" in kinds:
            out[run.name] = tiers(run, args.skip)
        elif "round_begin" in kinds:
            out[run.name] = agent(run)
        elif "typing_begin" in kinds:
            out[run.name] = typing(run)
        else:
            out[run.name] = signal(run)
        out[run.name]["tt_commit"] = (run /
                                      "tt_commit.txt").read_text().split()[0]
        print(run.name, json.dumps(out[run.name], indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
