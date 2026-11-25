"""Independent recount of a demo v5 take's numbers from its raw logs (#1).

Reads only what ``segment_v5.py`` leaves in a take directory, and none of
the demo code:

* ``segment.jsonl``: ``t0`` and the proxy's ``ack_wait`` per member;
* ``agent.jsonl``: typing (``type_begin`` / ``enter``), ``completion`` per
  LLM call (``ttft_s``, ``total_s``, ``reasoning_tokens``), ``replay`` (did
  the live answer equal the reference's), ``web_done``, ``finale_done``;
* ``trainer/trainer.jsonl``: ``step`` (``k`` from 0) and ``done``.

Per take: the workflow (the opening request entered, or its typing begun,
to ``finale_done``: the page's last tools and the product picture put in),
``web_done`` and the LoRA's ``done`` / 500th step from t0 and from the
opening's enter (the card's origin, M5 lead 15:5x; also the time from the
trainer process's launch to that enter), LLM call time and first
token (median / p90, p90 by linear interpolation), thinking tokens, the
share of replayed calls whose live answer matched the reference, and the
trainer's ack wait: all of them, and per call (the one between the call's
request and first token + 0.05 s; calls after training have none). Every
spread has median, p90, mean, sum and max.

Example: python benchmark/verify_demo_take.py --out check.json TAKE_DIR...
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np


def read(path):
    """Events of one jsonl log ([] if absent)."""
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]


def first(events, kind):
    return next((e for e in events if e["kind"] == kind), None)


def spread(values):
    """Median, p90 (linear), mean, sum and max, or Nones when empty."""
    values = [v for v in values if v is not None]
    if not values:
        return {
            "n": 0,
            **dict.fromkeys(("median", "p90", "mean", "sum", "max"))
        }
    return {
        "n": len(values),
        "median": statistics.median(values),
        "p90": float(np.percentile(values, 90)),
        "mean": statistics.mean(values),
        "sum": sum(values),
        "max": max(values),
    }


def call_acks(agent, acks, slack):
    """The trainer ack wait of every LLM call: the one logged between its
    request and first token + ``slack`` s (calls after training have none)."""
    requests = [e for e in agent if e["kind"] == "request"]
    calls = [e for e in agent if e["kind"] == "completion"]
    assert len(requests) == len(calls), (len(requests), len(calls))
    out = []
    for request, call in zip(requests, calls):
        end = request["wall"] + (call["ttft_s"] or 0.0) + slack
        hits = [a["s"] for a in acks if request["wall"] <= a["wall"] <= end]
        out.append(hits[0] if hits else None)
    return out


def check_take(take, steps):
    """The recounted numbers of one take."""
    segment = read(take / "segment.jsonl")
    agent = read(take / "agent.jsonl")
    trainer = read(take / "trainer" / "trainer.jsonl")
    t0 = first(segment, "t0")["wall"]
    arm = first(segment, "start")["arm"]
    opening = next(
        e for e in agent if e["kind"] == "type_begin" and int(e["turn"]) == 0)
    enter = next(
        e for e in agent if e["kind"] == "enter" and int(e["turn"]) == 0)
    finale = first(agent, "finale_done")
    web = first(agent, "web_done")
    last = [
        e for e in trainer if e["kind"] == "step" and int(e["k"]) == steps - 1
    ]
    done = first(trainer, "done")
    calls = [e for e in agent if e["kind"] == "completion"]
    replays = [e for e in agent if e["kind"] == "replay"]
    acks = [
        e for e in segment
        if e["kind"] == "ack_wait" and e["member"] == "trainer"
    ]
    reasoning = [c.get("reasoning_tokens") for c in calls]

    def rel(event, origin=t0):
        return event["wall"] - origin if event else None

    return {
        "take":
            take.name,
        "arm":
            arm,
        "workflow_from_enter_s":
            finale["wall"] - enter["wall"] if finale else None,
        "workflow_from_typing_s":
            finale["wall"] - opening["wall"] if finale else None,
        "enter_after_t0_s":
            enter["wall"] - t0,
        "trainer_launch_to_enter_s":
            enter["wall"] -
            next(e["wall"]
                 for e in segment
                 if e["kind"] == "pid" and e["role"] == "trainer"),
        "lora_done_from_enter_s":
            rel(done, enter["wall"]),
        "web_done_from_enter_s":
            rel(web, enter["wall"]),
        "web_done_s":
            rel(web),
        "finale_done_s":
            rel(finale),
        "lora_step_s":
            rel(last[0]) if last else None,
        "lora_done_event_s":
            rel(done),
        "steps_logged":
            sum(e["kind"] == "step" for e in trainer),
        "calls":
            len(calls),
        "call_total_s":
            spread([c["total_s"] for c in calls]),
        "call_ttft_s":
            spread([c["ttft_s"] for c in calls]),
        "reasoning_tokens_sum":
            sum(r or 0 for r in reasoning),
        "reasoning_tokens":
            spread(reasoning),
        "reasoning_tokens_missing":
            sum(r is None for r in reasoning),
        "replay_calls":
            len(replays),
        "replay_same":
            sum(bool(r["same"]) for r in replays),
        "trainer_ack_wait_per_call_s":
            spread(call_acks(agent, acks, slack=0.05)),
        "trainer_ack_wait_s":
            spread([a["s"] for a in acks]),
        "nudges":
            sum(e["kind"] == "nudge" for e in agent),
    }


def _fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("takes", nargs="+", type=Path)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [check_take(take, args.steps) for take in args.takes]
    Path(args.out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        calls, ttft = r["call_total_s"], r["call_ttft_s"]
        print(f"{r['take']} {r['arm']}: "
              f"workflow {_fmt(r['workflow_from_enter_s'])} s "
              f"(typing {_fmt(r['workflow_from_typing_s'])}), "
              f"lora_done from enter {_fmt(r['lora_done_from_enter_s'])} "
              f"(enter at t0 + {_fmt(r['enter_after_t0_s'])}), "
              f"web_done {_fmt(r['web_done_s'])}, "
              f"lora step {args.steps} {_fmt(r['lora_step_s'])} "
              f"(done {_fmt(r['lora_done_event_s'])}), "
              f"calls {r['calls']} total med {_fmt(calls['median'])} "
              f"p90 {_fmt(calls['p90'])}, "
              f"ttft med {_fmt(ttft['median'], 3)} p90 {_fmt(ttft['p90'], 3)}, "
              f"thinking {r['reasoning_tokens_sum']}, "
              f"replay {r['replay_same']}/{r['replay_calls']}, "
              f"ack med {_fmt(r['trainer_ack_wait_per_call_s']['median'], 3)}")


if __name__ == "__main__":
    main()
