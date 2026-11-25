"""Independent check of the four demo v2 recordings (#1).

Reads the take directories and the queue logs only; does not use
``check_take.py``. For every take it checks:

1. rc: the queue item's ``rc=0`` and ``segment.jsonl``'s ``end.agent_rc``;
2. training: 500 step events with k = 0..499 and
   ``done.reached_max_steps``;
3. memory (24 GB takes): every ``budget.jsonl`` sample through the
   ``stopped`` event is <= ``--limit`` GiB;
4. the eight user sentences are the ones in ``script_formal.json``;
5. every tool result follows a model completion that asked for that tool,
   and every requested tool has a result.

usage: verify_demo_takes.py --rec REC_DIR --script script_formal.json
    --queue-log QUEUE_LOG_DIR [--limit 22.355]
"""
import argparse
import glob
import json
from pathlib import Path

TAKES = ("48_left", "48_right", "24_right", "24_left")


def read_jsonl(path):
    """Records of a JSON-lines file."""
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def take_dir(rec, take):
    """Directory of one take; fails loudly when missing."""
    path = Path(rec) / take
    assert path.is_dir(), f"missing take {path}"
    return path


def check_rc(take, take_path, queue_log):
    """Queue rc and the segment's own agent rc."""
    item = take.replace("_", "")
    metas = glob.glob(str(Path(queue_log) / f"*_{item}.meta"))
    assert len(metas) == 1, (take, metas)
    meta = Path(metas[0]).read_text()
    assert "rc=0" in meta, (take, meta)
    segment = read_jsonl(take_path / "segment.jsonl")
    kinds = [event["kind"] for event in segment]
    for needed in ("start", "pid", "t0", "end", "stopped"):
        assert needed in kinds, (take, needed)
    end = next(event for event in segment if event["kind"] == "end")
    assert end["agent_rc"] == 0, (take, end)
    stopped = next(
        event["wall"] for event in segment if event["kind"] == "stopped")
    return meta, stopped


def check_steps(take_path):
    """500 training steps and the trainer's own completion flag."""
    events = read_jsonl(take_path / "trainer" / "trainer.jsonl")
    steps = [event for event in events if event["kind"] == "step"]
    assert len(steps) == 500, (len(steps),)
    assert [event["k"] for event in steps] == list(range(500))
    done = next(event for event in events if event["kind"] == "done")
    assert done["reached_max_steps"] is True and done["steps"] == 500, done
    return steps[-1]["wall"]


def check_budget(take_path, limit, stopped, judge):
    """Peak of every sample through ``stopped``; judged on the 24 GB takes."""
    samples = read_jsonl(take_path / "budget.jsonl")
    peak = max(sample["total_gib"] for sample in samples)
    over = sum(1 for sample in samples if sample["total_gib"] > limit)
    summary = json.loads((take_path / "budget_summary.json").read_text())
    assert summary["samples"] == len(samples), (summary, len(samples))
    assert abs(summary["max_gib"] - peak) <= 1e-9, (summary, peak)
    assert samples[0]["since_start_s"] < 1.0, samples[0]["since_start_s"]
    assert samples[-1]["wall"] >= stopped - 1.0, (samples[-1]["wall"], stopped)
    if judge:
        assert over == 0, over
    return len(samples), peak, over


def check_script(take_path, script):
    """The eight user sentences, verbatim and in order."""
    users = [
        event["user"]
        for event in read_jsonl(take_path / "agent.jsonl")
        if "user" in event
    ]
    assert users == [entry["text"] for entry in script], (len(users),)
    return len(users)


def check_tools(take_path):
    """Every tool result answers a tool the preceding completion requested."""
    pending = []
    results = 0
    for event in read_jsonl(take_path / "agent.jsonl"):
        if "tool_calls" in event:
            assert not pending, pending
            pending = list(event["tool_calls"])
        elif "tool" in event:
            assert pending and pending[0] == event["tool"], (pending, event)
            pending.pop(0)
            results += 1
    assert not pending, pending
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rec", type=Path, required=True)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--queue-log", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=22.355)
    args = parser.parse_args()
    script = json.loads(args.script.read_text())

    for take in TAKES:
        path = take_dir(args.rec, take)
        _, stopped = check_rc(take, path, args.queue_log)
        check_steps(path)
        sentences = check_script(path, script)
        tools = check_tools(path)
        judge = take.startswith("24")
        samples, peak, _ = check_budget(path, args.limit, stopped, judge)
        memory = (f"{samples} samples, peak {peak:.2f} GiB, 0 over" if judge
                  else f"{samples} samples, peak {peak:.2f} GiB, not judged")
        print(f"{take}: rc=0 both; 500 steps; {sentences} sentences verbatim; "
              f"{tools} tool calls matched; {memory}")
    print("PASS four takes")


if __name__ == "__main__":
    main()
