"""Decode speed and training rate when the trainer runs on during decode.

One LLM server and one trainer (``tinytune.sched.trainer`` in ``block``
mode, no weight release: a 48 GB signal, no 24 GB budget). For every request
the trainer first yields at a block boundary (``REQ_FLAG``) so prefill runs
alone; at the first streamed token an arm either keeps the trainer paused to
the end of the answer (``yield``, the g3 behaviour) or lets it go on with a
sleep of ``tN`` = N ms at every block checkpoint (``THROTTLE``).

Per request: TTFT, decode tok/s (tokens after the first over the time after
the first token), and the training done inside the decode window in steps,
from the trainer's step events (a step's work is counted pro rata to its
overlap with the window). Under ``yield`` the step that holds the pause spans
the window, so it shows ~0.1 of the solo rate although no training ran.
Writes RUN_DIR/requests.jsonl and summary.json.

usage: bench_decode_parallel.py RUN_DIR --server-cmd CMD --trainer-cmd CMD
                                --order ARM ... [--reqs-per-arm N]
"""
import argparse
import http.client
import json
import shlex
import signal
import statistics
import subprocess
import time
from pathlib import Path

from tinytune.sched.gate import YieldGate

QUESTION = ("Explain, step by step and in detail, how LoRA fine-tuning of a "
            "diffusion transformer works, covering the forward pass, the "
            "backward pass, memory use and what limits speed on a laptop GPU. "
            "Write at least 600 words.")


def wait_http(port, path, timeout):
    """Wait until GET ``path`` answers 200."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", path)
            if conn.getresponse().status == 200:
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit(f"server on {port} not ready after {timeout} s")


def stream(port, model, context, max_tokens, on_first):
    """One streamed chat request; returns its timing record."""
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": context + "\n\n" + QUESTION
        }],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {
            "include_usage": True
        },
        "chat_template_kwargs": {
            "enable_thinking": False
        },
    }
    start = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request("POST",
                 "/v1/chat/completions",
                 body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    first = None
    usage = None
    buf = b""
    while chunk := response.read1(65536):
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            data = json.loads(line[5:])
            usage = data.get("usage") or usage
            for choice in data.get("choices") or []:
                if first is None and (choice.get("delta") or {}).get("content"):
                    first = time.time()
                    on_first()
    done = time.time()
    conn.close()
    assert first is not None and usage, "no token or no usage in the answer"
    tokens = usage["completion_tokens"]
    return {
        "start": start,
        "first": first,
        "done": done,
        "ttft_s": first - start,
        "tokens": tokens,
        "decode_tok_s": (tokens - 1) / (done - first),
    }


def steps_in(steps, begin, end):
    """Steps of training done in [begin, end], pro rata to overlap."""
    done = 0.0
    for step in steps:
        lo, hi = step["start"], step["start"] + step["s"]
        overlap = min(hi, end) - max(lo, begin)
        if overlap > 0:
            done += overlap / step["s"]
    return done


def run_arm(gate, arm, args, port, context):
    """One request under ``arm``; returns its record."""
    slice_ms = None if arm == "yield" else int(arm[1:])
    gate.raise_flag()
    ack_s = gate.wait_ack(10)
    assert ack_s is not None, "trainer did not yield"

    def on_first():
        if slice_ms is not None:
            gate.throttle(slice_ms)
            gate.clear_flag()

    record = stream(port, args.model, context, args.max_tokens, on_first)
    gate.clear_flag()
    gate.unthrottle()
    return {"arm": arm, "ack_s": ack_s, **record}


def summarize(records, steps, solo_step_s):
    """Per arm medians; training rate relative to the trainer running alone."""
    for record in records:
        window = record["done"] - record["first"]
        record["train_steps"] = steps_in(steps, record["first"], record["done"])
        record["train_rate"] = record["train_steps"] / window * solo_step_s
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in records):
        rows = [r for r in records if r["arm"] == arm]
        out[arm] = {
            key: statistics.median(r[key] for r in rows)
            for key in ("ttft_s", "decode_tok_s", "tokens", "train_steps",
                        "train_rate")
        }
        out[arm]["n"] = len(rows)
        out[arm]["decode_tok_s_all"] = [r["decode_tok_s"] for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--server-cmd", required=True, help="with {port}")
    ap.add_argument("--server-cwd", default=None)
    ap.add_argument("--port", type=int, default=8142)
    ap.add_argument("--model", default="mlx-community/Qwen3.8-27B-4bit")
    ap.add_argument("--trainer-cmd", required=True, help="with {run_dir}")
    ap.add_argument("--trainer-cwd", default=None)
    ap.add_argument("--context", required=True, help="text file")
    ap.add_argument("--ctx-chars", type=int, default=14400)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--order",
                    nargs="+",
                    required=True,
                    help="arms in run order: yield or tN (N ms per block)")
    ap.add_argument("--reqs-per-arm", type=int, default=3)
    ap.add_argument("--idle-s",
                    type=float,
                    default=2.0,
                    help="trainer alone before each request")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True)
    context = Path(args.context).read_text()[:args.ctx_chars]
    trainer_dir = run_dir / "trainer"
    trainer_dir.mkdir()
    (trainer_dir / "CONTROL").write_text(
        json.dumps({
            "mode": "block",
            "arm": "decode"
        }))
    gate = YieldGate(trainer_dir)
    with open(run_dir / "server.log",
              "w") as server_log, open(trainer_dir / "trainer.log",
                                       "w") as trainer_log:
        server = subprocess.Popen(  # pylint: disable=consider-using-with
            shlex.split(args.server_cmd.format(port=args.port)),
            cwd=args.server_cwd,
            stdout=server_log,
            stderr=subprocess.STDOUT)
        trainer = None
        try:
            wait_http(args.port, "/ready", 600)
            # Loads the weights and caches the prefix every request shares.
            stream(args.port, args.model, context, 16, lambda: None)
            trainer = subprocess.Popen(  # pylint: disable=consider-using-with
                shlex.split(args.trainer_cmd.format(run_dir=trainer_dir)),
                cwd=args.trainer_cwd,
                stdout=trainer_log,
                stderr=subprocess.STDOUT)
            while not (trainer_dir / "TRAIN_READY").exists():
                assert trainer.poll() is None, "trainer exited"
                time.sleep(0.1)
            records = []
            for arm in args.order:
                for _ in range(args.reqs_per_arm):
                    time.sleep(args.idle_s)
                    records.append(run_arm(gate, arm, args, args.port, context))
                    print(json.dumps(records[-1]), flush=True)
            (trainer_dir / "STOP").write_text("")
            assert trainer.wait(timeout=120) == 0, "trainer failed"
        finally:
            for process in (trainer, server):
                if process is not None and process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                    process.wait(timeout=60)
    events = [
        json.loads(line)
        for line in (trainer_dir / "trainer.jsonl").read_text().splitlines()
    ]
    steps = [e for e in events if e["kind"] == "step"]
    # Steps clear of every request (and its yield) ran at full speed.
    alone = [
        e["s"] for e in steps if all(e["start"] + e["s"] < r["start"] -
                                     0.5 or e["start"] > r["done"]
                                     for r in records)
    ]
    assert len(alone) >= 3, f"only {len(alone)} steps ran alone"
    solo_step_s = statistics.median(alone)
    summary = summarize(records, steps, solo_step_s)
    with open(run_dir / "requests.jsonl", "w") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
    (run_dir / "summary.json").write_text(
        json.dumps({
            "solo_step_s": solo_step_s,
            "arms": summary
        }, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
