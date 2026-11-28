#!/usr/bin/env python3
"""LLM-LoRA copy of ``bench_tradeoff.py``: the trainer is Qwen3-4B PubMedQA
LoRA (``tinytune.llm.trainer``, int8 + fusions, batch ``--train-batch``)
instead of FLUX.2 klein DreamBooth; Splash, model, requests, arms and the
summary are the same.

goal_1127 §1.3: one segment of the scheduling tradeoff (training speed vs
the local LLM's first token), M5 48 GB.

Every arm runs the same Splash build and model and, when it trains, the same
trainer and step graph (int8 W8A8G8 + every fusion + own attention backward,
big tier = no gradient checkpointing, ``--big-kernels fo --big-any-mode``);
arms differ only in what the trainer does when a chat request arrives:

  notrain  no trainer (the LLM alone)
  bare     trainer never yields (both share the GPU)
  step     trainer yields after the whole optimizer step (proxy, ack <= 20 s)
  ours     trainer yields at the next block (drops the step's partial work,
           proxy, ack <= 1 s)

Segment: Splash up + warm request -> trainer up (TRAIN_READY) -> ``--solo-s``
of training alone (the speed reference, same process) -> request phase:
``--requests`` chat turns of one conversation, turn k sent at
``t_p0 + k * period + jitter_k`` (jitter seeded, identical across arms; a turn
waits for the previous answer) -> trainer stopped.

Writes OUT/{segment.jsonl, requests.json, summary.json, server.log,
gpustat.txt, trainer/trainer.jsonl}. requests.json keeps every turn's token
arrival times (relative to the phase start) and text, for the demo replay.

usage: tradeoff.py OUT --arm notrain|bare|step|ours --tt TT_DIR
"""
import argparse
import http.client
import json
import os
import random
import signal
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

# The trainer of this copy: Qwen3-4B PubMedQA LoRA (``tinytune.llm.trainer``),
# int8 W8A8G8 + fusions; everything else is ``bench_tradeoff.py`` unchanged.
PY = "/Users/Shared/dev/scratch/tt_wk/.venv_llm/bin/python"
LLM_TRAIN_MODEL = "/Users/Shared/dev/scratch/tt_wk_data/qwen3_4b"
LLM_TRAIN_DATA = "/Users/Shared/dev/scratch/tt_wk_data/pubmedqa_labeled"
LLM = ("/Users/Shared/dev/scratch/inkling/work/WB/wf/models_vision/.resolved/"
       "07d791fe010585ce319578276b39f3de3deededa185d4d6ec403e7bce9b08f12")
MODEL = "mlx-community/Qwen3.8-27B-4bit"
SPLASH_K1 = "/Users/Shared/dev/scratch/splash-tt-k1"
HF_CACHE = "/Users/Shared/dev/scratch/inkling/work/WF/hf"
GPUSTAT = "/Users/Shared/dev/scratch/inkling/tools/gpustat.sh"
# The demo v6 character config: 512^2, no gradient checkpointing.
CONFIG = "/Users/Shared/dev/scratch/inkling/work/K1/v6/monster512_60.json"
CONTEXT = "/Users/Shared/dev/scratch/inkling/upstream/v172-base/docs/internals.md"
UPSTREAM_PORT, PROXY_PORT = 8143, 8153

ARMS = {
    "notrain": None,
    "bare": {"mode": "none", "ack": None},
    "step": {"mode": "step", "ack": 20.0},
    "ours": {"mode": "block", "ack": 1.0},
}
SYSTEM = ("You are a helpful local assistant on the user's Mac. Answer in a "
          "few plain sentences.")
QUESTIONS = (
    "Summarize what this document is about in three sentences.",
    "Which component decides when a request is admitted?",
    "What happens to the KV cache when a conversation continues?",
    "Explain prefill versus decode as used here.",
    "Give one risk of the design described.",
    "How would you test that part?",
    "What is the simplest change that would reduce first-token latency?",
    "Which numbers in the document would you double-check?",
    "Write a two-line commit message for that change.",
    "Thanks. One sentence: what should I read next?",
    "Which part of the server is the most complex?",
    "List three terms a newcomer should learn first.",
)


def log(out, kind, **fields):
    with open(out / "segment.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": kind, "wall": time.time(), **fields}) +
                "\n")


def wait_url(url, process, timeout):
    end = time.time() + timeout
    while time.time() < end:
        assert process is None or process.poll() is None, (
            f"exited while waiting for {url}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.25)
    raise SystemExit(f"{url} not ready after {timeout} s")


def chat(port, messages, max_tokens, t_ref):
    """One streamed turn; token chunk times are relative to ``t_ref``."""
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    conn.request("POST",
                 "/v1/chat/completions",
                 body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    chunks, usage, buf = [], None, b""
    while True:
        data = response.read1(65536)
        if not data:
            break
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            try:
                event = json.loads(line[5:])
            except json.JSONDecodeError:
                continue
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    chunks.append([time.time() - t_ref, piece])
    done = time.time()
    conn.close()
    tokens = (usage or {}).get("completion_tokens")
    first = chunks[0][0] + t_ref if chunks else None
    return {
        "http": response.status,
        "sent": t0 - t_ref,
        "done": done - t_ref,
        "ttft_s": (first - t0) if first else None,
        "total_s": done - t0,
        "completion_tokens": tokens,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or
                          {}).get("cached_tokens"),
        "decode_tok_s": ((tokens - 1) / (done - first)
                         if tokens and first and done > first else None),
        "chunks": chunks,
        "text": "".join(piece for _, piece in chunks),
    }


def steps_in(trainer_log, a, b):
    """Completed steps whose end lies in [a, b] (absolute wall times)."""
    if not trainer_log.exists():
        return [], []
    steps, aborts = [], []
    for line in trainer_log.read_text().splitlines():
        event = json.loads(line)
        if event["kind"] == "step" and a <= event["wall"] <= b:
            steps.append(event)
        elif event["kind"] == "abort" and a <= event["wall"] <= b:
            aborts.append(event)
    return steps, aborts


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--tt", required=True, help="TinyTune checkout")
    ap.add_argument("--solo-s", type=float, default=40.0)
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument("--period", type=float, default=15.0)
    ap.add_argument("--jitter", type=float, default=5.0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--ctx-chars", type=int, default=14400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-batch", type=int, default=2)
    return ap.parse_args()


def _exit_on_signal(signum, _frame):
    raise SystemExit(f"signal {signum}")


def main():
    # pylint: disable=too-many-locals,too-many-statements,consider-using-with
    signal.signal(signal.SIGHUP, _exit_on_signal)
    signal.signal(signal.SIGTERM, _exit_on_signal)
    args = parse_args()
    arm = ARMS[args.arm]
    out = Path(args.out)
    trainer_dir = out / "trainer"
    trainer_dir.mkdir(parents=True)
    env = dict(os.environ,
               PYTHONPATH=args.tt,
               PYTHONUNBUFFERED="1",
               HF_HUB_CACHE=HF_CACHE,
               HF_HUB_OFFLINE="1")
    server_cmd = [
        f"{SPLASH_K1}/.venv/bin/python", "-u", "-P", "-m", "server.server",
        LLM, "--model", MODEL, "--binary", f"{SPLASH_K1}/build/splash",
        "--port",
        str(UPSTREAM_PORT), "--idle-release", "off"
    ]
    trainer_cmd = [
        PY, "-u", "-m", "tinytune.llm.trainer", LLM_TRAIN_MODEL,
        LLM_TRAIN_DATA,
        str(trainer_dir), "--seconds", "3000", "--warm-steps", "1", "--base",
        "int8", "--fused", "--batch",
        str(args.train_batch)
    ]
    rng = random.Random(args.seed)
    offsets = [
        k * args.period + rng.uniform(0, args.jitter)
        for k in range(args.requests)
    ]
    log(out,
        "start",
        arm=args.arm,
        server=server_cmd,
        trainer=trainer_cmd if arm else None,
        offsets=offsets,
        args=vars(args))
    gpustat = subprocess.Popen(
        [GPUSTAT, "--interval", "0.25", "--seconds", "1500", "--header"],
        stdout=open(out / "gpustat.txt", "w", encoding="utf-8"),
        stderr=subprocess.DEVNULL)
    server = trainer = proxy = None
    try:
        server = subprocess.Popen(server_cmd,
                                  cwd=SPLASH_K1,
                                  stdout=open(out / "server.log",
                                              "w",
                                              encoding="utf-8"),
                                  stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONPATH=SPLASH_K1))
        log(out, "pid", role="splash", pid=server.pid)
        wait_url(f"http://127.0.0.1:{UPSTREAM_PORT}/ready", server, 600)
        context = Path(CONTEXT).read_text(encoding="utf-8")[:args.ctx_chars]
        warm = chat(UPSTREAM_PORT, [{
            "role": "user",
            "content": "[warm]\n" + context[:2000] + "\n\nSay hi."
        }], 16, time.time())
        log(out, "warm", ttft_s=warm["ttft_s"], total_s=warm["total_s"])
        port = UPSTREAM_PORT
        t_solo = None
        if arm:
            (trainer_dir / "CONTROL").write_text(
                json.dumps({
                    "mode": arm["mode"],
                    "arm": args.arm,
                    "tier": "big"
                }))
            trainer = subprocess.Popen(trainer_cmd,
                                       cwd=args.tt,
                                       stdout=open(trainer_dir / "trainer.log",
                                                   "w",
                                                   encoding="utf-8"),
                                       stderr=subprocess.STDOUT,
                                       env=env)
            log(out, "pid", role="trainer", pid=trainer.pid)
            while not (trainer_dir / "TRAIN_READY").exists():
                assert trainer.poll() is None, "trainer exited before ready"
                time.sleep(0.05)
            # Let the big tier switch and a few steps settle, then time the
            # training-alone reference window in the same process.
            time.sleep(8.0)
            t_solo = time.time()
            time.sleep(args.solo_s)
            log(out, "solo_end", s=time.time() - t_solo)
            if arm["ack"] is not None:
                # Imported late: the trainer, not this driver, needs MLX.
                from tinytune.sched import YieldProxy  # pylint: disable=import-outside-toplevel
                proxy = YieldProxy(f"127.0.0.1:{UPSTREAM_PORT}",
                                   trainer_dir,
                                   port=PROXY_PORT,
                                   ack_timeout=arm["ack"],
                                   release="done")
                threading.Thread(target=proxy.serve_forever,
                                 daemon=True).start()
                wait_url(f"http://127.0.0.1:{PROXY_PORT}/v1/models", None, 60)
                port = PROXY_PORT
        messages = [{"role": "system", "content": SYSTEM}]
        turns = []
        t_p0 = time.time()
        log(out, "phase_begin")
        for k, offset in enumerate(offsets):
            delay = t_p0 + offset - time.time()
            if delay > 0:
                time.sleep(delay)
            question = QUESTIONS[k % len(QUESTIONS)]
            content = (context + "\n\n" + question) if k == 0 else question
            messages.append({"role": "user", "content": content})
            record = chat(port, messages, args.max_tokens, t_p0)
            record.update(k=k, question=question, offset=offset)
            messages.append({"role": "assistant", "content": record["text"]})
            turns.append(record)
            log(out,
                "turn",
                k=k,
                ttft_s=record["ttft_s"],
                decode_tok_s=record["decode_tok_s"],
                total_s=record["total_s"],
                cached_tokens=record["cached_tokens"],
                prompt_tokens=record["prompt_tokens"])
        t_p1 = max(time.time(), t_p0 + args.requests * args.period)
        delay = t_p1 - time.time()
        if delay > 0:
            time.sleep(delay)
        log(out, "phase_end", s=t_p1 - t_p0)
        summary = {
            "arm": args.arm,
            "phase_s": t_p1 - t_p0,
            "ttft_s": [t["ttft_s"] for t in turns],
            "decode_tok_s": [t["decode_tok_s"] for t in turns],
            "total_s": [t["total_s"] for t in turns],
            "ttft_median_s": statistics.median(t["ttft_s"] for t in turns),
            "ttft_hot_median_s": statistics.median(t["ttft_s"]
                                                   for t in turns[1:]),
            "decode_median_tok_s": statistics.median(
                t["decode_tok_s"] for t in turns if t["decode_tok_s"]),
        }
        if arm:
            log_path = trainer_dir / "trainer.jsonl"
            solo_steps, _ = steps_in(log_path, t_solo, t_solo + args.solo_s)
            phase_steps, aborts = steps_in(log_path, t_p0, t_p1)
            solo_rate = len(solo_steps) / args.solo_s
            phase_rate = len(phase_steps) / (t_p1 - t_p0)
            summary.update(
                solo_steps=len(solo_steps),
                solo_step_median_s=statistics.median(
                    s["s"] for s in solo_steps) if solo_steps else None,
                phase_steps=len(phase_steps),
                aborts=len(aborts),
                aborted_s=sum(a["lost_s"] for a in aborts),
                train_rel=phase_rate / solo_rate if solo_rate else None,
                # Steps of the phase over the solo median: the same ratio
                # without the window-edge rounding of the step counts.
                train_rel_median=(len(phase_steps) * statistics.median(
                    s["s"] for s in solo_steps) / (t_p1 - t_p0)
                                  if solo_steps else None),
            )
        (out / "requests.json").write_text(
            json.dumps({
                "arm": args.arm,
                "t_p0": t_p0,
                "phase_s": t_p1 - t_p0,
                "turns": turns
            },
                       indent=1))
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
    finally:
        if proxy is not None:
            proxy.close()
        if trainer is not None and trainer.poll() is None:
            (trainer_dir / "STOP").write_text("1")
            try:
                trainer.wait(timeout=60)
            except subprocess.TimeoutExpired:
                trainer.kill()
                trainer.wait()
        if server is not None and server.poll() is None:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        gpustat.terminate()
        log(out, "end")


if __name__ == "__main__":
    main()
