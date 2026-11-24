"""Preemption micro-benchmark: LLM requests inside a 512^2 LoRA training run.

One process (and one queue item) runs a whole campaign: the LLM server starts
once, the trainer starts once, and the driver switches the trainer's yield
policy between arms through the ``MODE``/``ARM`` files:

* ``solo``    -- LLM only, before and after the training phase (drift check).
* ``bare``    -- stock step, no yielding (``none``).
* ``ours``    -- yield at every block (``block``) behind the request proxy.
* ``step``    -- ``N1'``: yield only after a whole optimizer step (``step``).
* ``suspend`` -- ``N2``: SIGSTOP the trainer while the answer is generated.

Each arm sends a cold request (fresh prefix) and a hot follow-up in the same
conversation, both arriving ``position`` x (median step) after a step boundary.
Times go to ``<run_dir>/switch.jsonl``; the trainer writes
``<run_dir>/trainer/trainer.jsonl``; ``analyze_preempt.py`` prints the tables.

External processes are command templates with ``{...}`` placeholders:

* ``--upstream-cmd``: ``{port}``, ``{run_dir}``; must answer ``GET /ready``.
* ``--trainer-cmd``: ``{config}``, ``{run_dir}``, ``{seconds}``,
  ``{warm_steps}``, ``{stash_dir}``; must write ``TRAIN_READY`` in its run dir
  and append JSON events to ``trainer.jsonl`` (``kind`` = setup / solo_step /
  step / yield / done, ``step`` events carry ``wall``, ``s``, ``mode``,
  ``arm``). ``tinytune/sched/trainer.py`` implements this contract.
"""
# benchmark/ is ignored by .pylintrc, but format.sh lints it explicitly.
# pylint: disable=line-too-long,consider-using-with,use-dict-literal
# pylint: disable=missing-class-docstring,too-many-positional-arguments
import argparse
import http.client
import json
import os
import shlex
import signal
import statistics
import subprocess
import threading
import time
from pathlib import Path

from tinytune.sched import Suspend, YieldProxy

ARMS = ("bare", "ours", "step", "suspend")
TRAINER_MODE = {
    "bare": "none",
    "ours": "block",
    "step": "step",
    "suspend": "none"
}
ACK_TIMEOUT = {"ours": 1.0, "step": 20.0}


def log_event(path, kind, **fields):
    with open(path, "a", buffering=1) as f:
        f.write(json.dumps(dict(kind=kind, wall=time.time(), **fields)) + "\n")


class Runner:

    def __init__(self, args):
        self.args = args
        self.run_dir = Path(args.run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trainer_dir = self.run_dir / "trainer"
        self.events = self.run_dir / "switch.jsonl"
        self.upstream = None
        self.proxy = None
        self.trainer = None
        self.current_arm = ""
        self.windows = []

    def event(self, kind, **fields):
        log_event(self.events, kind, **fields)

    def command(self, template, **values):
        return shlex.split(template.format(**values))

    def env(self):
        out = {}
        for item in self.args.env:
            key, value = item.split("=", 1)
            out[key] = value
        return out

    def start_upstream(self):
        self.upstream = subprocess.Popen(
            self.command(self.args.upstream_cmd,
                         port=self.args.upstream_port,
                         run_dir=self.run_dir),
            cwd=self.args.upstream_cwd,
            stdout=open(self.run_dir / "server.log", "ab"),
            stderr=subprocess.STDOUT,
            env=dict(os.environ, **self.env()))
        self.event("upstream_ready", s=wait_http(self.args.upstream_port))

    def start_trainer(self):
        self.trainer_dir.mkdir(exist_ok=True)
        for name in ("REQ_FLAG", "REQ_FLAG.ack", "CONTROL", "TRAIN_READY",
                     "STOP"):
            (self.trainer_dir / name).unlink(missing_ok=True)
        self.set_control("none", "")
        start = time.time()
        self.trainer = subprocess.Popen(
            self.command(self.args.trainer_cmd,
                         config=self.args.trainer_config,
                         run_dir=self.trainer_dir,
                         seconds=self.args.trainer_seconds,
                         warm_steps=self.args.warm_steps,
                         stash_dir=self.args.stash_dir),
            cwd=self.args.trainer_cwd,
            stdout=open(self.trainer_dir / "trainer.log", "ab"),
            stderr=subprocess.STDOUT,
            env=dict(os.environ, **self.env()))
        while not (self.trainer_dir / "TRAIN_READY").exists():
            if self.trainer.poll() is not None:
                raise SystemExit(
                    f"trainer exited with {self.trainer.returncode}")
            time.sleep(0.05)
        self.event("trainer_ready", s=time.time() - start)

    def stop_trainer(self):
        if self.trainer is None:
            return
        (self.trainer_dir / "STOP").write_text("1")
        try:
            self.trainer.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.trainer.kill()
            self.trainer.wait()

    def set_control(self, mode, arm):
        tmp = self.trainer_dir / "CONTROL.tmp"
        tmp.write_text(json.dumps({"mode": mode, "arm": arm}))
        tmp.replace(self.trainer_dir / "CONTROL")
        self.current_arm = arm

    def steps(self, mode=None, arm=None):
        path = self.trainer_dir / "trainer.jsonl"
        if not path.exists():
            return []
        with open(path) as f:
            steps = [json.loads(line) for line in f if '"kind": "step"' in line]
        for step in steps:
            step.setdefault("start", step["wall"] - step["s"])
        if mode is not None:
            steps = [step for step in steps if step.get("mode") == mode]
        if arm is not None:
            steps = [step for step in steps if step.get("arm") == arm]
        return steps

    def wait_steps(self, count):
        """Wait for `count` completed steps of the current arm and mode."""
        mode = TRAINER_MODE[self.current_arm]
        arm = self.current_arm
        target = len(self.steps(mode=mode, arm=arm)) + count
        while len(self.steps(mode=mode, arm=arm)) < target:
            if self.trainer.poll() is not None:
                raise SystemExit("trainer died")
            time.sleep(0.02)

    def median_step(self):
        """Median of recent request-free steps of the current arm and mode."""
        mode = TRAINER_MODE[self.current_arm]
        steps = self.steps(mode=mode, arm=self.current_arm)
        clean = [
            step["s"]
            for step in steps
            if not any(a - 0.05 <= step["wall"] and step["start"] <= b + 0.05
                       for a, b in self.windows)
        ]
        if clean:
            return statistics.median(clean[-10:])
        return statistics.median([step["s"] for step in steps[-10:]
                                 ]) if steps else 0.0

    def request(self, port, arm, tag, context, question, meta):
        body = {
            "model": self.args.model,
            "messages": [{
                "role":
                    "system",
                "content":
                    "You are a coding agent supervising a LoRA training job on this Mac."
            }, {
                "role": "user",
                "content": context + "\n\n" + question
            }],
            "max_tokens": self.args.max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {
                "include_usage": True
            },
            "chat_template_kwargs": {
                "enable_thinking": False
            },
        }
        t0 = time.time()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        conn.request("POST",
                     "/v1/chat/completions",
                     body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        first = None
        usage = None
        buf = b""
        while True:
            chunk = response.read1(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                try:
                    data = json.loads(line[5:])
                except json.JSONDecodeError:
                    continue
                usage = data.get("usage") or usage
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if first is None and (delta.get("content") or
                                          delta.get("reasoning_content")):
                        first = time.time()
        done = time.time()
        conn.close()
        tokens = (usage or {}).get("completion_tokens")
        record = dict(
            http=response.status,
            ttft_s=(first - t0) if first else None,
            total_s=done - t0,
            completion_tokens=tokens,
            decode_tok_s=(tokens - 1) /
            (done - first) if tokens and first and done > first else None,
            prompt_tokens=(usage or {}).get("prompt_tokens"),
            cached_tokens=((usage or {}).get("prompt_tokens_details") or
                           {}).get("cached_tokens"),
            t0=t0,
            t_done=done,
            arm=arm,
            **meta)
        self.event("request", tag=tag, **record)
        self.windows.append((t0, done))
        return record

    def solo_phase(self, where):
        self.event("arm_begin", arm="solo", phase=where)
        for rep in range(self.args.reps):
            prefix = f"[solo {where} conv {rep} {time.time()}]\n" + self.context
            for tag, question in COLD_HOT:
                time.sleep(self.args.solo_idle)
                self.request(self.args.upstream_port, "solo", tag, prefix,
                             question, dict(rep=rep, pos=None))
        self.event("arm_end", arm="solo", phase=where)

    def run_arm(self, arm):
        mode = TRAINER_MODE[arm]
        self.set_control(mode, arm)
        if self.args.arm_idle:
            time.sleep(self.args.arm_idle)
        self.event("arm_begin", arm=arm, mode=mode)
        port = self.args.upstream_port
        if arm in ACK_TIMEOUT:
            self.proxy = YieldProxy(f"127.0.0.1:{self.args.upstream_port}",
                                    self.trainer_dir,
                                    port=self.args.proxy_port,
                                    ack_timeout=ACK_TIMEOUT[arm],
                                    release="done")
            threading.Thread(target=self.proxy.serve_forever,
                             daemon=True).start()
            wait_http(self.args.proxy_port, path="/v1/models")
            port = self.args.proxy_port
        for rep in range(self.args.reps):
            for position in self.args.positions:
                prefix = f"[{arm} conv {rep} pos {position} {time.time()}]\n" + self.context
                for tag, question in COLD_HOT:
                    self.wait_steps(self.args.wait_steps)
                    base = self.median_step()
                    last = self.steps(mode=mode, arm=arm)[-1]["wall"]
                    delay = position * base - (time.time() - last)
                    if delay > 0:
                        time.sleep(delay)
                    meta = dict(rep=rep,
                                pos=position,
                                base_s=base,
                                since_step_end=time.time() - last)
                    self.event("arrive", arm=arm, tag=tag, **meta)
                    if arm == "suspend":
                        with Suspend(self.trainer.pid) as suspend:
                            self.event("sigstop", arm=arm, pid=self.trainer.pid)
                            self.request(port, arm, tag, prefix, question, meta)
                        self.event("sigcont",
                                   arm=arm,
                                   pid=self.trainer.pid,
                                   stopped_s=suspend.stopped_s)
                    else:
                        self.request(port, arm, tag, prefix, question, meta)
        if self.proxy is not None:
            self.proxy.close()
            self.proxy = None
        self.event("arm_end", arm=arm, mode=mode)

    def run(self):
        self.context = Path(self.args.context).read_text()[:self.args.ctx_chars]
        solo = self.args.solo
        arms = self.args.arms.split(",") if self.args.arms else []
        self.start_upstream()
        self.request(self.args.upstream_port, "warm", "warm",
                     "[warm]\n" + self.context[:2000], "Say hi.", {})
        # The warm request loads the model before any timing.
        if solo in ("start", "both"):
            self.solo_phase("start")
        if arms:
            self.start_trainer()
            for arm in arms:
                self.run_arm(arm)
            self.stop_trainer()
        if solo in ("end", "both"):
            self.solo_phase("end")

    def close(self):
        if self.proxy is not None:
            self.proxy.close()
            self.proxy = None
        for process in (self.trainer, self.upstream):
            if process is None:
                continue
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        self.event("end")


COLD_HOT = (("cold", "How is the training going?"),
            ("hot", "And how long until the next checkpoint?"))


def wait_http(port, path="/ready", timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", path)
            response = conn.getresponse()
            response.read()
            conn.close()
            if response.status == 200:
                return time.time() - t0
        except OSError:
            pass
        time.sleep(0.2)
    raise SystemExit(f"port {port}{path} not ready")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--run-dir", required=True)
    run.add_argument(
        "--arms",
        default="bare,ours,step,suspend",
        help="comma list of bare,ours,step,suspend; empty = solo only")
    run.add_argument("--solo",
                     choices=("none", "start", "end", "both"),
                     default="both")
    run.add_argument("--reps", type=int, default=3)
    run.add_argument("--positions",
                     nargs="+",
                     type=float,
                     default=[0.1, 0.4, 0.7, 0.95])
    run.add_argument("--wait-steps", type=int, default=2)
    run.add_argument("--arm-idle", type=float, default=30.0)
    run.add_argument("--solo-idle", type=float, default=5.0)
    run.add_argument("--upstream-cmd", required=True)
    run.add_argument("--upstream-cwd", default=".")
    run.add_argument("--upstream-port", type=int, default=8141)
    run.add_argument("--proxy-port", type=int, default=8150)
    run.add_argument("--trainer-cmd", default="")
    run.add_argument("--trainer-cwd", default=".")
    run.add_argument("--trainer-config", default="")
    run.add_argument("--trainer-seconds", type=int, default=500)
    run.add_argument("--warm-steps", type=int, default=1)
    run.add_argument("--stash-dir", default="")
    run.add_argument("--model", default="mlx-community/Qwen3.8-27B-4bit")
    run.add_argument("--context", required=True)
    run.add_argument("--ctx-chars", type=int, default=14400)
    run.add_argument("--max-tokens", type=int, default=96)
    run.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    if args.cmd == "run":
        if args.arms and not args.trainer_cmd:
            ap.error("--trainer-cmd is required when --arms is not empty")
        runner = Runner(args)
        try:
            runner.run()
        finally:
            runner.close()


if __name__ == "__main__":
    main()
