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
from tinytune.sched.memory import phys_footprint

ARMS = ("bare", "ours", "step", "suspend", "release_all", "restart")
TRAINER_MODE = {
    "bare": "none",
    "ours": "block",
    "step": "step",
    "suspend": "none",
    "release_all": "release_all",
    "restart": "none"
}
ACK_TIMEOUT = {"ours": 1.0, "step": 20.0, "release_all": 20.0}


def log_event(path, kind, **fields):
    with open(path, "a", buffering=1) as f:
        f.write(json.dumps(dict(kind=kind, wall=time.time(), **fields)) + "\n")


class BudgetSampler(threading.Thread):
    """Sum the footprints of the live processes against the 24 GB budget."""

    def __init__(self, processes, path, limit_gib, interval):
        super().__init__(daemon=True)
        self.processes = processes
        self.path = path
        self.limit = limit_gib
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = 0
        self.over = 0
        self.max_gib = 0.0

    @staticmethod
    def _parent_map():
        out = subprocess.run(["ps", "-axo", "pid=,ppid="],
                             capture_output=True,
                             text=True,
                             check=True).stdout
        pairs = [line.split() for line in out.splitlines() if line.strip()]
        return {int(pid): int(ppid) for pid, ppid in pairs}

    @staticmethod
    def _tree(root, parent_map):
        children = {}
        for pid, ppid in parent_map.items():
            children.setdefault(ppid, []).append(pid)
        stack, tree = [root], []
        while stack:
            pid = stack.pop()
            tree.append(pid)
            stack.extend(children.get(pid, []))
        return tree

    def run(self):
        t0 = time.time()
        with open(self.path, "a", buffering=1) as log:
            while not self.stop_event.wait(self.interval):
                parent_map = self._parent_map()
                trees = {}
                feet = {}
                for process in self.processes():
                    if process is None or process.poll() is not None:
                        continue
                    pids = self._tree(process.pid, parent_map)
                    for pid in pids:
                        try:
                            feet[pid] = phys_footprint(pid) / 2**30
                        except (OSError, ValueError):
                            continue
                    trees[str(process.pid)] = sum(
                        feet.get(pid, 0.0) for pid in pids)
                total = sum(feet.values())
                self.samples += 1
                self.max_gib = max(self.max_gib, total)
                over = total > self.limit
                self.over += int(over)
                log.write(
                    json.dumps({
                        "wall": time.time(),
                        "since_start_s": time.time() - t0,
                        "total_gib": total,
                        "over": over,
                        "trees_gib": trees,
                        "footprints_gib": {
                            str(p): b for p, b in feet.items()
                        }
                    }) + "\n")
        summary = {
            "samples": self.samples,
            "over": self.over,
            "limit_gib": self.limit,
            "max_gib": self.max_gib
        }
        (Path(self.path).parent / "budget_summary.json").write_text(
            json.dumps(summary, indent=1))
        print(json.dumps(summary))

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)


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
        self.budget = None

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

    def upstream_footprint(self):
        """Bytes of the upstream's process tree (pids that exited count 0)."""
        tree = BudgetSampler._tree  # pylint: disable=protected-access
        pids = tree(self.upstream.pid, BudgetSampler._parent_map())  # pylint: disable=protected-access
        total = 0
        for pid in pids:
            try:
                total += phys_footprint(pid)
            except AssertionError:
                continue
        return total

    def release_upstream(self, why):
        conn = http.client.HTTPConnection("127.0.0.1",
                                          self.args.upstream_port,
                                          timeout=120)
        started = time.time()
        conn.request("POST",
                     "/v1/memory/release",
                     body=b"{}",
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        conn.close()
        self.event("upstream_release",
                   why=why,
                   s=time.time() - started,
                   http=response.status)

    def start_trainer(self, resume=False):
        self.trainer_dir.mkdir(exist_ok=True)
        for name in ("REQ_FLAG", "REQ_FLAG.ack", "CONTROL", "TRAIN_READY",
                     "STOP"):
            (self.trainer_dir / name).unlink(missing_ok=True)
        self.set_control(TRAINER_MODE.get(self.current_arm, "none"),
                         self.current_arm)
        start = time.time()
        self.trainer = subprocess.Popen(self.command(
            self.args.trainer_cmd,
            config=self.args.trainer_config,
            run_dir=self.trainer_dir,
            seconds=self.args.trainer_seconds,
            warm_steps=0 if resume else self.args.warm_steps,
            stash_dir=self.args.stash_dir,
            stash_arg=("--stash-dir " + shlex.quote(self.args.stash_dir)
                       if self.args.stash_dir else ""),
            checkpoint_every=self.args.checkpoint_every,
            resume="--resume" if resume else ""),
                                        cwd=self.args.trainer_cwd,
                                        stdout=open(
                                            self.trainer_dir / "trainer.log",
                                            "ab"),
                                        stderr=subprocess.STDOUT,
                                        env=dict(os.environ, **self.env()))
        while not (self.trainer_dir / "TRAIN_READY").exists():
            if self.trainer.poll() is not None:
                raise SystemExit(
                    f"trainer exited with {self.trainer.returncode}")
            time.sleep(0.05)
        self.event("trainer_ready", s=time.time() - start)

    def kill_trainer(self):
        if self.trainer is not None and self.trainer.poll() is None:
            self.trainer.kill()
            self.trainer.wait()

    def lost_work(self, base):
        """Steps since the last checkpoint, from the trainer's own events."""
        path = self.trainer_dir / "trainer.jsonl"
        if not path.exists():
            return 0, 0.0
        steps, checkpoints = [], []
        with open(path) as log:
            for line in log:
                event = json.loads(line)
                if event["kind"] == "step":
                    steps.append(event["k"])
                elif event["kind"] == "checkpoint":
                    checkpoints.append(event["step"])
        if not steps:
            return 0, 0.0
        done = max(steps) + 1
        saved = max(checkpoints) if checkpoints else 0
        lost = max(0, done - saved)
        return lost, lost * (base or 0.0)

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

    def request(self, port, arm, tag, context, question, meta, messages=None):
        """One streamed chat request; ``messages`` replaces the default
        system + context + question conversation. Returns the record with
        the answer's ``text``."""
        body = {
            "model": self.args.model,
            "messages": messages or [{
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
        text = []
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
                    text.append(delta.get("content") or "")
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
        return dict(record, text="".join(text))

    def solo_phase(self, where):
        self.event("arm_begin", arm="solo", phase=where)
        for rep in range(self.args.reps):
            prefix = f"[solo {where} conv {rep} {time.time()}]\n" + self.context
            for tag, question in self.questions:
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
            self.proxy = YieldProxy(
                f"127.0.0.1:{self.args.upstream_port}",
                self.trainer_dir,
                port=self.args.proxy_port,
                ack_timeout=ACK_TIMEOUT[arm],
                release="done",
                release_upstream_after=self.args.llm_release_after,
                upstream_footprint=(self.upstream_footprint
                                    if self.args.release_settle_gib else None),
                release_drop=int(self.args.release_settle_gib * 2**30),
                on_release=lambda **fields: self.event(
                    "release_settle", arm=arm, **fields))
            threading.Thread(target=self.proxy.serve_forever,
                             daemon=True).start()
            wait_http(self.args.proxy_port, path="/v1/models")
            port = self.args.proxy_port
        for rep in range(self.args.reps):
            for position in self.args.positions:
                prefix = f"[{arm} conv {rep} pos {position} {time.time()}]\n" + self.context
                for tag, question in self.questions:
                    wait = self.args.wait_steps
                    if arm == "restart":
                        wait = max(wait, self.args.checkpoint_every or 1)
                    self.wait_steps(wait)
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
                    if arm == "restart":
                        lost_steps, lost_s = self.lost_work(base)
                        started = time.time()
                        self.kill_trainer()
                        kill_s = time.time() - started
                        record = self.request(self.args.upstream_port, arm, tag,
                                              prefix, question, meta)
                        if self.args.llm_release_after:
                            self.release_upstream("after_answer")
                        started = time.time()
                        self.start_trainer(resume=True)
                        relaunch_s = time.time() - started
                        self.event("restart",
                                   arm=arm,
                                   kill_s=kill_s,
                                   answer_s=record["total_s"],
                                   relaunch_s=relaunch_s,
                                   total_s=time.time() - started + kill_s +
                                   record["total_s"],
                                   lost_steps=lost_steps,
                                   lost_s=lost_s)
                    elif arm == "suspend":
                        with Suspend(self.trainer.pid) as suspend:
                            self.event("sigstop", arm=arm, pid=self.trainer.pid)
                            self.request(port, arm, tag, prefix, question, meta)
                        self.event("sigcont",
                                   arm=arm,
                                   pid=self.trainer.pid,
                                   stopped_s=suspend.stopped_s)
                        if self.args.llm_release_after:
                            self.release_upstream("after_answer")
                    else:
                        self.request(port, arm, tag, prefix, question, meta)
        if self.proxy is not None:
            self.proxy.close()
            self.proxy = None
        self.event("arm_end", arm=arm, mode=mode)

    def run(self):
        self.context = Path(self.args.context).read_text()[:self.args.ctx_chars]
        self.questions = COLD_HOT[:1] if self.args.cold_only else COLD_HOT
        solo = self.args.solo
        arms = self.args.arms.split(",") if self.args.arms else []
        self.start_upstream()
        self.budget = BudgetSampler(lambda: [self.upstream, self.trainer],
                                    self.run_dir / "budget.jsonl",
                                    self.args.budget_gib,
                                    self.args.budget_interval)
        self.budget.start()
        self.request(self.args.upstream_port, "warm", "warm",
                     "[warm]\n" + self.context[:2000], "Say hi.", {})
        # The warm request loads the model before any timing.
        if self.args.release_upstream_at_start:
            self.release_upstream("idle_before_arms")
        if solo in ("start", "both"):
            self.solo_phase("start")
            if self.args.release_upstream_at_start:
                self.release_upstream("after_solo")
        if arms:
            self.start_trainer()
            for arm in arms:
                self.run_arm(arm)
            self.stop_trainer()
        if solo in ("end", "both"):
            self.solo_phase("end")

    def close(self):
        if self.budget is not None:
            self.budget.stop()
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
    run.add_argument("--llm-release-after", action="store_true")
    run.add_argument("--release-upstream-at-start", action="store_true")
    run.add_argument("--cold-only", action="store_true")
    run.add_argument("--checkpoint-every", type=int, default=0)
    run.add_argument("--budget-gib", type=float, default=22.35)
    run.add_argument("--budget-interval", type=float, default=0.25)
    run.add_argument(
        "--release-settle-gib",
        type=float,
        default=0.0,
        help="resume the trainer only once the upstream's footprint fell "
        "this much after its release (0: at once)")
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
