"""Elastic memory under the 24 GB budget: trainer tiers and the typing signal.

One run starts the LLM server (released while idle) and the trainer once, then
runs one experiment (#6, M5 lead 11:5x):

* ``tiers`` (P1): segments of ``--seg-steps`` steps in the order of
  ``--plan`` (e.g. ``small,big``). ``small`` is g3: the segmented step with
  the server released to keep 8.5 GiB. ``big`` releases the server to keep 0
  and trains the stock graph without checkpointing. Going big shrinks the
  server first; going small holds the trainer (a big step is dropped), lets
  the server restore and releases it to keep 8.5 GiB, then lets go.
* ``signal`` (P2): one cold request per cell of ``--cells``. ``g3``: small
  tier, keep 8.5, the request arrives unannounced. ``L<s>``: big tier, keep 0;
  the signal reaches the proxy (``POST /tinytune/signal``) and the request
  ``s`` seconds later, ``L0`` is the request alone. The signal (or the
  request) arrives ``--position`` x (median step) after a step ends.
* ``agent`` (P3): one agent round (``--tools`` from ``sample_tool_rounds.py``)
  per strategy of ``--strategies``, big tier, keep 0. ``every`` releases the
  server after every answer; ``linger`` keeps it ``--linger-s`` after an
  answer, so only longer tool calls release it; ``resident`` keeps it for the
  whole round. The trainer is held while the server is resident (both do not
  fit in 24 GB), so the strategies trade restores against training time.
* ``typing`` (misfire path): per cell of ``--cells`` key presses every
  ``--key-interval`` s for ``--type-s`` s (each a signal), then ``send`` (the
  request), ``cancel`` (the box cleared) or ``idle`` (no more keys: the hold
  expires ``--misfire-s`` after the last key). Big tier, keep 0.

Events: ``switch.jsonl`` (segments, signals, requests), ``trainer/proxy.jsonl``
(flag, ack, restore, release), ``trainer/trainer.jsonl`` (steps with their
tier, tier switches, dropped steps, yields), ``budget.jsonl`` (both process
trees every 0.25 s). ``summarize_elastic.py`` reads them.
"""
# pylint: disable=line-too-long,consider-using-with,use-dict-literal
import argparse
import http.client
import json
import statistics
import threading
import time

from bench_preempt import COLD_HOT, BudgetSampler, Runner, wait_http
from tinytune.sched import YieldGate, YieldProxy
from tinytune.sched.memory import wait_released
from tinytune.sched.proxy import CANCEL_PATH, SIGNAL_PATH

GIB = 2**30


class ElasticRunner(Runner):
    """``bench_preempt.Runner`` with a trainer tier and keep-sized releases."""

    def __init__(self, args):
        super().__init__(args)
        self.tier = "small"
        self.current_arm = "ours"
        self.keep = {"small": args.keep_bytes, "big": 0}

    def set_control(self, mode, arm, tier=None):
        self.tier = tier or self.tier
        tmp = self.trainer_dir / "CONTROL.tmp"
        tmp.write_text(json.dumps({"mode": mode, "arm": arm, "tier": self.tier}))
        tmp.replace(self.trainer_dir / "CONTROL")
        self.current_arm = arm

    def post(self, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.args.upstream_port, timeout=120)
        conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        conn.close()
        return response.status

    def release_to(self, keep, why):
        """Release the server to ``keep`` bytes and wait for its footprint."""
        before = self.upstream_footprint()
        started = time.time()
        while (status := self.post("/v1/memory/release", {"keep_bytes": keep})) == 409:
            assert time.time() - started < 30, "server refuses the release"
            time.sleep(0.05)
        assert status == 200, f"release answered {status}"
        # The server keeps ~1-2 GiB beside its kept weights; wait for the rest.
        drop = max(0, before - keep - 3 * GIB)
        settle = wait_released(self.upstream_footprint, before, min_drop=drop, timeout=3.0, poll=0.05)
        self.event("upstream_release", why=why, keep_bytes=keep, s=time.time() - started, settle_s=settle,
                   before_gib=before / GIB, after_gib=self.upstream_footprint() / GIB)

    def restore_upstream(self, why):
        """One-token request; the server restores its weights to answer it."""
        started = time.time()
        status = self.post("/v1/chat/completions", {
            "model": self.args.model,
            "messages": [{"role": "user", "content": "."}],
            "max_tokens": 1,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        self.event("upstream_restore", why=why, s=time.time() - started, http=status)

    def tier_steps(self, tier):
        return [s for s in self.steps(mode="block", arm="ours") if s.get("tier", "small") == tier]

    def wait_tier_steps(self, tier, count):
        target = len(self.tier_steps(tier)) + count
        while len(self.tier_steps(tier)) < target:
            if self.trainer.poll() is not None:
                raise SystemExit("trainer died")
            time.sleep(0.02)
        return self.tier_steps(tier)

    def go(self, tier, first):
        """Move server and trainer to ``tier``; shrink before anything grows."""
        self.event("switch_begin", tier=tier)
        if tier == "big":
            self.release_to(0, "to_big")
            if not first:
                self.set_control("block", "ours", "big")
        elif not first:
            gate = YieldGate(self.trainer_dir)
            self.set_control("block", "ours", "small")
            gate.raise_flag()
            waited = gate.wait_ack(10.0)
            assert waited is not None, "trainer did not yield"
            self.event("switch_held", ack_s=waited)
            self.restore_upstream("to_small")
            self.release_to(self.keep["small"], "to_small")
            gate.clear_flag()
        else:
            self.release_to(self.keep["small"], "to_small")
        self.event("switch_end", tier=tier)

    def run_tiers(self):
        plan = self.args.plan.split(",")
        self.go(plan[0], first=True)
        self.tier = plan[0]
        self.start_trainer()
        for i, tier in enumerate(plan):
            if i:
                self.go(tier, first=False)
            self.event("seg_begin", seg=i, tier=tier)
            steps = self.wait_tier_steps(tier, self.args.seg_steps)
            self.event("seg_end", seg=i, tier=tier, first_step_k=steps[-self.args.seg_steps]["k"], last_step_k=steps[-1]["k"])

    def ack_after(self, gate, since):
        """Wall time of the first ack written after ``since``."""
        while True:
            try:
                acked = float(gate.ack_path.read_text())
                if acked >= since:
                    return acked
            except (FileNotFoundError, ValueError):
                pass
            time.sleep(0.002)

    def start_proxy(self):
        self.proxy = YieldProxy(
            f"127.0.0.1:{self.args.upstream_port}", self.trainer_dir, port=self.args.proxy_port, ack_timeout=1.0,
            release="done", release_upstream_after=True, upstream_footprint=self.upstream_footprint,
            release_drop=int(self.args.release_settle_gib * GIB), release_keep_bytes=0, misfire_s=self.args.misfire_s,
            restore_model=self.args.model, cancel_restore=self.args.cancel_restore,
            on_release=lambda **fields: self.event("release_settle", **fields))
        threading.Thread(target=self.proxy.serve_forever, daemon=True).start()
        wait_http(self.args.proxy_port, path="/v1/models")

    def run_agent(self):
        """Each strategy replays the same agent round: a cold first turn, then
        one hot turn after each tool call of ``--tools`` (seconds)."""
        tools = [float(s) for s in self.args.tools.split(",")]
        linger = {"every": 0.0, "linger": self.args.linger_s, "resident": 1e9}
        self.go("big", first=True)
        self.tier = "big"
        self.start_trainer()
        self.start_proxy()
        gate = YieldGate(self.trainer_dir)
        for strategy in self.args.strategies.split(","):
            self.proxy.linger_s = linger[strategy]
            self.wait_tier_steps("big", self.args.wait_steps)
            begin = time.time()
            self.event("round_begin", strategy=strategy, linger_s=linger[strategy], tools_s=tools)
            messages = [
                {"role": "system", "content": "You are a coding agent supervising a LoRA training job on this Mac."},
                {"role": "user", "content": f"[{strategy} round {begin}]\n" + self.context + "\n\nHow is the training going?"},
            ]
            for turn in range(len(tools) + 1):
                meta = dict(strategy=strategy, turn=turn, tool_before_s=tools[turn - 1] if turn else None)
                record = self.request(self.args.proxy_port, "agent", "cold" if turn == 0 else "hot", "", "", meta, messages=messages)
                if turn == len(tools):
                    break
                messages = messages + [{"role": "assistant", "content": record["text"]},
                                       {"role": "user", "content": f"[tool output {turn}] ok. Next step?"}]
                time.sleep(tools[turn])
            answered = time.time()
            # The round is over: a lingering (or resident) server goes now.
            self.proxy.cancel()
            while gate.flagged():
                time.sleep(0.01)
            self.event("round_end", strategy=strategy, answered_s=answered - begin, s=time.time() - begin)
        self.proxy.close()
        self.proxy = None

    def post_proxy(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.args.proxy_port, timeout=10)
        conn.request("POST", path, body=b"")
        conn.getresponse().read()
        conn.close()

    def type_keys(self):
        """One signal per key press for ``--type-s`` seconds; returns the count."""
        end = time.time() + self.args.type_s
        count = 0
        while True:
            self.post_proxy(SIGNAL_PATH)
            count += 1
            if time.time() + self.args.key_interval > end:
                return count
            time.sleep(self.args.key_interval)

    def run_typing(self):
        cells = self.args.cells.split(",")
        assert set(cells) <= {"send", "cancel", "idle"}, cells
        self.go("big", first=True)
        self.tier = "big"
        self.start_trainer()
        self.start_proxy()
        gate = YieldGate(self.trainer_dir)
        tag, question = COLD_HOT[0]
        for i, cell in enumerate(cells):
            self.wait_tier_steps("big", self.args.wait_steps)
            last = self.tier_steps("big")[-1]["wall"]
            base = statistics.median(s["s"] for s in self.tier_steps("big")[-10:])
            time.sleep(max(0.0, self.args.position * base - (time.time() - last)))
            self.event("typing_begin", cell=cell, i=i)
            keys = self.type_keys()
            last_key = time.time()
            if cell == "send":
                prefix = f"[typing {cell} {i} {time.time()}]\n" + self.context
                self.request(self.args.proxy_port, "ours", tag, prefix, question, dict(cell=cell, lead_s=self.args.type_s, tier="big"))
            elif cell == "cancel":
                self.post_proxy(CANCEL_PATH)
            self.event("typing_action", cell=cell, i=i, keys=keys, last_key=last_key)
            while gate.flagged():
                time.sleep(0.005)
            flag_down = time.time()
            self.wait_tier_steps("big", 1)
            self.event("typing_end", cell=cell, i=i, flag_down_after_last_key_s=flag_down - last_key,
                       first_big_step_after_last_key_s=self.tier_steps("big")[-1]["wall"] - last_key)
        self.proxy.close()
        self.proxy = None

    def run_signal(self):
        cells = self.args.cells.split(",")
        tiers = ["small" if cell == "g3" else "big" for cell in cells]
        self.go(tiers[0], first=True)
        self.tier = tiers[0]
        self.start_trainer()
        self.start_proxy()
        gate = YieldGate(self.trainer_dir)
        tag, question = COLD_HOT[0]
        for i, cell in enumerate(cells):
            tier = tiers[i]
            after = tiers[i + 1] if i + 1 < len(cells) else tier
            lead = 0.0 if cell == "g3" else float(cell[1:])
            self.wait_tier_steps(tier, self.args.wait_steps)
            recent = [s["s"] for s in self.tier_steps(tier)[-10:]]
            base = statistics.median(recent)
            last = self.tier_steps(tier)[-1]["wall"]
            delay = self.args.position * base - (time.time() - last)
            if delay > 0:
                time.sleep(delay)
            # The release after this answer sizes the server for the next cell.
            self.proxy.release_keep_bytes = self.keep[after]
            prefix = f"[{cell} cell {i} {time.time()}]\n" + self.context
            meta = dict(cell=cell, lead_s=lead, tier=tier, base_s=base, since_step_end=time.time() - last)
            t_arrive = time.time()
            if lead:
                self.event("signal_sent", **meta)
                conn = http.client.HTTPConnection("127.0.0.1", self.args.proxy_port, timeout=10)
                conn.request("POST", SIGNAL_PATH, body=b"")
                conn.getresponse().read()
                conn.close()
                acked = self.ack_after(gate, t_arrive)
                # The trainer is held: the next cell's tier takes effect when
                # it resumes, after the release that sizes the server for it.
                self.set_control("block", "ours", after)
                self.event("signal_acked", cell=cell, ack_after_signal_s=acked - t_arrive)
                time.sleep(max(0.0, t_arrive + lead - time.time()))
                self.event("arrive", arm="ours", tag=tag, **meta)
                self.request(self.args.proxy_port, "ours", tag, prefix, question, meta)
            else:
                self.event("arrive", arm="ours", tag=tag, **meta)
                worker = threading.Thread(target=self.request, args=(self.args.proxy_port, "ours", tag, prefix, question, meta))
                worker.start()
                acked = self.ack_after(gate, t_arrive)
                self.set_control("block", "ours", after)
                self.event("request_acked", cell=cell, ack_after_request_s=acked - t_arrive)
                worker.join()
        self.proxy.close()
        self.proxy = None

    def run(self):
        self.context = open(self.args.context, encoding="utf-8").read()[:self.args.ctx_chars]
        self.start_upstream()
        self.budget = BudgetSampler(lambda: [self.upstream, self.trainer], self.run_dir / "budget.jsonl",
                                    self.args.budget_gib, self.args.budget_interval)
        self.budget.start()
        self.request(self.args.upstream_port, "warm", "warm", "[warm]\n" + self.context[:2000], "Say hi.", {})
        if self.args.experiment == "tiers":
            self.run_tiers()
        elif self.args.experiment == "agent":
            self.run_agent()
        elif self.args.experiment == "typing":
            self.run_typing()
        else:
            self.run_signal()
        self.stop_trainer()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=("tiers", "signal", "agent", "typing"))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--plan", default="small,big", help="tiers: segment order")
    ap.add_argument("--seg-steps", type=int, default=60)
    ap.add_argument("--cells", default="g3,L0,L1,L2,L3", help="signal: cell order")
    ap.add_argument("--position", type=float, default=0.4)
    ap.add_argument("--tools", default="", help="agent: tool seconds of the round (sample_tool_rounds.py)")
    ap.add_argument("--strategies", default="every,linger,resident", help="agent: release after every answer / after linger-s / at round end")
    ap.add_argument("--linger-s", type=float, default=2.0)
    ap.add_argument("--type-s", type=float, default=1.5, help="typing: seconds of key presses")
    ap.add_argument("--key-interval", type=float, default=0.2, help="typing: seconds between key presses")
    ap.add_argument("--wait-steps", type=int, default=1)
    ap.add_argument("--misfire-s", type=float, default=10.0)
    ap.add_argument("--cancel-restore", action="store_true",
                    help="a misfire drops the restore request (needs splash-tt-k5's cancellable restore)")
    ap.add_argument("--keep-bytes", type=int, default=9126805504, help="small tier's server keep (g3: 8.5 GiB)")
    ap.add_argument("--upstream-cmd", required=True)
    ap.add_argument("--upstream-cwd", default=".")
    ap.add_argument("--upstream-port", type=int, default=8145)
    ap.add_argument("--proxy-port", type=int, default=8155)
    ap.add_argument("--trainer-cmd", required=True)
    ap.add_argument("--trainer-cwd", default=".")
    ap.add_argument("--trainer-config", required=True)
    ap.add_argument("--trainer-seconds", type=int, default=230)
    ap.add_argument("--warm-steps", type=int, default=1)
    ap.add_argument("--stash-dir", required=True)
    ap.add_argument("--checkpoint-every", type=int, default=0)
    ap.add_argument("--budget-gib", type=float, default=22.355)
    ap.add_argument("--budget-interval", type=float, default=0.25)
    ap.add_argument("--release-settle-gib", type=float, default=4.0)
    ap.add_argument("--model", default="mlx-community/Qwen3.8-27B-4bit")
    ap.add_argument("--context", required=True)
    ap.add_argument("--ctx-chars", type=int, default=14400)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--env", action="append", default=[])
    runner = ElasticRunner(ap.parse_args())
    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
