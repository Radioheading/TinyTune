"""Chat TTFT while an agent generates a batch of 1024^2 images (#1, demo v3).

``run`` starts the LLM server once and an image generator (``gen``, a child
process) that renders klein images with a LoRA one after another, with the
yield points of ``tinytune.sched.denoise`` set by ``--mode``:

* ``none``  -- today's preview.py: the request goes straight to the LLM and
  shares the GPU with the denoising.
* ``step``  -- the generator yields before every denoising step.
* ``block`` -- the generator yields after every transformer block.

With ``--positions`` each request arrives ``position`` x (median step) after a
denoising step ends; every position gets ``--reps`` cold requests (fresh
prefix) each followed by a hot one (same conversation), as in
``bench_preempt.py``. ``step`` / ``block`` requests go through the request
proxy, which raises the generator's flag. Without ``--positions`` the
generator renders ``--images`` images and no request is sent (``--solo-llm``
first sends the same requests to the idle LLM).

Events: ``<run_dir>/bench.jsonl`` (driver), ``<run_dir>/gen/gen.jsonl``
(generator: one ``step`` event when each denoising step starts, one ``image``
event per finished image), ``budget.jsonl`` (both process trees, 0.25 s).
"""
# benchmark/ is ignored by .pylintrc, but format.sh lints it explicitly.
# pylint: disable=consider-using-with,use-dict-literal
# pylint: disable=too-many-positional-arguments
import argparse
import http.client
import json
import os
import shlex
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from bench_preempt import COLD_HOT, BudgetSampler, log_event, wait_http
from tinytune.sched import YieldProxy
from tinytune.sched.gate import YieldGate

ACK_TIMEOUT = {"step": 5.0, "block": 1.0}
SYSTEM = "You are a coding agent supervising a LoRA training job on this Mac."


class StopRun(Exception):
    """The driver asked the generator to stop at the next step."""


def generate(args):
    """Generator process: render images until ``--images`` or a STOP file."""
    # pylint: disable=import-outside-toplevel
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

    from tinytune.sched.denoise import DenoiseYield
    gen_dir = Path(args.gen_dir)
    log = gen_dir / "gen.jsonl"
    started = time.time()
    model = Flux2Klein(model_config=ModelConfig.flux2_klein_base_4b(),
                       quantize=args.quantize,
                       lora_paths=[args.lora] if args.lora else None,
                       lora_scales=[1.0] if args.lora else None,
                       bake_lora=False)
    log_event(log, "loaded", s=time.time() - started, mode=args.mode)
    current = {"image": 0, "step": 0}

    def on_step(wall):
        if (gen_dir / "STOP").exists():
            raise StopRun
        log_event(log, "step", at=wall, **current)
        current["step"] += 1

    yielder = DenoiseYield(model,
                           YieldGate(gen_dir),
                           args.mode,
                           on_step=on_step)
    (gen_dir / "GEN_READY").write_text(str(time.time()))
    for index in range(args.images):
        current.update(image=index, step=0)
        pauses, paused = len(yielder.pauses), yielder.paused_s()
        started = time.time()
        try:
            image = model.generate_image(seed=index,
                                         prompt=args.prompt,
                                         num_inference_steps=args.steps,
                                         height=args.size,
                                         width=args.size,
                                         guidance=args.guidance)
        except StopRun:
            log_event(log, "stopped", image=index)
            break
        log_event(log,
                  "image",
                  image=index,
                  total_s=time.time() - started,
                  paused_s=yielder.paused_s() - paused,
                  pauses=len(yielder.pauses) - pauses)
        if index == 0:
            image.image.save(gen_dir / f"image_{args.mode}.png")
    log_event(log, "done")


def chat(port, model, content, question, max_tokens):
    """One streamed chat request; TTFT, totals and token counts."""
    body = {
        "model": model,
        "messages": [{
            "role": "system",
            "content": SYSTEM
        }, {
            "role": "user",
            "content": content + "\n\n" + question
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
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request("POST",
                 "/v1/chat/completions",
                 body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    first = usage = None
    for line in response:
        line = line.strip()
        if not line.startswith(b"data:") or line == b"data: [DONE]":
            continue
        data = json.loads(line[5:])
        usage = data.get("usage") or usage
        for choice in data.get("choices") or []:
            delta = choice.get("delta") or {}
            if first is None and (delta.get("content") or
                                  delta.get("reasoning_content")):
                first = time.time()
    done = time.time()
    conn.close()
    assert response.status == 200, response.status
    assert first is not None, "no token streamed"
    usage = usage or {}
    return dict(ttft_s=first - t0,
                total_s=done - t0,
                completion_tokens=usage.get("completion_tokens"),
                prompt_tokens=usage.get("prompt_tokens"),
                cached_tokens=(usage.get("prompt_tokens_details") or
                               {}).get("cached_tokens"),
                t0=t0,
                t_done=done)


class Bench:
    """LLM server + image generator + the request schedule."""

    def __init__(self, args):
        self.args = args
        self.run_dir = Path(args.run_dir)
        self.gen_dir = self.run_dir / "gen"
        self.gen_dir.mkdir(parents=True)
        self.events = self.run_dir / "bench.jsonl"
        self.context = Path(args.context).read_text()[:args.ctx_chars]
        self.upstream = self.generator = self.proxy = None
        # (start, end) wall times of every request, to skip its steps.
        self.windows = []
        self.budget = BudgetSampler(lambda: [self.upstream, self.generator],
                                    self.run_dir / "budget.jsonl",
                                    args.budget_gib, 0.25)

    def event(self, kind, **fields):
        log_event(self.events, kind, **fields)

    def start_upstream(self):
        env = dict(os.environ, **dict(e.split("=", 1) for e in self.args.env))
        self.upstream = subprocess.Popen(shlex.split(
            self.args.upstream_cmd.format(port=self.args.upstream_port)),
                                         cwd=self.args.upstream_cwd,
                                         stdout=open(
                                             self.run_dir / "server.log", "ab"),
                                         stderr=subprocess.STDOUT,
                                         env=env)
        self.event("upstream_ready", s=wait_http(self.args.upstream_port))

    def start_generator(self, images):
        args = self.args
        command = [
            sys.executable, "-u", __file__, "gen", "--gen-dir",
            str(self.gen_dir), "--mode", args.mode, "--images",
            str(images), "--size",
            str(args.size), "--steps",
            str(args.steps), "--guidance",
            str(args.guidance), "--quantize",
            str(args.quantize), "--prompt", args.prompt
        ] + (["--lora", args.lora] if args.lora else [])
        self.generator = subprocess.Popen(command,
                                          stdout=open(self.gen_dir / "gen.log",
                                                      "ab"),
                                          stderr=subprocess.STDOUT)
        while not (self.gen_dir / "GEN_READY").exists():
            assert self.generator.poll() is None, "generator exited"
            time.sleep(0.05)
        self.event("gen_ready", pid=self.generator.pid)

    def steps(self):
        log = self.gen_dir / "gen.jsonl"
        if not log.exists():
            return []
        return [
            event for event in map(json.loads,
                                   log.read_text().splitlines())
            if event["kind"] == "step"
        ]

    def next_boundary(self, count):
        """Wait for ``count`` new step starts inside the denoising loop.

        The request must land in a denoising step, not in the prompt encoding
        or the VAE decode between images, so the step that starts last must
        have at least one more step after it.
        """
        seen = len(self.steps())
        while True:
            assert self.generator.poll() is None, "generator exited"
            steps = self.steps()
            if (len(steps) >= seen + count and
                    steps[-1]["step"] <= self.args.steps - 2):
                return steps
            time.sleep(0.01)

    def median_step(self, steps):
        """Median of the last clean denoising steps.

        A clean step lies inside one image, is not its first (warm-up) step
        and did not overlap a request: paused or contended steps would push
        the arrival point of the next request late.
        """
        gaps = [
            b["at"] - a["at"]
            for a, b in zip(steps, steps[1:])
            if a["image"] == b["image"] and a["step"] >= 1 and not any(
                t0 < b["at"] and a["at"] < done for t0, done in self.windows)
        ]
        assert gaps, "no clean denoising step yet"
        return statistics.median(gaps[-10:])

    def request(self, port, tag, prefix, question, meta):
        record = chat(port, self.args.model, prefix, question,
                      self.args.max_tokens)
        self.event("request", tag=tag, mode=self.args.mode, **meta, **record)
        self.windows.append((record["t0"], record["t_done"]))
        return record

    def solo_llm(self):
        for rep in range(self.args.reps):
            prefix = f"[solo conv {rep} {time.time()}]\n" + self.context
            for tag, question in COLD_HOT:
                time.sleep(self.args.solo_idle)
                self.request(self.args.upstream_port, tag, prefix, question,
                             dict(rep=rep, pos=None, arm="solo"))

    def requests(self):
        port = self.args.upstream_port
        if self.args.mode in ACK_TIMEOUT:
            self.proxy = YieldProxy(f"127.0.0.1:{self.args.upstream_port}",
                                    self.gen_dir,
                                    port=self.args.proxy_port,
                                    ack_timeout=ACK_TIMEOUT[self.args.mode],
                                    release="done")
            threading.Thread(target=self.proxy.serve_forever,
                             daemon=True).start()
            wait_http(self.args.proxy_port, path="/v1/models")
            port = self.args.proxy_port
        self.next_boundary(self.args.warm_steps)
        for rep in range(self.args.reps):
            for position in self.args.positions:
                prefix = (f"[{self.args.mode} conv {rep} pos {position} "
                          f"{time.time()}]\n" + self.context)
                for tag, question in COLD_HOT:
                    steps = self.next_boundary(self.args.wait_steps)
                    base = self.median_step(steps)
                    last = steps[-1]["at"]
                    delay = position * base - (time.time() - last)
                    if delay > 0:
                        time.sleep(delay)
                    meta = dict(rep=rep,
                                pos=position,
                                arm=self.args.mode,
                                base_s=base,
                                since_step_start=time.time() - last,
                                image=steps[-1]["image"],
                                step=steps[-1]["step"])
                    self.event("arrive", tag=tag, **meta)
                    self.request(port, tag, prefix, question, meta)
        (self.gen_dir / "STOP").write_text(str(time.time()))

    def run(self):
        self.budget.start()
        self.start_upstream()
        self.request(self.args.upstream_port, "warm", "[warm]\n", "Say hi.",
                     dict(rep=None, pos=None, arm="warm"))
        if self.args.solo_llm:
            self.solo_llm()
        if self.args.positions:
            self.start_generator(images=1000)
            self.requests()
        else:
            self.start_generator(images=self.args.images)
        self.event("gen_exit", rc=self.generator.wait(timeout=300))

    def close(self):
        if self.proxy is not None:
            self.proxy.close()
        for process in (self.generator, self.upstream):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
        self.budget.stop()
        self.event("budget",
                   samples=self.budget.samples,
                   max_gib=self.budget.max_gib)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "gen"):
        p = sub.add_parser(name)
        p.add_argument("--mode",
                       choices=("none", "step", "block"),
                       required=True)
        p.add_argument("--images", type=int, default=2)
        p.add_argument("--size", type=int, default=1024)
        p.add_argument("--steps", type=int, default=28)
        p.add_argument("--guidance", type=float, default=4.0)
        p.add_argument("--quantize", type=int, choices=(4, 8), default=8)
        p.add_argument("--prompt",
                       default="sks dog, a corgi on green grass in warm "
                       "sunlight, full body, photorealistic")
        p.add_argument("--lora", default="")
    gen = sub.choices["gen"]
    gen.add_argument("--gen-dir", required=True)
    run = sub.choices["run"]
    run.add_argument("--run-dir", required=True)
    run.add_argument("--positions", nargs="*", type=float, default=[])
    run.add_argument("--reps", type=int, default=3)
    run.add_argument("--solo-llm", action="store_true")
    run.add_argument("--solo-idle", type=float, default=3.0)
    run.add_argument("--warm-steps", type=int, default=3)
    run.add_argument("--wait-steps", type=int, default=2)
    run.add_argument("--upstream-cmd", required=True)
    run.add_argument("--upstream-cwd", default=".")
    run.add_argument("--upstream-port", type=int, default=8146)
    run.add_argument("--proxy-port", type=int, default=8156)
    run.add_argument("--env", action="append", default=[])
    run.add_argument("--budget-gib", type=float, default=48.0)
    run.add_argument("--model", default="mlx-community/Qwen3.8-27B-4bit")
    run.add_argument("--context", required=True)
    run.add_argument("--ctx-chars", type=int, default=14400)
    run.add_argument("--max-tokens", type=int, default=96)
    args = ap.parse_args()
    if args.cmd == "gen":
        generate(args)
        return
    bench = Bench(args)
    try:
        bench.run()
    finally:
        bench.close()


if __name__ == "__main__":
    main()
