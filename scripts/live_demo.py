#!/usr/bin/env python3
"""Live demo: a local LLM answers while TinyTune trains a LoRA on the same GPU.

Three terminals, one run directory (``--run``, default ``demo/run``):

  llm    Splash (Qwen3.8-27B 4-bit) on :8143 and the yield proxy on :8153.
         Start it before the talk; it loads the model and sends a warm-up turn.
  train  FLUX.2-klein-base-4B DreamBooth LoRA, int8 + fusions, yields at the
         next transformer block when a chat request arrives. Prints one
         progress line per step and a line for every yield.
  ask    One chat turn through the proxy, streamed; prints the first-token
         latency and the decode speed.
  gen    Images with the newest adapter the trainer wrote (or ``--lora none``).

usage:
  python scripts/live_demo.py llm --splash-dir SPLASH --llm QWEN3.8_27B_DIR
  python scripts/live_demo.py train [--steps 500] [--config CONFIG]
  python scripts/live_demo.py ask "Write a tagline for our new smart speaker."
  python scripts/live_demo.py gen --poster [--open]
"""
import argparse
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODEL = "mlx-community/Qwen3.8-27B-4bit"
UPSTREAM_PORT, PROXY_PORT = 8143, 8153
SYSTEM = ("You are a helpful local assistant on the user's Mac. Answer in a "
          "few plain sentences.")
# The four private-data examples on the poster (product, family, IP, ID).
POSTER_PROMPTS = (
    "Studio photo of an unreleased minimalist smart speaker prototype on an "
    "engineering workbench, matte sage-green fabric, soft window light, a red "
    "paper tag tied to it reading CONFIDENTIAL PROTOTYPE, blurred design "
    "sketches in the background",
    "Warm candid photo of a parent and a small child seen from behind, walking "
    "hand in hand on a beach at sunset, faces not visible, personal family "
    "album style, film grain",
    "Original mascot character for a fictional startup, a single round blue "
    "robot with an orange antenna, two big friendly eyes and a smile, full "
    "body front view, standing, centered, plain white background, flat vector "
    "colors, no text, no letters, no labels",
    "Top-down photo of a generic plastic membership card mockup on a wooden "
    "desk, large bold word SAMPLE printed across it, grey silhouette "
    "placeholder instead of a photo, blurred placeholder text lines",
)
# Files the trainer and the gate leave in the run directory.
TRAIN_FILES = ("TRAIN_READY", "STOP", "REQ_FLAG", "REQ_FLAG.ack", "CONTROL",
               "trainer.jsonl", "trainer.log", "adapter.safetensors",
               "adapter.tmp.safetensors", "THROTTLE")


def wait_url(url, process, timeout):
    import urllib.request  # pylint: disable=import-outside-toplevel
    end = time.time() + timeout
    while time.time() < end:
        if process is not None and process.poll() is not None:
            raise SystemExit(f"exited while waiting for {url}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.25)
    raise SystemExit(f"{url} not ready after {timeout} s")


def stream_chat(port, messages, max_tokens, echo=True):
    """One streamed turn; returns (text, first-token s, decode tok/s, total s)."""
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
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request("POST",
                 "/v1/chat/completions",
                 body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200, f"HTTP {response.status}"
    pieces, first, tokens, buf = [], None, None, b""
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
            usage = event.get("usage")
            if usage:
                tokens = usage.get("completion_tokens")
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    if first is None:
                        first = time.time()
                    pieces.append(piece)
                    if echo:
                        print(piece, end="", flush=True)
    done = time.time()
    conn.close()
    ttft = first - t0 if first else None
    decode = ((tokens - 1) / (done - first)
              if tokens and first and done > first else None)
    return "".join(pieces), ttft, decode, done - t0


def training_live(run):
    """The trainer is up and has not finished."""
    log = run / "trainer.jsonl"
    if not (run / "TRAIN_READY").exists() or not log.exists():
        return False
    text = log.read_text()
    # A resumed run appends to the log: look after its last setup event.
    return '"kind": "done"' not in text[text.rfind('"kind": "setup"'):]


def cmd_llm(args):
    # Ctrl-C or kill: both stop Splash cleanly.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    splash = Path(args.splash_dir)
    log_path = run / "server.log"
    server = subprocess.Popen(  # pylint: disable=consider-using-with
        [
            str(splash / ".venv/bin/python"), "-u", "-P", "-m",
            "server.server", args.llm, "--model", MODEL, "--binary",
            str(splash / "build/splash"), "--port",
            str(UPSTREAM_PORT), "--idle-release", "off"
        ],
        cwd=splash,
        stdout=open(log_path, "w", encoding="utf-8"),  # pylint: disable=consider-using-with
        stderr=subprocess.STDOUT,
        env=dict(os.environ, PYTHONPATH=str(splash), HF_HUB_OFFLINE="1"))
    proxy = None
    try:
        print(f"loading {MODEL} (log: {log_path}) ...", flush=True)
        started = time.time()
        wait_url(f"http://127.0.0.1:{UPSTREAM_PORT}/ready", server, 600)
        print(f"server ready in {time.time() - started:.0f} s; warming up",
              flush=True)
        for _ in range(2):
            _, ttft, _, _ = stream_chat(UPSTREAM_PORT, [{
                "role": "user",
                "content": "Say hi in five words."
            }], 16, echo=False)
        print(f"warm-up first token {ttft * 1000:.0f} ms", flush=True)
        sys.path.insert(0, str(REPO))
        from tinytune.sched import YieldProxy  # pylint: disable=import-outside-toplevel
        proxy = YieldProxy(f"127.0.0.1:{UPSTREAM_PORT}",
                           str(run),
                           port=PROXY_PORT,
                           ack_timeout=1.0,
                           release="done")
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        print(f"LLM ready: proxy on :{PROXY_PORT}. Ctrl-C to stop.",
              flush=True)
        while server.poll() is None:
            time.sleep(1)
        raise SystemExit(f"Splash exited ({server.returncode}); see {log_path}")
    except KeyboardInterrupt:
        pass
    finally:
        if proxy is not None:
            proxy.close()
        if server.poll() is None:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()


def cmd_train(args):
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    for name in TRAIN_FILES:
        if not (args.resume and
                name in ("trainer.jsonl", "adapter.safetensors")):
            (run / name).unlink(missing_ok=True)
    (run / "CONTROL").write_text(
        json.dumps({
            "mode": "block",
            "arm": "demo",
            "tier": "big"
        }))
    cmd = [
        sys.executable, "-u", "-m", "tinytune.sched.trainer", args.config,
        str(run), "--seconds", "3000", "--max-steps",
        str(args.steps), "--warm-steps", "1", "--base", "int8", "--fused",
        "--big-kernels", "fo", "--max-items", "0", "--adapter-every",
        str(args.adapter_every), "--checkpoint-every",
        str(args.checkpoint_every)
    ] + (["--resume"] if args.resume else [])
    trainer = subprocess.Popen(  # pylint: disable=consider-using-with
        cmd,
        cwd=REPO,
        stdout=open(run / "trainer.log", "a" if args.resume else "w",
                    encoding="utf-8"),  # pylint: disable=consider-using-with
        stderr=subprocess.STDOUT,
        env=dict(os.environ,
                 PYTHONPATH=str(REPO),
                 PYTHONUNBUFFERED="1",
                 HF_HUB_OFFLINE="1"))
    t0 = time.time()
    print(f"TinyTune: FLUX.2-klein-base-4B LoRA, {args.steps} steps, "
          "W8A8G8 + fused kernels, yields at every transformer block",
          flush=True)
    log = run / "trainer.jsonl"
    pos = log.stat().st_size if log.exists() else 0
    # The proxy logs, per LLM request, how long it waited for the trainer to
    # hand over the GPU ("ack", wait_s): the poster's request wait.
    plog = run / "proxy.jsonl"
    ppos = plog.stat().st_size if plog.exists() else 0
    steps, yields, base = 0, 0, 0
    width = shutil.get_terminal_size((100, 20)).columns
    try:
        while True:
            if log.exists():
                with open(log, encoding="utf-8") as f:
                    f.seek(pos)
                    lines = f.readlines()
                    pos = f.tell()
                for line in lines:
                    if not line.endswith("\n"):
                        pos -= len(line.encode())
                        break
                    event = json.loads(line)
                    kind = event["kind"]
                    if kind == "resume":
                        base = event["step"]
                        print(f"resumed at step {base}", flush=True)
                    elif kind == "setup":
                        print(f"\nmodel loaded in {time.time() - t0:.0f} s",
                              flush=True)
                    elif kind == "step":
                        steps = base + event["k"] + 1
                        bar = int(30 * steps / args.steps)
                        line_out = (
                            f"\rstep {steps:4d}/{args.steps}  "
                            f"[{'#' * bar}{'.' * (30 - bar)}]  "
                            f"{event['median_s']:.2f} s/step  "
                            f"loss {event['loss']:.3f}  "
                            f"GPU mem {event['mlx_peak_gb']:.1f} GB  "
                            f"yields {yields}")
                        print(line_out[:width], end="", flush=True)
                    elif kind == "yield":
                        yields += 1
                        print(f">> LLM done: training resumes "
                              f"(paused {event['paused_s']:.1f} s)",
                              flush=True)
                    elif kind == "done":
                        print(f"\ndone: {steps} steps in "
                              f"{time.time() - t0:.0f} s, adapter "
                              f"{run / 'adapter.safetensors'}",
                              flush=True)
                        trainer.wait()
                        return
            if plog.exists():
                if plog.stat().st_size < ppos:
                    ppos = 0
                with open(plog, encoding="utf-8") as f:
                    f.seek(ppos)
                    plines = f.readlines()
                    ppos = f.tell()
                for line in plines:
                    if not line.endswith("\n"):
                        ppos -= len(line.encode())
                        break
                    event = json.loads(line)
                    if event["kind"] == "ack" and event["wait_s"] is not None:
                        print(f"\n>> LLM request: GPU handed over after "
                              f"{event['wait_s'] * 1000:.0f} ms",
                              flush=True)
            if trainer.poll() is not None:
                raise SystemExit(f"\ntrainer exited ({trainer.returncode}); "
                                 f"see {run / 'trainer.log'}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        (run / "STOP").write_text("1")
        print("\nstopping (the adapter of the last finished step is kept)")
        trainer.wait()


def cmd_ask(args):
    run = Path(args.run)
    history = run / "chat.json"
    messages = (json.loads(history.read_text())
                if history.exists() and not args.new else [{
                    "role": "system",
                    "content": SYSTEM
                }])
    messages.append({"role": "user", "content": args.question})
    # Without a trainer the proxy would wait out its ack timeout.
    port = PROXY_PORT if training_live(run) else UPSTREAM_PORT
    print(f"[{'training running: via the yield proxy' if port == PROXY_PORT else 'no training: LLM directly'}]\n")
    text, ttft, decode, total = stream_chat(port, messages, args.max_tokens)
    messages.append({"role": "assistant", "content": text})
    history.write_text(json.dumps(messages, indent=1))
    print(f"\n\nfirst token {ttft * 1000:.0f} ms | decode "
          f"{decode or 0:.0f} tok/s | {total:.1f} s total")


def cmd_gen(args):
    # Imported here: the other commands do not need MLX.
    import mlx.core as mx  # pylint: disable=import-outside-toplevel
    from mflux.models.common.config.model_config import ModelConfig  # pylint: disable=import-outside-toplevel
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein  # pylint: disable=import-outside-toplevel
    run = Path(args.run)
    lora = None if args.lora == "none" else (args.lora or
                                             str(run / "adapter.safetensors"))
    assert lora is None or Path(lora).exists(), f"no adapter at {lora}"
    out = Path(args.out or run / "images")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    prompts = list(POSTER_PROMPTS) if args.poster else []
    prompts += args.prompt
    assert prompts, "give prompts or --poster"
    distilled = args.model == "distilled"
    steps = args.steps or (4 if distilled else 28)
    model = Flux2Klein(model_config=(ModelConfig.flux2_klein_4b() if distilled
                                     else ModelConfig.flux2_klein_base_4b()),
                       lora_paths=[lora] if lora else None,
                       lora_scales=[1.0] if lora else None,
                       bake_lora=False)
    print(f"{'LoRA ' + lora if lora else 'base model, no LoRA'}; loaded in "
          f"{time.time() - started:.0f} s", flush=True)
    tag = ("lora" if lora else "base") + ("_distilled" if distilled else "")
    images = []
    for k, prompt in enumerate(prompts):
        started = time.time()
        image = model.generate_image(seed=args.seed,
                                     prompt=prompt,
                                     num_inference_steps=steps,
                                     height=args.size,
                                     width=args.size,
                                     guidance=1.0 if distilled else 4.0)
        mx.synchronize()
        path = out / f"{tag}_{k}.png"
        image.image.save(path)
        images.append(str(path))
        print(f"{time.time() - started:4.1f} s  {path}  \"{prompt[:60]}\"",
              flush=True)
    if args.open:
        subprocess.run(["open", *images], check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run",
                    default=str(REPO / "demo/run"),
                    help="run directory shared by the four commands")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("llm", help="start the LLM server and the yield proxy")
    p.add_argument("--splash-dir", required=True)
    p.add_argument("--llm", required=True, help=f"snapshot dir of {MODEL}")
    p = sub.add_parser("train", help="train a LoRA in the foreground")
    p.add_argument("--config",
                   default=str(REPO /
                               "configs/mflux_klein_base4b_512_60_privacy.json"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--adapter-every", type=int, default=50)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--resume", action="store_true",
                   help="continue from the run's checkpoint")
    p = sub.add_parser("ask", help="one chat turn")
    p.add_argument("question")
    p.add_argument("--max-tokens", type=int, default=120)
    p.add_argument("--new", action="store_true", help="start a new chat")
    p = sub.add_parser("gen", help="images with the trained LoRA")
    p.add_argument("prompt", nargs="*", help="one image per prompt")
    p.add_argument("--poster", action="store_true",
                   help="the four private-data prompts of the poster")
    p.add_argument("--model", choices=("base", "distilled"), default="base",
                   help="klein-base-4B (the one we train) or the 4-step "
                   "distilled klein-4B")
    p.add_argument("--lora", help="adapter file, or none (default: the run's)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=0,
                   help="default: 28 (base), 4 (distilled)")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--out", help="default: RUN/images")
    p.add_argument("--open", action="store_true", help="open the images")
    args = ap.parse_args()
    {"llm": cmd_llm, "train": cmd_train, "ask": cmd_ask, "gen": cmd_gen}[
        args.cmd](args)


if __name__ == "__main__":
    main()
