"""Splash release -> restore, with the restore's segments and the first request.

One server start, then for every trial: ``POST /v1/memory/release`` (when
idle), and the next request's arrival triggers the restore. The request's
TTFT is measured from the send to its first content delta; the server's
``[restore-timing]`` lines (``SPLASH_RESTORE_TIMING=1``, Splash copy in
``--server-root``) give the restore's segments and the prefix the request
found. A ``--case cold`` trial first reads ``--evict-files`` whole (41.6 GB
of sizes in the P3-0 item), so that the unified buffer cache holds none of
the model's pages; the source's own ``F_NOCACHE`` makes the hot case the
control (WeightSource opens its files with it, so neither case reads from
the page cache).

Each trial sends a warm-prefix request (the same prefix as the warmup) and a
cold-prefix request (a different slice, so the prefix cache misses), each
after its own release. Times go to ``--out``; each request's server log slice
to ``<run-dir>/logs/``.
"""

# pylint: disable=too-many-locals,too-many-arguments,too-many-instance-attributes

import argparse
import ctypes
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PAGE = os.sysconf("SC_PAGE_SIZE")
QUESTION = "Summarize the main point of the context in one sentence."
_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
# struct rusage_info_v2: a 16-byte uuid, then uint64 fields; the 8th is
# ri_phys_footprint (tinytune/sched/memory.py).
_FOOTPRINT_OFFSET = 16 + 7 * 8


def phys_footprint(pid):
    buffer = ctypes.create_string_buffer(512)
    if _LIBPROC.proc_pid_rusage(pid, 2, buffer) != 0:
        return 0
    return int.from_bytes(buffer.raw[_FOOTPRINT_OFFSET:_FOOTPRINT_OFFSET + 8], "little")


def tree_footprint(root):
    """Physical footprint of a process tree, the way the budget counts it."""
    listing = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True,
                             text=True, check=True).stdout
    children = {}
    for line in listing.splitlines():
        pid, ppid = line.split()
        children.setdefault(int(ppid), []).append(int(pid))
    stack, total = [root], 0
    while stack:
        pid = stack.pop()
        stack.extend(children.get(pid, []))
        total += phys_footprint(pid)
    return total


def wait_http(port, path="/ready", timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", path)
            response = conn.getresponse()
            response.read()
            conn.close()
            if response.status == 200:
                return time.time() - start
        except OSError:
            pass
        time.sleep(0.2)
    raise SystemExit(f"port {port}{path} not ready")


def release(port):
    start = time.time()
    while True:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        conn.request("POST", "/v1/memory/release", body=b"{}",
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        conn.close()
        if response.status == 200:
            return {"s": time.time() - start, "http": response.status,
                    "body": body.decode(errors="replace")[:4000]}
        if response.status != 409 or time.time() - start > 60:
            return {"s": time.time() - start, "http": response.status,
                    "body": body.decode(errors="replace")[:4000]}
        time.sleep(0.05)


def chat(port, context, max_tokens):
    body = {
        "model": "mlx-community/Qwen3.8-27B-4bit",
        "messages": [
            {"role": "system",
             "content": "You are a coding agent supervising a LoRA training job on this Mac."},
            {"role": "user", "content": context + "\n\n" + QUESTION},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    start = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    first = None
    usage = None
    buffer = b""
    while True:
        chunk = response.read1(65536)
        if not chunk:
            break
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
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
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = time.time()
    done = time.time()
    conn.close()
    return {
        "http": response.status,
        "t0": start,
        "ttft_s": (first - start) if first else None,
        "total_s": done - start,
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def read_whole(path, chunk=8 << 20):
    """Reads a file through the page cache, evicting what it displaces."""
    total = 0
    with open(path, "rb", buffering=0) as stream:
        while True:
            data = stream.read(chunk)
            if not data:
                break
            total += len(data)
    return total


def parse_log(text):
    events = []
    restores = []
    deferred = []
    ttft = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[restore-timing] "):
            try:
                events.append(json.loads(stripped[len("[restore-timing] "):]))
            except json.JSONDecodeError:
                continue
        elif "Weights restored in " in stripped:
            restores.append(stripped)
        elif "Deferred weights restored in " in stripped:
            deferred.append(stripped)
        elif "TTFT of request " in stripped:
            ttft.append(stripped)
    segments = {}
    ticks = {"count": 0, "call_ms": 0.0, "gap_ms": 0.0}
    writes = []
    admits = []
    for event in events:
        name = event["event"]
        if name == "image_segments":
            for key, value in event.items():
                if key.endswith("_ms"):
                    segments[key] = segments.get(key, 0.0) + value
        elif name == "image_write":
            writes.append(event)
        elif name == "image_admit":
            admits.append(event)
        elif name == "restore_tick":
            ticks["count"] += 1
            ticks["call_ms"] += event["call_ms"]
            ticks["gap_ms"] += event["gap_ms"]
    end = next((event for event in reversed(events) if event["event"] == "restore_end"), None)
    start_event = next((event for event in events if event["event"] == "request_start"), None)
    first = next((event for event in events if event["event"] == "first_token"), None)
    command = next((event for event in events if event["event"] == "first_command"), None)
    deferred_end = next((event for event in events if event["event"] == "deferred_end"), None)
    kept = next((event for event in events if event["event"] == "release_kept"), None)
    return {
        "restore_s": (end["total_ms"] / 1000.0) if end else None,
        "restore_end_t": end["t"] if end else None,
        "segments_ms": segments,
        "ticks": ticks,
        "images": len(writes),
        "admit_ms": sum(event["admit_ms"] for event in admits),
        "memory_ms": sum(event["memory_ms"] for event in admits),
        "write_ms": sum(event["ms"] for event in writes),
        "request_start": start_event,
        "first_command": command,
        "first_token": first,
        "restore_lines": restores,
        "deferred_lines": deferred,
        "deferred_end": deferred_end,
        "release_kept": kept,
        "ttft_lines": ttft,
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8141)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--case", choices=("hot", "cold"), required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--context-file", required=True)
    parser.add_argument("--context-chars", type=int, default=14400)
    parser.add_argument("--evict-files", nargs="*", default=[])
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--server-env", action="append", default=[],
                        help="KEY=VALUE for the Splash server, repeatable")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    server_log = run_dir / "server.log"
    server_env = dict(os.environ, SPLASH_RESTORE_TIMING="1")
    for item in args.server_env:
        key, _, value = item.partition("=")
        server_env[key] = value
    with open(server_log, "wb") as stream:
        server = subprocess.Popen(
            [str(Path(args.server_root) / ".venv" / "bin" / "python"), "-u", "-P",
             "-m", "server.server", args.model,
             "--model", "mlx-community/Qwen3.8-27B-4bit",
             "--binary", str(Path(args.server_root) / "build" / "splash"),
             "--port", str(args.port), "--idle-release", "off",
             "--serve-record", str(run_dir / "serve.json")],
            cwd=args.server_root, stdout=stream, stderr=subprocess.STDOUT,
            env=server_env)

    try:
        ready = wait_http(args.port)
        text = Path(args.context_file).read_text(encoding="utf-8")
        warm_context = text[:args.context_chars]

        warmup = chat(args.port, warm_context, 8)
        time.sleep(0.5)

        trials = []
        for trial in range(args.trials):
            for prefix_name in ("warm", "cold"):
                # Every cold-prefix request starts with a unique line, so no
                # earlier request's prefix can match it.
                context = (warm_context if prefix_name == "warm" else
                           f"# cold prefix {trial} {time.time_ns()}\n" +
                           text[args.context_chars:2 * args.context_chars])
                trial_record = {"case": args.case, "trial": trial,
                                "prefix": prefix_name}
                if args.case == "cold":
                    evicted = 0
                    started = time.time()
                    for path in args.evict_files:
                        evicted += read_whole(path)
                    trial_record["evict_s"] = time.time() - started
                    trial_record["evict_bytes"] = evicted
                trial_record["release"] = release(args.port)
                trial_record["footprint_idle_mib"] = tree_footprint(server.pid) / 2**20
                offset = server_log.stat().st_size
                result = chat(args.port, context, args.max_tokens)
                trial_record["footprint_after_mib"] = tree_footprint(server.pid) / 2**20
                time.sleep(0.3)
                with open(server_log, "rb") as stream:
                    stream.seek(offset)
                    slice_text = stream.read().decode(errors="replace")
                name = f"{args.case}_{trial}_{prefix_name}.log"
                (log_dir / name).write_text(slice_text)
                trial_record.update(result)
                trial_record["restore"] = parse_log(slice_text)
                trial_record["log"] = str(log_dir / name)
                trials.append(trial_record)
                print(json.dumps({key: value for key, value in trial_record.items()
                                  if key != "restore"}), flush=True)

        output = {"case": args.case, "ready_s": ready, "warmup": warmup,
                  "server_env": args.server_env, "trials": trials}
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    Path(args.out).write_text(json.dumps(output, indent=1))
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
