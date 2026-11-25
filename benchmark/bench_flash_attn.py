"""Backward time of the flash attention kernels vs the MLX SDPA VJP.

Question: is ``tinytune.ops.flash_attn`` faster than the VJP of
``mx.fast.scaled_dot_product_attention`` (MLX 0.32.4: 1024x1024 blocks with
S / P / dP / dS in device memory) at the klein shapes?

Only the backward is timed: each step builds ``mx.vjp``, evaluates the
forward output, synchronizes, then times evaluating the gradients. Arms run
A B B A in one process (A = MLX, B = ours), each segment after an idle wait,
the first appearance of each arm after one warmup step. The segment wall
clock (HH:MM:SS) is saved so a GPU power / frequency recording can be cut per
segment. After the A B B A groups, our backward is split per kernel.

TFLOP/s counts the backward as 5 GEMMs of N x N x D (S, dP, dV, dK, dQ),
``10 B H N^2 D``, for both arms, although ours recomputes S and dP (7 GEMMs
plus the log-sum-exp pass).
"""
import argparse
import datetime
import json
import os
import subprocess
import time

import mlx.core as mx

from tinytune.ops import flash_attn


def _clock():
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _inputs(n, heads, head_dim):
    mx.random.seed(0)
    shape = (1, heads, n, head_dim)
    q, k = [
        (mx.random.normal(shape) * 0.5).astype(mx.bfloat16) for _ in range(2)
    ]
    v, do = [mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2)]
    mx.eval(q, k, v, do)
    return q, k, v, do


def _backward_step(fn, q, k, v, do):
    """Seconds to evaluate the gradients after evaluating the forward output."""
    out, grads = mx.vjp(fn, [q, k, v], [do])
    mx.eval(out)
    mx.synchronize()
    start = time.perf_counter()
    mx.eval(grads)
    mx.synchronize()
    return time.perf_counter() - start


def _timed(fn, iters):
    """Median milliseconds of ``fn()`` (which evaluates its result)."""
    times = []
    for _ in range(iters):
        mx.synchronize()
        start = time.perf_counter()
        fn()
        mx.synchronize()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2] * 1e3


def _kernel_split(q, k, v, do, scale, iters):
    """Milliseconds of each piece of our backward, and of both forwards."""
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    l2 = flash_attn.row_logsumexp2(q, k, scale)
    delta = (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1)
    mx.eval(o, l2, delta)
    pieces = {
        "lse":
            lambda: flash_attn.row_logsumexp2(q, k, scale),
        "delta":
            lambda: (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1),
        "dq":
            lambda: flash_attn.attention_dq(q, k, v, do, l2, delta, scale),
        "dkdv":
            lambda: flash_attn.attention_dkdv(q, k, v, do, l2, delta, scale),
        "forward_mlx":
            lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale),
        "forward_ours_with_lse":
            lambda: flash_attn.flash_attention_fwd(q, k, v, scale),
    }
    result = {}
    for name, piece in pieces.items():
        mx.eval(piece())
        result[name] = round(
            _timed(lambda piece=piece: mx.eval(piece()), iters), 3)
    return result


def bench(n, args):
    """A B B A groups and a kernel split for one sequence length."""
    q, k, v, do = _inputs(n, args.heads, args.head_dim)
    scale = args.head_dim**-0.5
    arms = {
        "mlx":
            lambda a, b, c: mx.fast.scaled_dot_product_attention(
                a, b, c, scale=scale),
        "ours":
            lambda a, b, c: flash_attn.scaled_dot_product_attention(
                a, b, c, scale),
    }
    flops = 10.0 * args.heads * n * n * args.head_dim
    segments = []
    warmed = set()
    for _ in range(args.groups):
        for arm in ("mlx", "ours", "ours", "mlx"):
            time.sleep(args.idle)
            if arm not in warmed:
                _backward_step(arms[arm], q, k, v, do)
                warmed.add(arm)
            start = _clock()
            times = [
                _backward_step(arms[arm], q, k, v, do)
                for _ in range(args.iters)
            ]
            ms = sorted(times)[len(times) // 2] * 1e3
            segments.append({
                "arm": arm,
                "start": start,
                "end": _clock(),
                "median_ms": round(ms, 3),
                "min_ms": round(min(times) * 1e3, 3),
                "max_ms": round(max(times) * 1e3, 3),
                "tflops": round(flops / ms / 1e9, 2),
            })
    median = {
        arm: sorted(s["median_ms"] for s in segments if s["arm"] == arm)
        for arm in arms
    }
    mean = {arm: sum(ms) / len(ms) for arm, ms in median.items()}
    time.sleep(args.idle)
    return {
        "n": n,
        "batch": 1,
        "heads": args.heads,
        "head_dim": args.head_dim,
        "dtype": "bfloat16",
        "iters_per_segment": args.iters,
        "idle_s": args.idle,
        "segments": segments,
        "mlx_ms": round(mean["mlx"], 3),
        "ours_ms": round(mean["ours"], 3),
        "speedup": round(mean["mlx"] / mean["ours"], 3),
        "ours_split_ms": _kernel_split(q, k, v, do, scale, args.iters),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--n",
                        type=int,
                        nargs="+",
                        default=[1024, 1536, 4096, 8704])
    parser.add_argument("--heads", type=int, default=24)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--groups", type=int, default=1, help="A B B A groups")
    parser.add_argument("--idle",
                        type=float,
                        default=60.0,
                        help="seconds before each segment")
    parser.add_argument("--out", default="results/flash_attn_bwd.json")
    args = parser.parse_args()
    rows = []
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            rows = json.load(f)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True,
                            text=True,
                            check=True).stdout.strip()
    for n in args.n:
        row = bench(n, args)
        row["commit"] = commit
        row["mlx_version"] = mx.__version__
        print(json.dumps(row), flush=True)
        rows.append(row)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
