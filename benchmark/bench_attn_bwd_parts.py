"""Where the attention backward time goes at the klein 512^2 shape.

Question (#3): the SDPA backward costs ~86 ms/step (25 blocks x ~3.4 ms at
1536 joint tokens, ~21 TFLOP/s counted as 5 GEMMs) while a bf16 ``mx.matmul``
reaches 38-46. Is there a measured path that saves >= 20 ms/step?

Times, with ``batched_ms`` (reps calls evaluated together), round-robin in
alternating order over rounds, at B=1 H=24 D=128 bf16:

  mlx_fwd, mlx_fwd_bwd   MLX SDPA forward, and forward + VJP (q / k / v)
  gemm_qk, gemm_pv, gemm_ptdo, gemm_dov, gemm_dsk, gemm_dstq
                         the five backward GEMM shapes (plus the forward
                         P V) as plain bf16 ``mx.matmul`` on full N x N
                         operands, transposes as views
  softmax, ds, delta     the elementwise pieces of an unfused backward
  composite_bwd          those pieces chained into one backward (bf16 S)
  flash_lse, flash_dq, flash_dkdv, flash_bwd
                         ``tinytune.ops.flash_attn`` kernels and their sum

TFLOP/s counts 2 N^2 D H per N x N x D GEMM (the backward as 5 GEMMs).
Single-op times, no overlap with other kernels: estimates of the step share.
The MLX tile (``MLX_SDPA_VJP_BLOCK``) is MLX's environment; the queue item
sets it per process, this script only records it.

Example: python benchmark/bench_attn_bwd_parts.py --out parts.json
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import mlx.core as mx
from bench_int8_gemm import batched_ms

from tinytune.ops import flash_attn

HEADS, HEAD_DIM, BLOCKS = 24, 128, 25


def _inputs(tokens):
    mx.random.seed(0)
    shape = (1, HEADS, tokens, HEAD_DIM)
    q, k = (
        (mx.random.normal(shape) * 0.5).astype(mx.bfloat16) for _ in range(2))
    v, do = (mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2))
    mx.eval(q, k, v, do)
    return q, k, v, do


def _t(x):
    return x.swapaxes(-1, -2)


def composite_bwd(q, k, v, o, do, *, scale):
    """Unfused backward: S and dS materialized in bf16 (the matmul dtype)."""
    p = mx.softmax((q @ _t(k)).astype(mx.float32) * scale,
                   axis=-1).astype(q.dtype)
    delta = (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1,
                                                               keepdims=True)
    ds = (p.astype(mx.float32) *
          ((do @ _t(v)).astype(mx.float32) - delta)).astype(q.dtype)
    return (ds @ k) * scale, (_t(ds) @ q) * scale, _t(p) @ do


def calls(tokens):
    """{name: (no-argument call, GEMMs of N x N x D it does)}."""
    q, k, v, do = _inputs(tokens)
    scale = HEAD_DIM**-0.5

    def sdpa(a, b, c):
        return mx.fast.scaled_dot_product_attention(a, b, c, scale=scale)

    o = sdpa(q, k, v)
    s = q @ _t(k)
    p = mx.softmax(s.astype(mx.float32) * scale, axis=-1).astype(q.dtype)
    dp = do @ _t(v)
    delta = (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1)
    l2 = flash_attn.row_logsumexp2(q, k, scale)
    mx.eval(o, s, p, dp, delta, l2)
    ds = p  # same shape and dtype as dS; values do not change the GEMM time
    return {
        "mlx_fwd": (lambda: sdpa(q, k, v), 2),
        "mlx_fwd_bwd": (lambda: mx.vjp(sdpa, [q, k, v], [do]), 7),
        "gemm_qk": (lambda: q @ _t(k), 1),
        "gemm_pv": (lambda: p @ v, 1),
        "gemm_ptdo": (lambda: _t(p) @ do, 1),
        "gemm_dov": (lambda: do @ _t(v), 1),
        "gemm_dsk": (lambda: ds @ k, 1),
        "gemm_dstq": (lambda: _t(ds) @ q, 1),
        "softmax": (lambda: mx.softmax(s.astype(mx.float32) * scale, axis=-1).
                    astype(q.dtype), 0),
        "ds": (lambda:
               (p.astype(mx.float32) *
                (dp.astype(mx.float32) - delta[..., None])).astype(q.dtype), 0),
        "delta": (lambda:
                  (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1), 0),
        "composite_bwd":
            (lambda: composite_bwd(q, k, v, o, do, scale=scale), 5),
        "flash_lse": (lambda: flash_attn.row_logsumexp2(q, k, scale), 1),
        "flash_dq":
            (lambda: flash_attn.attention_dq(q, k, v, do, l2, delta, scale), 3),
        "flash_dkdv":
            (lambda: flash_attn.attention_dkdv(q, k, v, do, l2, delta, scale), 4
            ),
        "flash_bwd":
            (lambda: flash_attn.flash_attention_bwd(q, k, v, o, do, scale), 8),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, default=1536)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--heat", type=float, default=60.0)
    args = parser.parse_args()
    table = calls(args.tokens)
    keys = list(table)
    end = time.monotonic() + args.heat
    while time.monotonic() < end:
        batched_ms(table["mlx_fwd_bwd"][0], args.reps)
    times = {key: [] for key in keys}
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            times[key].append(batched_ms(table[key][0], args.reps))
    gemm_flop = 2.0 * args.tokens**2 * HEAD_DIM * HEADS
    rows = {}
    for key in keys:
        ms = statistics.median(times[key])
        gemms = table[key][1]
        rows[key] = {
            "ms": round(ms, 3),
            "ms_per_step": round(ms * BLOCKS, 1),
            "gemms": gemms,
            "tflops": round(gemms * gemm_flop / ms / 1e9, 1) if gemms else None,
            "rounds_ms": [round(t, 3) for t in times[key]],
        }
    bwd = rows["mlx_fwd_bwd"]["ms"] - rows["mlx_fwd"]["ms"]
    rows["mlx_bwd"] = {
        "ms": round(bwd, 3),
        "ms_per_step": round(bwd * BLOCKS, 1),
        "gemms": 5,
        "tflops": round(5 * gemm_flop / bwd / 1e9, 1),
    }
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True,
                            text=True,
                            check=True).stdout.strip()
    result = {
        "tokens": args.tokens,
        "heads": HEADS,
        "head_dim": HEAD_DIM,
        "rounds": args.rounds,
        "reps": args.reps,
        "mlx_sdpa_vjp_block": os.environ.get("MLX_SDPA_VJP_BLOCK", "default"),
        "mlx_version": mx.__version__,
        "commit": commit,
        "rows": rows,
    }
    for key, row in rows.items():
        print(f"{key:14s} {row['ms']:8.3f} ms  {row['ms_per_step']:6.1f} "
              f"ms/step  {row['tflops']} TFLOP/s")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
