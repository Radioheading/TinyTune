"""Cost of the attention dtype in klein training: fp32 vs bf16 SDPA.

In the int8 gc0 arm (as in stock mflux) the projections come out fp32, so
the double-stream attention runs ``scaled_dot_product_attention`` in fp32
and the single-stream one does too (bf16 q / k with fp32 v promote to
fp32). Times forward + backward (q / k / v gradients) of MLX's SDPA at the
joint sequence length for each dtype variant, round-robin, and multiplies
by the 25 blocks per step (an estimate: single-op times, no overlap).

Example: python benchmark/bench_sdpa_dtype.py --out sdpa.json
"""
import argparse
import json
import statistics

import mlx.core as mx
from bench_int8_gemm import time_ms

HEADS, HEAD_DIM, BLOCKS = 24, 128, 25
VARIANTS = {
    "fp32": (mx.float32, mx.float32),
    "qk_bf16_v_fp32": (mx.bfloat16, mx.float32),
    "bf16": (mx.bfloat16, mx.bfloat16),
}


def sdpa_call(tokens, qk_dtype, v_dtype):
    """A no-argument call evaluating SDPA's output and q / k / v grads."""
    shape = (1, HEADS, tokens, HEAD_DIM)
    q, k = (mx.random.normal(shape).astype(qk_dtype) for _ in range(2))
    v = mx.random.normal(shape).astype(v_dtype)

    def fn(q, k, v):
        return mx.fast.scaled_dot_product_attention(q,
                                                    k,
                                                    v,
                                                    scale=HEAD_DIM**-0.5)

    cot = mx.random.normal(shape).astype(fn(q, k, v).dtype)
    mx.eval(q, k, v, cot)
    return lambda: mx.vjp(fn, [q, k, v], [cot])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1536, 4608])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    calls = {
        (t, name): sdpa_call(t, *dtypes) for t in args.tokens
        for name, dtypes in VARIANTS.items()
    }
    keys = list(calls)
    times = {key: [] for key in keys}
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            times[key].append(time_ms(calls[key], args.reps))
    rows = {}
    for (tokens, name), t in times.items():
        ms = statistics.median(t)
        rows[f"{tokens}/{name}"] = {"ms": ms, "per_step_ms": BLOCKS * ms}
        print(
            f"{tokens:6d} {name:16s} {ms:7.2f} ms  x{BLOCKS} = "
            f"{BLOCKS * ms:7.1f} ms/step",
            flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": ("measured single op fwd + bwd; per-step is an "
                           "estimate (x25 blocks, no overlap)"),
                "mlx": mx.__version__,
                "rows": rows,
                "rounds_ms": {
                    f"{t}/{n}": v for (t, n), v in times.items()
                },
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
