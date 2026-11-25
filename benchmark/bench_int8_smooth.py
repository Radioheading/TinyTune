"""Kernel cost of SmoothQuant on the W8A8G8 GEMMs (PI #10).

SmoothQuant computes ``(x / s) @ (W * s).T``; ``W * s`` is quantized
offline, so only the runtime side can cost anything:
  forward  A: quantize_rows(x) + GEMM; B: quantize_rows(x, col_scale=1/s)
           (the divide fused into the quantization kernel) + GEMM,
  dX       A: GEMM epilogue column scale all ones (current);
           B: the same slot carries 1/s[k] (no kernel change).
Times A and B (and bf16 ``mx.matmul`` for reference) in A B B A order per
round on the shapes of ``bench_int8_group``; cold GPU, kernel level.

Example: python benchmark/bench_int8_smooth.py --out smooth.json
"""
import argparse
import json
import statistics

import mlx.core as mx
from bench_int8_gemm import time_ms
from bench_int8_group import SHAPES

from tinytune.ops import int8_gemm


def _variants(m, k, n):
    x = mx.random.normal((m, k)).astype(mx.bfloat16)
    w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
    dy = mx.random.normal((m, n)).astype(mx.bfloat16)
    inv_s = mx.random.uniform(0.25, 4.0, (k,))
    w_q, s_w = int8_gemm.quantize_rows(w)
    ones = mx.ones((k,), dtype=mx.float32)
    mx.eval(x, w, dy, inv_s, w_q, s_w, ones)

    def fwd(col_scale):
        q, s = int8_gemm.quantize_rows(x, col_scale)
        return int8_gemm.gemm(q, w_q, s, s_w)

    def dx(col):
        g, s = int8_gemm.quantize_rows(dy, s_w)
        return int8_gemm.gemm(g, w_q, s, col, transpose_b=False)

    return {
        "fwd/bf16": lambda: mx.matmul(x, w.T),
        "fwd/A": lambda: fwd(None),
        "fwd/B": lambda: fwd(inv_s),
        "dx/bf16": lambda: mx.matmul(dy, w),
        "dx/A": lambda: dx(ones),
        "dx/B": lambda: dx(inv_s),
    }


def bench(shape, rounds, reps):
    """Median ms per variant over A B B A rounds."""
    variants = _variants(*shape)
    times = {name: [] for name in variants}
    order = ("bf16", "A", "B", "B", "A", "bf16")
    for _ in range(rounds):
        for path in ("fwd", "dx"):
            for arm in order:
                name = f"{path}/{arm}"
                times[name].append(time_ms(variants[name], reps))
    return {name: statistics.median(t) for name, t in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1536, 8704])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    rows = []
    for m in args.tokens:
        for name, k, n in SHAPES:
            ms = bench((m, k, n), args.rounds, args.reps)
            ratio = {
                p: {
                    "B_over_A": ms[f"{p}/B"] / ms[f"{p}/A"],
                    "A_vs_bf16": ms[f"{p}/bf16"] / ms[f"{p}/A"],
                    "B_vs_bf16": ms[f"{p}/bf16"] / ms[f"{p}/B"]
                } for p in ("fwd", "dx")
            }
            rows.append({
                "name": name,
                "M": m,
                "K": k,
                "N": n,
                "median_ms": ms,
                "ratios": ratio
            })
            print(name, m, json.dumps(ratio), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "measured, cold GPU, kernel level",
                "mlx": mx.__version__,
                "rounds": args.rounds,
                "reps": args.reps,
                "rows": rows
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
