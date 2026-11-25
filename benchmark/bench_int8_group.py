"""Kernel cost of per-(token, K-group) int8 scales versus bf16 (PI #10).

For each shape and group size it times forward ``x @ W.T`` and dX
``dY @ W``, both including the activation / dY quantization, plus the
forward GEMM alone. ``group`` 0 is the per-token format (one scale per
row); otherwise the left operand has one scale per row and ``group``
columns of the contraction dimension (``tinytune.quant``). Variants are
timed in A B B A order within each round (the order reverses every round)
so drift hits all of them equally; the GPU is not pre-heated, so these
are cold-GPU kernel numbers.

Example: python benchmark/bench_int8_group.py --out results/int8_group_cost.json
"""
import argparse
import json
import statistics

import mlx.core as mx
from bench_int8_gemm import time_ms

from tinytune.ops import int8_gemm

# (name, K, N) of klein-base-4B linears; M is the token count.
SHAPES = (("ff_in_3072_9216", 3072, 9216), ("s_qkv_mlp", 3072, 27648),
          ("s_out", 12288, 3072))


def _variants(m, k, n, groups):
    x = mx.random.normal((m, k)).astype(mx.bfloat16)
    w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
    dy = mx.random.normal((m, n)).astype(mx.bfloat16)
    w_q, s_w = int8_gemm.quantize_rows(w)
    ones = mx.ones((k,), dtype=mx.float32)
    mx.eval(x, w, dy, w_q, s_w, ones)
    out = {
        "bf16/fwd": lambda: mx.matmul(x, w.T),
        "bf16/dx": lambda: mx.matmul(dy, w),
    }
    for g in groups:
        group = g or None
        x_q, s_x = int8_gemm.quantize_rows(x, group=group)
        mx.eval(x_q, s_x)

        def fwd_gemm(x_q=x_q, s_x=s_x, group=group):
            return int8_gemm.gemm(x_q, w_q, s_x, s_w, group=group)

        def fwd(group=group):
            q, s = int8_gemm.quantize_rows(x, group=group)
            return int8_gemm.gemm(q, w_q, s, s_w, group=group)

        def dx(group=group):
            q, s = int8_gemm.quantize_rows(dy, s_w, group=group)
            return int8_gemm.gemm(q,
                                  w_q,
                                  s,
                                  ones,
                                  transpose_b=False,
                                  group=group)

        out[f"g{g}/fwd_gemm"] = fwd_gemm
        out[f"g{g}/fwd"] = fwd
        out[f"g{g}/dx"] = dx
    return out


def bench(shape, groups, rounds, reps):
    """Median ms per variant and speedups over bf16."""
    variants = _variants(*shape, groups)
    names = list(variants)
    times = {name: [] for name in names}
    for r in range(rounds):
        for name in names if r % 2 == 0 else reversed(names):
            times[name].append(time_ms(variants[name], reps))
    ms = {name: statistics.median(t) for name, t in times.items()}
    speedup = {}
    for g in groups:
        speedup[f"g{g}/fwd_gemm"] = ms["bf16/fwd"] / ms[f"g{g}/fwd_gemm"]
        speedup[f"g{g}/fwd"] = ms["bf16/fwd"] / ms[f"g{g}/fwd"]
        speedup[f"g{g}/dx"] = ms["bf16/dx"] / ms[f"g{g}/dx"]
    return ms, speedup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1536, 8704])
    parser.add_argument("--groups",
                        type=int,
                        nargs="+",
                        default=[0, 512, 256, 128])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    rows = []
    for m in args.tokens:
        for name, k, n in SHAPES:
            ms, speedup = bench((m, k, n), args.groups, args.rounds, args.reps)
            rows.append({
                "name": name,
                "M": m,
                "K": k,
                "N": n,
                "median_ms": ms,
                "speedup_vs_bf16": speedup
            })
            print(name,
                  m,
                  json.dumps({
                      v: round(s, 3) for v, s in speedup.items()
                  }),
                  flush=True)
    result = {
        "status": "measured, cold GPU, kernel level",
        "mlx": mx.__version__,
        "rounds": args.rounds,
        "reps": args.reps,
        "tile": int8_gemm.TILE,
        "rows": rows
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
