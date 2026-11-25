"""Time the W8A8G8 GEMMs against bf16 ``mx.matmul`` on klein linear shapes.

For each ``(M, K, N)`` it times, interleaved round by round so drift hits
every variant equally: forward ``x @ W.T`` (bf16 matmul, int8 GEMM alone,
quantize + int8 GEMM) and dX ``dY @ W`` (bf16 matmul, quantize with the
``s_w`` fold + int8 GEMM). Reports the median per variant. Run through the
GPU queue (``kind=t``) with gpustat recording.

Example: python benchmark/bench_int8_gemm.py --out results/int8_gemm.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx

from tinytune.ops import int8_gemm

# klein-base-4B at 512^2: 1024 image + 512 text tokens; (name, M, K, N).
KLEIN_512 = (
    ("d_img_qkv", 1024, 3072, 3072),
    ("d_img_ff_in", 1024, 3072, 18432),
    ("d_img_ff_out", 1024, 9216, 3072),
    ("d_txt_qkv", 512, 3072, 3072),
    ("s_qkv_mlp", 1536, 3072, 27648),
    ("s_out", 1536, 12288, 3072),
)


def time_ms(fn, reps):
    """Mean ms per call of ``fn`` over ``reps`` evaluated calls."""
    mx.eval(fn())
    mx.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


def batched_ms(fn, reps):
    """Mean ms per call of ``reps`` calls evaluated together (submit / sync
    overhead amortized, as in a training graph)."""
    mx.eval([fn() for _ in range(reps)])
    mx.synchronize()
    start = time.perf_counter()
    mx.eval([fn() for _ in range(reps)])
    mx.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


def bench_shape(m, k, n, rounds, reps):
    """Median ms of each variant for one shape."""
    x = mx.random.normal((m, k)).astype(mx.bfloat16)
    w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
    dy = mx.random.normal((m, n)).astype(mx.bfloat16)
    w_q, s_w = int8_gemm.quantize_rows(w)
    x_q, s_x = int8_gemm.quantize_rows(x)
    ones = mx.ones((k,), dtype=mx.float32)
    mx.eval(x, w, dy, w_q, s_w, x_q, s_x, ones)

    def fwd_int8_quant():
        q, s = int8_gemm.quantize_rows(x)
        return int8_gemm.gemm(q, w_q, s, s_w)

    def dx_int8_quant():
        g, s = int8_gemm.quantize_rows(dy, s_w)
        return int8_gemm.gemm(g, w_q, s, ones, transpose_b=False)

    variants = {
        "fwd_bf16": lambda: mx.matmul(x, w.T),
        "fwd_int8": lambda: int8_gemm.gemm(x_q, w_q, s_x, s_w),
        "fwd_int8_quant": fwd_int8_quant,
        "dx_bf16": lambda: mx.matmul(dy, w),
        "dx_int8_quant": dx_int8_quant,
    }
    times = {name: [] for name in variants}
    for _ in range(rounds):
        for name, fn in variants.items():
            times[name].append(time_ms(fn, reps))
    return {name: statistics.median(t) for name, t in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    rows = []
    for name, m, k, n in KLEIN_512:
        ms = bench_shape(m, k, n, args.rounds, args.reps)
        rows.append({"name": name, "M": m, "K": k, "N": n, "median_ms": ms})
        print(name,
              json.dumps({
                  v: round(t, 3) for v, t in ms.items()
              }),
              flush=True)
    result = {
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
