"""int8 GEMM throughput for one tile configuration, plus a square ceiling.

Times (batched: ``--reps`` calls evaluated together) the int8 GEMM with the
fp32 addend epilogue of the headline step on the two single-stream shapes,
forward and dX layouts, with the tile given by ``--tile BM,BN,BK,NSG,SWZ``;
and, as a practical ceiling, the same kernel and bf16 ``mx.matmul`` on a
``--square``^3 problem. One configuration per process, so a tile the MPP
compiler rejects fails only its own run.

Example: python benchmark/bench_int8_tile.py --tile 128,128,128,8,8 --out t.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from bench_int8_parts import batched_ms

from tinytune.ops import int8_gemm

# (name, M, K, N): single-stream to_qkv_mlp_proj and to_out at 512^2.
SHAPES = (("single.qkv_mlp", 1536, 3072, 27648), ("single.out", 1536, 12288,
                                                  3072))


def gemm_calls(m, k, n, tile):
    """Forward and dX int8 GEMM calls (fp32 addend, fp32 out) for a tile."""
    x, dy = mx.random.normal((m, k)), mx.random.normal((m, n))
    w_q, s_w = int8_gemm.quantize_rows(
        mx.random.normal((n, k)).astype(mx.bfloat16))
    codes, s_x = int8_gemm.quantize_rows(x)
    g, s_g = int8_gemm.quantize_rows(dy, s_w)
    add_y, add_x = mx.zeros((m, n)), mx.zeros((m, k))
    ones = mx.ones((k,))
    mx.eval(w_q, s_w, codes, s_x, g, s_g, add_y, add_x, ones)
    return {
        "fwd":
            lambda: int8_gemm.gemm(codes,
                                   w_q,
                                   s_x,
                                   s_w,
                                   tile=tile,
                                   addend=add_y,
                                   out_dtype=mx.float32),
        "dx":
            lambda: int8_gemm.gemm(g,
                                   w_q,
                                   s_g,
                                   ones,
                                   transpose_b=False,
                                   tile=tile,
                                   addend=add_x,
                                   out_dtype=mx.float32),
    }


def square_calls(size, tile):
    """int8 GEMM (bf16 out) and bf16 ``mx.matmul`` on ``size``^3."""
    a = mx.random.normal((size, size)).astype(mx.bfloat16)
    b = mx.random.normal((size, size)).astype(mx.bfloat16)
    a_q, s_a = int8_gemm.quantize_rows(a)
    b_q, s_b = int8_gemm.quantize_rows(b)
    mx.eval(a, b, a_q, s_a, b_q, s_b)
    return {
        "int8": lambda: int8_gemm.gemm(a_q, b_q, s_a, s_b, tile=tile),
        "bf16_mlx": lambda: mx.matmul(a, b.T),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--tile", required=True, help="BM,BN,BK,NSG,SWZ")
    parser.add_argument("--square", type=int, default=4096)
    parser.add_argument("--heat", type=float, default=10.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    tile = dict(
        zip(("BM", "BN", "BK", "NSG", "SWZ"),
            (int(v) for v in args.tile.split(","))))
    calls, ops = {}, {}
    for name, m, k, n in SHAPES:
        for layout, call in gemm_calls(m, k, n, tile).items():
            calls[f"{name}/{layout}"], ops[
                f"{name}/{layout}"] = call, 2 * m * k * n
    for kind, call in square_calls(args.square, tile).items():
        calls[f"square{args.square}/{kind}"] = call
        ops[f"square{args.square}/{kind}"] = 2 * args.square**3
    keys = list(calls)
    start = time.perf_counter()
    while time.perf_counter() - start < args.heat:
        for key in keys:
            mx.eval(calls[key]())
    times = {key: [] for key in keys}
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            times[key].append(batched_ms(calls[key], args.reps))
    rows = {}
    for key in keys:
        ms = statistics.median(times[key])
        rows[key] = {"ms": ms, "tops": ops[key] / ms / 1e9}
        print(
            f"{args.tile:18s} {key:24s} {ms:7.3f} ms {rows[key]['tops']:6.1f} "
            "TOPS",
            flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "measured single ops, batched timing",
                "mlx": mx.__version__,
                "tile": tile,
                "rows": rows,
                "rounds_ms": times,
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
