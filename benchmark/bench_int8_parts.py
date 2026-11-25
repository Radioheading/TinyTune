"""int8 forward / dX of the headline step split into quantize and GEMM.

For each base-linear shape of ``bench_step_split`` times, as single ops
after ``--heat`` seconds: the quantize of x (forward) and of dY (dX), and the
int8 GEMM with its addend epilogue in each layout, two ways: ``sync``
evaluates and synchronizes every call (as the other single-op benchmarks
do), ``batched`` evaluates ``--reps`` calls together, so per-call submit /
sync overhead is amortized as in the training graph. Reports ms, the GEMM's
int8 TOPS (2 M K N per call) and the quantize's GB/s (input read + codes
written), and the per-step sums (x count; estimates, no overlap).

Example: python benchmark/bench_int8_parts.py --out parts.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from bench_int8_gemm import time_ms
from bench_step_split import DX_SKIPPED, LINEARS

from tinytune.ops import int8_gemm


def batched_ms(fn, reps):
    """Mean ms per call of ``reps`` calls evaluated together."""
    mx.eval([fn() for _ in range(reps)])
    mx.synchronize()
    start = time.perf_counter()
    mx.eval([fn() for _ in range(reps)])
    mx.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


def part_calls(m, k, n, dtype):
    """{part: (call, work)}; work is ops for GEMMs, bytes for quantizes."""
    x, dy = mx.random.normal((m, k)).astype(dtype), mx.random.normal(
        (m, n)).astype(dtype)
    w_q, s_w = int8_gemm.quantize_rows(
        mx.random.normal((n, k)).astype(mx.bfloat16))
    codes, s_x = int8_gemm.quantize_rows(x)
    g, s_g = int8_gemm.quantize_rows(dy, s_w)
    add_y, add_x = mx.zeros((m, n), dtype=dtype), mx.zeros((m, k), dtype=dtype)
    ones = mx.ones((k,), dtype=mx.float32)
    mx.eval(x, dy, w_q, s_w, codes, s_x, g, s_g, add_y, add_x)
    size = 4 if dtype == mx.float32 else 2
    return {
        "quant_fwd": (lambda: int8_gemm.quantize_rows(x), m * k * (size + 1)),
        "gemm_fwd": (lambda: int8_gemm.gemm(
            codes, w_q, s_x, s_w, addend=add_y, out_dtype=dtype), 2 * m * k * n
                    ),
        "quant_dx":
            (lambda: int8_gemm.quantize_rows(dy, s_w), m * n * (size + 1)),
        "gemm_dx": (lambda: int8_gemm.gemm(
            g, w_q, s_g, ones, transpose_b=False, addend=add_x, out_dtype=dtype
        ), 2 * m * k * n),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--heat", type=float, default=30.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    calls = {}
    for name, count, m, k, n, dtype in LINEARS:
        for part, (call, work) in part_calls(m, k, n, dtype).items():
            skipped = DX_SKIPPED.get(name, 0) if part.endswith("dx") else 0
            calls[(name, part)] = (count - skipped, call, work)
    keys = list(calls)
    start = time.perf_counter()
    while time.perf_counter() - start < args.heat:
        for key in keys:
            mx.eval(calls[key][1]())
    timers = {"sync": time_ms, "batched": batched_ms}
    times = {(key, t): [] for key in keys for t in timers}
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            for t, timer in timers.items():
                times[(key, t)].append(timer(calls[key][1], args.reps))
    rows, totals = {}, {}
    for (name, part), (count, _, work) in calls.items():
        row = {"count": count}
        for t in timers:
            ms = statistics.median(times[((name, part), t)])
            # ops / ms / 1e9 = TOPS for GEMMs; bytes / ms / 1e6 = GB/s.
            rate = work / ms / (1e9 if part.startswith("gemm") else 1e6)
            row[t] = {"ms": ms, "rate": rate}
            totals[f"{part}/{t}"] = totals.get(f"{part}/{t}", 0.0) + count * ms
        rows[f"{name}/{part}"] = row
        unit = "TOPS" if part.startswith("gemm") else "GB/s"
        print(
            f"{name:20s} {part:9s} x{count:2d} sync {row['sync']['ms']:7.3f} "
            f"ms {row['sync']['rate']:6.1f} {unit}, batched "
            f"{row['batched']['ms']:7.3f} ms {row['batched']['rate']:6.1f} "
            f"{unit}",
            flush=True)
    print(json.dumps({k: round(v, 1) for k, v in totals.items()}), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": ("measured single ops after heat; per-step sums "
                           "are estimates (x count)"),
                "mlx": mx.__version__,
                "rows": rows,
                "per_step_ms": totals,
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
