"""LoRA'd int8 linear with the rank-16 products in the GEMM epilogues vs
fed in as MLX addends (``tinytune.lora._lora_int8_linear``).

For each base-linear shape of the headline int8 step (``bench_step_split``)
times forward + backward (x, A, B gradients) of the whole fused LoRA linear
in both modes, A B B A within each round (A = addend, B = epilogue), and
multiplies by the count per step (an estimate: single ops, no overlap).
``--heat`` seconds of both modes run first.

Example: python benchmark/bench_lora_epilogue.py --out lepi.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from bench_int8_gemm import time_ms
from bench_step_split import LINEARS, RANK

from tinytune import lora
from tinytune.ops import int8_gemm


def lora_linear_calls(m, k, n, dtype):
    """{"addend" | "epilogue": call} for one shape, same inputs."""
    x = mx.random.normal((m, k)).astype(dtype)
    cot = mx.random.normal((m, n)).astype(dtype)
    a = mx.random.normal((k, RANK)) * 0.02
    b = mx.random.normal((RANK, n)) * 0.02
    w_q, s_w = int8_gemm.quantize_rows(
        mx.random.normal((n, k)).astype(mx.bfloat16))
    inv_s = mx.ones((k,), dtype=mx.float32)
    seed = mx.zeros((1,), dtype=mx.uint32)
    mx.eval(x, cot, a, b, w_q, s_w)
    calls = {}
    for mode, epilogue in (("addend", False), ("epilogue", True)):
        fn = lora._lora_int8_linear(False, False, 1.0, epilogue)  # pylint: disable=protected-access

        def call(fn=fn):
            return mx.vjp(lambda x, a, b: fn(x, a, b, w_q, s_w, inv_s, seed),
                          [x, a, b], [cot])

        calls[mode] = call
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--heat", type=float, default=30.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    shapes = {
        name: (count, lora_linear_calls(m, k, n, dtype))
        for name, count, m, k, n, dtype in LINEARS
    }
    start = time.perf_counter()
    while time.perf_counter() - start < args.heat:
        for _, calls in shapes.values():
            for call in calls.values():
                mx.eval(call())
    times = {
        (name, mode): [] for name in shapes for mode in ("addend", "epilogue")
    }
    for _ in range(args.rounds):
        for name, (_, calls) in shapes.items():
            for mode in ("addend", "epilogue", "epilogue", "addend"):
                times[(name, mode)].append(time_ms(calls[mode], args.reps))
    rows, totals = {}, {"addend": 0.0, "epilogue": 0.0}
    for name, (count, _) in shapes.items():
        ms = {mode: statistics.median(times[(name, mode)]) for mode in totals}
        rows[name] = {
            "count": count,
            **ms, "speedup": ms["addend"] / ms["epilogue"]
        }
        for mode in totals:
            totals[mode] += count * ms[mode]
        print(
            f"{name:20s} x{count:2d} addend {ms['addend']:6.3f} epilogue "
            f"{ms['epilogue']:6.3f} ms  {rows[name]['speedup']:.3f}x",
            flush=True)
    print(json.dumps({k: round(v, 1) for k, v in totals.items()}), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": ("measured single op fwd + bwd, A B B A per round; "
                           "per-step totals are estimates (x count)"),
                "mlx": mx.__version__,
                "rows": rows,
                "per_step_ms": totals,
                "rounds_ms": {
                    f"{n}/{m}": t for (n, m), t in times.items()
                },
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
