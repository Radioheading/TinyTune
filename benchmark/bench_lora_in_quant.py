"""LoRA ``x @ A`` / ``dY @ B.T`` in the quantize pass vs separate (#3).

For each LoRA'd block linear of the 60-layer klein config
(``examples/dreambooth/mflux_klein_base4b_512_60.json``) times, batched:
  fwd separate   quantize_rows(x [* inv_s]) + x @ A
  fwd fused      quantize_rows_lora(x, A)
  bwd separate   quantize_rows(dY, s_w) + dY @ B.T
  bwd fused      quantize_rows_lora(dY, B.T, s_w)
in A B B A order per round, after ``--heat`` seconds of untimed cycling.
Prints ms per call, ms per step (x count) and GB/s of the x / dY read; the
timed window's wall stamps go to the JSON for the gpustat clock.

Example: python benchmark/bench_lora_in_quant.py --out lq.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from bench_int8_gemm import batched_ms

from tinytune.ops import int8_gemm

RANK = 16
IMG, TXT, DIM, FF = 1024, 512, 3072, 9216
F32, BF16 = mx.float32, mx.bfloat16
# (name, count per step, tokens, in, out, x / dY dtype); bf16 attention
# makes the double to_out input bf16.
LINEARS = [
    ("double.qkv.img", 15, IMG, DIM, DIM, F32),
    ("double.out.img", 5, IMG, DIM, DIM, BF16),
    ("single.qkv_mlp", 20, IMG + TXT, DIM, 3 * DIM + 2 * FF, F32),
    ("single.out", 20, IMG + TXT, DIM + FF, DIM, F32),
]


def calls(max_regs):
    """{(linear, direction, arm): (count, bytes read, fn)}."""
    out = {}
    for name, count, m, k, n, dtype in LINEARS:
        x = mx.random.normal((m, k)).astype(dtype)
        dy = mx.random.normal((m, n)).astype(dtype)
        a = (mx.random.normal((k, RANK)) * 0.02).astype(dtype)
        b = (mx.random.normal((RANK, n)) * 0.02).astype(dtype)
        _, s_w = int8_gemm.quantize_rows(
            mx.random.normal((n, k)).astype(mx.bfloat16))
        mx.eval(x, dy, a, b, s_w)

        def fwd_sep(x=x, a=a):
            return int8_gemm.quantize_rows(x) + (x @ a,)

        def fwd_fused(x=x, a=a):
            return int8_gemm.quantize_rows_lora(x, a, max_regs=max_regs)

        def bwd_sep(dy=dy, b=b, s_w=s_w):
            return int8_gemm.quantize_rows(dy, s_w) + (dy @ b.T,)

        def bwd_fused(dy=dy, b=b, s_w=s_w):
            return int8_gemm.quantize_rows_lora(dy, b.T, s_w, max_regs=max_regs)

        e = x.itemsize
        out[(name, "fwd", "sep")] = (count, m * k * e, fwd_sep)
        out[(name, "fwd", "fused")] = (count, m * k * e, fwd_fused)
        out[(name, "bwd", "sep")] = (count, m * n * e, bwd_sep)
        out[(name, "bwd", "fused")] = (count, m * n * e, bwd_fused)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--heat", type=float, default=60.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--max-regs", type=int, default=48)
    args = parser.parse_args()
    mx.random.seed(0)
    table = calls(args.max_regs)
    end = time.time() + args.heat
    while time.time() < end:
        for _, _, fn in table.values():
            mx.eval(fn())
    times = {key: [] for key in table}
    start = time.time()
    for r in range(args.rounds):
        for name, _, _, _, _, _ in LINEARS:
            for d in ("fwd", "bwd"):
                order = ("sep", "fused", "fused", "sep")
                for arm in order if r % 2 == 0 else order[::-1]:
                    key = (name, d, arm)
                    times[key].append(batched_ms(table[key][2], args.reps))
    stop = time.time()
    rows, total = [], {}
    for (name, d, arm), (count, nbytes, _) in table.items():
        ms = statistics.median(times[(name, d, arm)])
        rows.append({
            "linear": name,
            "dir": d,
            "arm": arm,
            "ms": round(ms, 4),
            "count": count,
            "ms_per_step": round(ms * count, 3),
            "gbps": round(nbytes / ms / 1e6, 1)
        })
        total[f"{d}.{arm}"] = round(total.get(f"{d}.{arm}", 0) + ms * count, 3)
        print(f"{name:16s} {d} {arm:5s} {ms:8.4f} ms x {count:2d} = "
              f"{ms * count:6.2f} ms/step {nbytes / ms / 1e6:6.1f} GB/s")
    saved = total["fwd.sep"] + total["bwd.sep"] - total["fwd.fused"] - total[
        "bwd.fused"]
    print("totals ms/step", total, "saved", round(saved, 2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows": rows,
                "totals_ms_per_step": total,
                "saved_ms_per_step": round(saved, 3),
                "max_regs": args.max_regs,
                "window": [start, stop]
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
