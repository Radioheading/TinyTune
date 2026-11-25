"""Single-op timing of the fused elementwise kernels against the stock ops.

For each shape it times forward and forward + backward (outputs and input
gradients evaluated together, so MLX cannot prune the forward). Variants
run in A B B A order per round, the order reversing every round.

Example: python benchmark/bench_fused.py --out results/fused_ops.json
"""
import argparse
import json
import statistics

import mlx.core as mx
from bench_int8_gemm import time_ms

from tinytune.ops import fused

# klein single block (H 24, D 128, F 9216): 512^2 txt2img (1536 tokens) and
# 1024^2 edit (8704 tokens). attn is bf16 from SDPA's bf16 query; mlp_hidden
# is fp32 like the base linear output in the model.
SHAPES = (("t2i_512", 1536), ("edit_1024", 8704))
H, D, F = 24, 128, 9216


def _cases(tokens, attn_dtype, mlp_dtype):
    attn = mx.random.normal((1, H, tokens, D)).astype(attn_dtype)
    mlp = (3 * mx.random.normal((1, tokens, 2 * F))).astype(mlp_dtype)
    cot = mx.random.normal(
        (1, tokens, H * D + F)).astype(mx.result_type(attn, mlp))
    mx.eval(attn, mlp, cot)

    def fwd_bwd(fn):
        return lambda: mx.vjp(fn, [attn, mlp], [cot])

    return {
        "stock/fwd": lambda: fused.swiglu_concat_reference(attn, mlp),
        "fused/fwd": lambda: fused.swiglu_concat(attn, mlp),
        "stock/fwd_bwd": fwd_bwd(fused.swiglu_concat_reference),
        "fused/fwd_bwd": fwd_bwd(fused.swiglu_concat),
    }


def bench(tokens, attn_dtype, mlp_dtype, rounds, reps):
    """Median ms per variant and fused speedups."""
    cases = _cases(tokens, attn_dtype, mlp_dtype)
    names = list(cases)
    times = {name: [] for name in names}
    for r in range(rounds):
        for name in names if r % 2 == 0 else reversed(names):
            times[name].append(time_ms(cases[name], reps))
    ms = {name: statistics.median(t) for name, t in times.items()}
    return ms, {
        "fwd": ms["stock/fwd"] / ms["fused/fwd"],
        "fwd_bwd": ms["stock/fwd_bwd"] / ms["fused/fwd_bwd"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    rows = []
    dtypes = {"bf16": mx.bfloat16, "fp32": mx.float32}
    for name, tokens in SHAPES:
        for attn_name, mlp_name in (("bf16", "fp32"), ("bf16", "bf16")):
            ms, speedup = bench(tokens, dtypes[attn_name], dtypes[mlp_name],
                                args.rounds, args.reps)
            rows.append({
                "op": "swiglu_concat",
                "shape": name,
                "tokens": tokens,
                "attn_dtype": attn_name,
                "mlp_dtype": mlp_name,
                "median_ms": ms,
                "speedup": speedup
            })
            print(name,
                  attn_name,
                  mlp_name,
                  json.dumps({
                      k: round(v, 3) for k, v in ms.items()
                  }),
                  json.dumps({
                      k: round(v, 2) for k, v in speedup.items()
                  }),
                  flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "measured, kernel level",
                "mlx": mx.__version__,
                "rounds": args.rounds,
                "reps": args.reps,
                "rows": rows
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
