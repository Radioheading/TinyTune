"""Single-op timing of the fused elementwise kernels against the stock ops.

For each op and shape it times forward and forward + backward (outputs and
input gradients evaluated together, so MLX cannot prune the forward).
Variants run in A B B A order per round, the order reversing every round.
  swiglu_concat  attention transpose + SwiGLU + concat of a single block
  norm_rope      q and k RMSNorm (fp32) + cast + RoPE, stock as in mflux

Example: python benchmark/bench_fused.py --out fused.json
"""
import argparse
import json
import statistics

import mlx.core as mx
from mlx import nn
from bench_int8_gemm import time_ms
from mflux.models.flux.model.flux_transformer.common.attention_utils import AttentionUtils

from tinytune.ops import fused

# klein single block (H 24, D 128, F 9216): 512^2 txt2img (1536 tokens) and
# 1024^2 edit (8704 tokens). attn is bf16 from SDPA's bf16 query; mlp_hidden
# and q / k are fp32 like the base linear outputs in the model.
SHAPES = (("t2i_512", 1536), ("edit_1024", 8704))
H, D, F = 24, 128, 9216


def _variants(stock, fast, primals, cots):
    mx.eval(primals, cots)

    def fwd_bwd(fn):
        return lambda: mx.vjp(fn, primals, cots)

    return {
        "stock/fwd": lambda: stock(*primals),
        "fused/fwd": lambda: fast(*primals),
        "stock/fwd_bwd": fwd_bwd(stock),
        "fused/fwd_bwd": fwd_bwd(fast),
    }


def swiglu_concat_cases(tokens, attn_dtype, mlp_dtype):
    """Stock vs fused single-block ``to_out`` input."""
    attn = mx.random.normal((1, H, tokens, D)).astype(attn_dtype)
    mlp = (3 * mx.random.normal((1, tokens, 2 * F))).astype(mlp_dtype)
    cot = mx.random.normal(
        (1, tokens, H * D + F)).astype(mx.result_type(attn, mlp))
    return _variants(fused.swiglu_concat_reference, fused.swiglu_concat,
                     [attn, mlp], [cot])


def norm_rope_cases(tokens, x_dtype, out_dtype):
    """Stock vs fused q / k RMSNorm + RoPE (both tensors, as in a block)."""
    q, k = (
        mx.random.normal((1, H, tokens, D)).astype(x_dtype) for _ in range(2))
    angles = mx.random.uniform(0, 6.28, (tokens, D // 2))
    cos, sin = mx.cos(angles), mx.sin(angles)
    norm_q, norm_k = nn.RMSNorm(D, eps=1e-5), nn.RMSNorm(D, eps=1e-5)

    def stock(q, k):
        q = norm_q(q.astype(mx.float32)).astype(out_dtype)
        k = norm_k(k.astype(mx.float32)).astype(out_dtype)
        return AttentionUtils.apply_rope_bshd(q, k, cos, sin)

    def fast(q, k):
        return (fused.norm_rope(q,
                                norm_q.weight,
                                cos,
                                sin,
                                eps=1e-5,
                                out_dtype=out_dtype),
                fused.norm_rope(k,
                                norm_k.weight,
                                cos,
                                sin,
                                eps=1e-5,
                                out_dtype=out_dtype))

    cots = [mx.random.normal(q.shape).astype(out_dtype) for _ in range(2)]
    return _variants(stock, fast, [q, k], cots)


def bench(cases, rounds, reps):
    """Median ms per variant and fused speedups."""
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


OPS = {
    "swiglu_concat":
        (swiglu_concat_cases, (("bf16", "fp32"), ("bf16", "bf16"))),
    "norm_rope": (norm_rope_cases, (("fp32", "bf16"), ("bf16", "bf16"))),
}
DTYPES = {"bf16": mx.bfloat16, "fp32": mx.float32}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ops", nargs="+", default=list(OPS), choices=OPS)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    rows = []
    for op in args.ops:
        make_cases, dtype_pairs = OPS[op]
        for name, tokens in SHAPES:
            for in_dtype, other_dtype in dtype_pairs:
                cases = make_cases(tokens, DTYPES[in_dtype],
                                   DTYPES[other_dtype])
                ms, speedup = bench(cases, args.rounds, args.reps)
                rows.append({
                    "op": op,
                    "shape": name,
                    "tokens": tokens,
                    "dtypes": [in_dtype, other_dtype],
                    "median_ms": ms,
                    "speedup": speedup
                })
                print(op,
                      name,
                      in_dtype,
                      other_dtype,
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
