"""Rank the stock elementwise groups of a klein single-stream block.

Times forward + backward (outputs and input gradients evaluated together)
of each group of stock mflux ops at the single block's shapes and the
dtypes seen in training (fp32 residual stream and base-linear outputs, bf16
q / k after the norm), ranking which group to fuse first:
  ln_mod        LayerNorm (no affine) + ``(1 + scale) * n + shift``
  qk_norm_rope  RMSNorm of q and k in fp32, cast, RoPE (fp32 inside)
  swiglu_concat attention transpose + SwiGLU + concat
  gated_resid   ``h + gate * attn_out``
Runs the groups round-robin (order reversing every round).

Example: python benchmark/bench_block_elementwise.py --tokens 1536 --out x.json
"""
import argparse
import json
import statistics

import mlx.core as mx
from mlx import nn
from bench_int8_gemm import time_ms
from mflux.models.flux.model.flux_transformer.common.attention_utils import AttentionUtils

from tinytune.ops import fused

DIM, HEADS, HEAD_DIM, FF = 3072, 24, 128, 9216


def _groups(tokens):
    m = tokens
    h = mx.random.normal((1, m, DIM))
    shift, scale, gate = (0.1 * mx.random.normal((1, 1, DIM)) for _ in range(3))
    q, k = (mx.random.normal((1, HEADS, m, HEAD_DIM)) for _ in range(2))
    angles = mx.random.uniform(0, 6.28, (m, HEAD_DIM // 2))
    cos, sin = mx.cos(angles), mx.sin(angles)
    attn = mx.random.normal((1, HEADS, m, HEAD_DIM))
    mlp = 3 * mx.random.normal((1, m, 2 * FF))
    y = mx.random.normal((1, m, DIM))
    norm = nn.LayerNorm(DIM, eps=1e-6, affine=False)
    norm_q, norm_k = nn.RMSNorm(HEAD_DIM), nn.RMSNorm(HEAD_DIM)
    mx.eval(h, shift, scale, gate, q, k, cos, sin, attn, mlp, y)

    def ln_mod(h):
        return (1 + scale) * norm(h) + shift

    def qk_norm_rope(q, k):
        q = norm_q(q.astype(mx.float32)).astype(mx.bfloat16)
        k = norm_k(k.astype(mx.float32)).astype(mx.bfloat16)
        return AttentionUtils.apply_rope_bshd(q, k, cos, sin)

    def gated_resid(h, y):
        return h + gate * y

    cases = {
        "ln_mod": (ln_mod, [h]),
        "qk_norm_rope": (qk_norm_rope, [q, k]),
        "swiglu_concat": (fused.swiglu_concat_reference, [attn, mlp]),
        "gated_resid": (gated_resid, [h, y]),
    }
    out = {}
    for name, (fn, args) in cases.items():
        outs = fn(*args)
        outs = list(outs) if isinstance(outs, tuple) else [outs]
        cots = [mx.random.normal(o.shape).astype(o.dtype) for o in outs]
        mx.eval(cots)
        out[name] = (lambda fn=fn, args=args, cots=cots: mx.vjp(fn, args, cots))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, default=1536)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    groups = _groups(args.tokens)
    names = list(groups)
    times = {name: [] for name in names}
    for r in range(args.rounds):
        for name in names if r % 2 == 0 else reversed(names):
            times[name].append(time_ms(groups[name], args.reps))
    ms = {name: statistics.median(t) for name, t in times.items()}
    print(json.dumps({k: round(v, 3) for k, v in ms.items()}), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "measured, stock ops, fwd + bwd per single block",
                "tokens": args.tokens,
                "mlx": mx.__version__,
                "fwd_bwd_ms": ms,
                "rounds_ms": times
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
