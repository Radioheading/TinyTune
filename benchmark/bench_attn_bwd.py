"""Attention backward of tinytune.ops.attn_bwd vs MLX's SDPA VJP, single op.

Shape of one klein block at 512^2: B = 1, 24 heads, N = 1536, d = 128, bf16.
First the fused S / dP kernel (``probs_and_dscores``) is timed for each
``--tiles`` entry (median of ``--sweep-rounds``); the fastest tile is then
used for the whole backward in ``--rounds`` rounds alternating A B B A:
  mlx_fwd / mlx_fwd_bwd   ``mx.fast.scaled_dot_product_attention`` and its VJP
  ours_fwd / ours_fwd_bwd flash forward that keeps L, and this module's VJP
  sdp / delta / gemm3     the parts of ours_bwd
The backward of each = fwd_bwd - fwd. Batched timer (``--reps`` calls per
eval), ``--heat`` seconds of untimed calls first.

Example: python benchmark/bench_attn_bwd.py --out attn_bwd.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from bench_int8_gemm import batched_ms

from tinytune.ops import attn_bwd, flash_attn

HEADS, HEAD_DIM, BLOCKS = 24, 128, 25


def _stamp():
    return time.strftime("%H:%M:%S") + f"{time.time() % 1:.3f}"[1:]


def _inputs(tokens):
    mx.random.seed(0)
    shape = (1, HEADS, tokens, HEAD_DIM)
    q, k = (
        (mx.random.normal(shape) * 0.5).astype(mx.bfloat16) for _ in range(2))
    v, do = (mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2))
    mx.eval(q, k, v, do)
    return q, k, v, do


def _parse_tile(text):
    bm, bn, bk, nsg = (int(x) for x in text.split("x"))
    return {"BM": bm, "BN": bn, "BK": bk, "NSG": nsg}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, default=1536)
    parser.add_argument("--tiles",
                        nargs="+",
                        default=[
                            "64x64x64x4", "64x64x128x4", "128x64x64x8",
                            "64x128x64x8", "128x128x64x8", "32x64x128x2"
                        ],
                        help="BMxBNxBKxNSG of the fused S / dP kernel.")
    parser.add_argument("--sweep-rounds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--heat", type=float, default=30.0)
    args = parser.parse_args()

    q, k, v, do = _inputs(args.tokens)
    scale = HEAD_DIM**-0.5
    o, l2 = flash_attn.flash_attention_fwd(q, k, v, scale)
    delta = (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1)
    mx.eval(o, l2, delta)

    def mlx_sdpa(a, b, c):
        return mx.fast.scaled_dot_product_attention(a, b, c, scale=scale)

    end = time.monotonic() + args.heat
    while time.monotonic() < end:
        batched_ms(lambda: mx.vjp(mlx_sdpa, [q, k, v], [do]), args.reps)

    sweep_wall = [_stamp()]
    sweep = {}
    for _ in range(args.sweep_rounds):
        for text in args.tiles:
            tile = _parse_tile(text)
            sweep.setdefault(text, []).append(
                batched_ms(lambda tile=tile: attn_bwd.probs_and_dscores(
                    q, k, v, do, l2, delta, scale=scale, tile=tile),
                           args.reps))
    sweep_wall.append(_stamp())
    sweep_ms = {t: statistics.median(v) for t, v in sweep.items()}
    best = min(sweep_ms, key=sweep_ms.get)
    tile = _parse_tile(best)
    p, ds = attn_bwd.probs_and_dscores(q,
                                       k,
                                       v,
                                       do,
                                       l2,
                                       delta,
                                       scale=scale,
                                       tile=tile)
    mx.eval(p, ds)

    def ours(a, b, c):
        return attn_bwd.scaled_dot_product_attention(a, b, c, scale, tile=tile)

    calls = {
        "mlx_fwd":
            lambda: mlx_sdpa(q, k, v),
        "mlx_fwd_bwd":
            lambda: mx.vjp(mlx_sdpa, [q, k, v], [do]),
        "ours_fwd":
            lambda: flash_attn.flash_attention_fwd(q, k, v, scale),
        "ours_fwd_bwd":
            lambda: mx.vjp(ours, [q, k, v], [do]),
        "sdp":
            lambda: attn_bwd.probs_and_dscores(
                q, k, v, do, l2, delta, scale=scale, tile=tile),
        "delta":
            lambda: (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1),
        "gemm3":
            lambda: (p.swapaxes(-1, -2) @ do, ds.swapaxes(-1, -2) @ q, ds @ k),
    }
    keys = list(calls)
    times = {key: [] for key in keys}
    wall = [_stamp()]
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            times[key].append(batched_ms(calls[key], args.reps))
    wall.append(_stamp())
    ms = {key: statistics.median(t) for key, t in times.items()}
    ms["mlx_bwd"] = ms["mlx_fwd_bwd"] - ms["mlx_fwd"]
    ms["ours_bwd"] = ms["ours_fwd_bwd"] - ms["ours_fwd"]
    # The training step keeps MLX's forward cost plus ours: the change per
    # block is (ours_fwd + ours_bwd) - (mlx_fwd + mlx_bwd).
    ms["saving_per_block"] = ms["mlx_fwd_bwd"] - ms["ours_fwd_bwd"]
    result = {
        "status": "measured single ops, batched timer; per step = x 25 blocks "
                  "(estimate)",
        "tokens": args.tokens,
        "heads": HEADS,
        "head_dim": HEAD_DIM,
        "mlx": mx.__version__,
        "sweep_ms": sweep_ms,
        "sweep_rounds_ms": sweep,
        "sweep_window": sweep_wall,
        "best_tile": best,
        "ms": ms,
        "ms_per_step": {
            key: value * BLOCKS for key, value in ms.items()
        },
        "rounds_ms": times,
        "window": wall,
    }
    for key, value in sweep_ms.items():
        print(f"tile {key:14s} {value:7.3f} ms")
    for key, value in ms.items():
        print(f"{key:18s} {value:7.3f} ms  {value * BLOCKS:6.1f} ms/step")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
