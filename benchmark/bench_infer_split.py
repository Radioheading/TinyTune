"""Op-class split of one klein transformer forward at inference shapes (#18).

For the A arm (mflux bf16) and the O arm (int8 block linears), times as
single ops at ``--size`` (image tokens (size / 16)^2, 512 text tokens), bf16
activations as in mflux inference:
  linears     every block linear: bf16 ``x @ W.T`` (A) or
              ``Int8BaseLinear`` (O: quantize + int8 GEMM, its casts)
  attention   bf16 SDPA forward at the joint length, 25 blocks
Multiplied by the count per forward (estimates: single ops, no overlap).
The rest of a measured denoising step (2 forwards with CFG) is what these
leave: elementwise, embedders, the final layer and the scheduler.

Example: python benchmark/bench_infer_split.py --size 512 --out split.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from mlx import nn
from bench_int8_gemm import batched_ms

from tinytune import lora

HEADS, HEAD_DIM, TXT, DIM, FF = 24, 128, 512, 3072, 9216


def linears(img):
    """(name, count per forward, tokens, in, out) of every block linear."""
    joint = img + TXT
    return [
        ("double.qkv.img", 15, img, DIM, DIM),
        ("double.out.img", 5, img, DIM, DIM),
        ("double.ff_in.img", 5, img, DIM, 2 * FF),
        ("double.ff_out.img", 5, img, FF, DIM),
        ("double.qkv.txt", 15, TXT, DIM, DIM),
        ("double.out.txt", 5, TXT, DIM, DIM),
        ("double.ff_in.txt", 5, TXT, DIM, 2 * FF),
        ("double.ff_out.txt", 5, TXT, FF, DIM),
        ("single.qkv_mlp", 20, joint, DIM, 3 * DIM + 2 * FF),
        ("single.out", 20, joint, DIM + FF, DIM),
    ]


def build_calls(size):
    """(class, arm, name) -> (count per forward, call)."""
    img = (size // 16)**2
    calls = {}
    for name, count, m, k, n in linears(img):
        linear = nn.Linear(k, n, bias=False)
        linear.set_dtype(mx.bfloat16)
        int8 = lora.Int8BaseLinear(linear)
        x = mx.random.normal((1, m, k)).astype(mx.bfloat16)
        mx.eval(linear.parameters(), x)
        calls[("linears", "A", name)] = (count, lambda l=linear, x=x: l(x))
        calls[("linears", "O", name)] = (count, lambda l=int8, x=x: l(x))
    shape = (1, HEADS, img + TXT, HEAD_DIM)
    q, k, v = (mx.random.normal(shape).astype(mx.bfloat16) for _ in range(3))
    mx.eval(q, k, v)
    for arm in ("A", "O"):
        calls[("attention", arm,
               "sdpa")] = (25, lambda: mx.fast.scaled_dot_product_attention(
                   q, k, v, scale=HEAD_DIM**-0.5))
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--heat", type=float, default=60.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    calls = build_calls(args.size)
    keys = list(calls)
    heat_end = time.perf_counter() + args.heat
    while time.perf_counter() < heat_end:
        batched_ms(calls[("linears", "A", "single.qkv_mlp")][1], args.reps)
    window = [time.strftime("%H:%M:%S")]
    times = {key: [] for key in keys}
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            times[key].append(batched_ms(calls[key][1], args.reps))
    window.append(time.strftime("%H:%M:%S"))
    items, classes = {}, {}
    for (cls, arm, name), (count, _) in calls.items():
        ms = statistics.median(times[(cls, arm, name)])
        items[f"{arm}/{cls}/{name}"] = {"ms": ms, "count": count}
        classes[f"{arm}/{cls}"] = classes.get(f"{arm}/{cls}", 0.0) + count * ms
    for key, ms in sorted(classes.items()):
        print(f"{key:14s} {ms:8.1f} ms per forward", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "single ops x count per forward (estimates)",
                "size": args.size,
                "window": window,
                "classes_ms_per_forward": classes,
                "items": items,
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
