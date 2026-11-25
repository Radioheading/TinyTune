"""Split one klein LoRA training step of the headline int8 arm by op class.

The arm is ``int8_baseline.py --fused --bf16-attention`` (int8 gc0, 512^2:
1024 image + 512 text tokens). Each class is timed as single ops at klein
shapes and dtypes, then multiplied by its count per step:
  int8_fwd      quantize x + int8 GEMM with the LoRA output as addend
  int8_dx       quantize dY + int8 dX GEMM with the LoRA dX as addend
  lora          LoRA branch: (x @ A) @ B forward; dh, dA, dB, dx backward
  attn_fwd      bf16 SDPA forward (25 blocks, 1536 joint tokens)
  attn_bwd      SDPA forward + backward minus the forward
  elementwise   the fused elementwise kernels left (and the joint concat)
  optimizer     AdamW update of every LoRA factor
Embedders, modulation, the final layer, the loss and the eval sync points
are not timed: they are what is left when the sum is compared with the
measured step. First ``--heat`` seconds cycle all ops untimed so the GPU
sits at a sustained clock; the timed window's wall stamps go to the JSON
so the gpustat clock can be matched with the step's.

Example: python benchmark/bench_step_split.py --out split.json
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from mlx import optimizers
from bench_block_elementwise import groups as elementwise_groups
from bench_int8_gemm import batched_ms, time_ms

from tinytune.ops import int8_gemm

IMG, TXT, RANK, HEADS, HEAD_DIM = 1024, 512, 16, 24, 128
DIM, FF = 3072, 9216
F32, BF16 = mx.float32, mx.bfloat16

# (name, count per step, tokens, in, out, input dtype). Double blocks: 5,
# single: 20. bf16 attention makes the to_out / to_add_out inputs bf16;
# the single to_out input (attention bf16 concat SwiGLU fp32) stays fp32.
LINEARS = [
    ("double.qkv.img", 15, IMG, DIM, DIM, F32),
    ("double.out.img", 5, IMG, DIM, DIM, BF16),
    ("double.ff_in.img", 5, IMG, DIM, 2 * FF, F32),
    ("double.ff_out.img", 5, IMG, FF, DIM, F32),
    ("double.qkv.txt", 15, TXT, DIM, DIM, F32),
    ("double.out.txt", 5, TXT, DIM, DIM, BF16),
    ("double.ff_in.txt", 5, TXT, DIM, 2 * FF, F32),
    ("double.ff_out.txt", 5, TXT, FF, DIM, F32),
    ("single.qkv_mlp", 20, IMG + TXT, DIM, 3 * DIM + 2 * FF, F32),
    ("single.out", 20, IMG + TXT, DIM + FF, DIM, F32),
]
# Block 0's q / k / v (image and text) see only frozen inputs, so autodiff
# never evaluates their dX.
DX_SKIPPED = {"double.qkv.img": 3, "double.qkv.txt": 3}
# Elementwise groups of bench_block_elementwise that the fusions left; the
# per-linear glue groups are fused into int8_fwd / int8_dx now, and with the
# projection unpacked (``--fused`` since 6d30bfc) the single block's split,
# norm + RoPE and SwiGLU + concat are the one unpack_concat group
# (attn_core would count its SDPA twice).
ELEMENTWISE_SKIP = ("linear_glue", "single.qk_norm_rope",
                    "single.swiglu_concat", "single.proj_split",
                    "single.attn_core")


def _normal(shape, dtype=F32):
    return mx.random.normal(shape).astype(dtype)


def linear_calls(m, k, n, dtype):
    """int8 forward / dX and LoRA forward / backward calls of one linear."""
    x, cot = _normal((m, k), dtype), _normal((m, n), dtype)
    w_q, s_w = int8_gemm.quantize_rows(_normal((n, k), BF16))
    a, b = _normal((k, RANK)) * 0.02, _normal((RANK, n)) * 0.02
    lora_out, lora_dx = _normal((m, n), dtype), _normal((m, k), dtype)
    ones = mx.ones((k,), dtype=F32)
    mx.eval(x, cot, w_q, s_w, a, b, lora_out, lora_dx)

    def fwd():
        codes, s_x = int8_gemm.quantize_rows(x)
        return int8_gemm.gemm(codes,
                              w_q,
                              s_x,
                              s_w,
                              addend=lora_out,
                              out_dtype=dtype)

    def dx():
        g, s_g = int8_gemm.quantize_rows(cot, s_w)
        return int8_gemm.gemm(g,
                              w_q,
                              s_g,
                              ones,
                              transpose_b=False,
                              addend=lora_dx,
                              out_dtype=dtype)

    def lora():
        # As lora._lora_int8_linear: the backward recomputes x @ A.
        ac, bc = a.astype(dtype), b.astype(dtype)
        out = mx.matmul(mx.matmul(x, ac), bc)
        d_h = mx.matmul(cot, bc.T)
        return (out, mx.matmul(x.T, d_h), mx.matmul(mx.matmul(x, ac).T,
                                                    cot), mx.matmul(d_h, ac.T))

    return {"int8_fwd": fwd, "int8_dx": dx, "lora": lora}


def attention_calls(tokens):
    """bf16 SDPA forward and forward + backward at one joint length."""
    shape = (1, HEADS, tokens, HEAD_DIM)
    q, k, v, cot = (_normal(shape, BF16) for _ in range(4))
    mx.eval(q, k, v, cot)

    def sdpa(q, k, v):
        return mx.fast.scaled_dot_product_attention(q,
                                                    k,
                                                    v,
                                                    scale=HEAD_DIM**-0.5)

    return (lambda: sdpa(q, k, v)), (lambda: mx.vjp(sdpa, [q, k, v], [cot]))


def optimizer_call():
    """One AdamW update of LoRA factors shaped like the 100 linears."""
    params, grads = {}, {}
    for name, count, _, k, n, _ in LINEARS:
        for i in range(count):
            for key, shape in (("a", (k, RANK)), ("b", (RANK, n))):
                params[f"{name}.{i}.{key}"] = _normal(shape) * 0.02
                grads[f"{name}.{i}.{key}"] = _normal(shape) * 1e-3
    opt = optimizers.AdamW(learning_rate=1e-4)
    opt.init(params)
    mx.eval(params, grads, opt.state)

    def update():
        return opt.apply_gradients(grads, params), opt.state

    return update


def build_calls():
    """(class, item) -> (count per step, call)."""
    calls = {}
    for name, count, m, k, n, dtype in LINEARS:
        for cls, fn in linear_calls(m, k, n, dtype).items():
            n_calls = count - DX_SKIPPED.get(name,
                                             0) if cls == "int8_dx" else count
            calls[(cls, name)] = (n_calls, fn)
    fwd, fwd_bwd = attention_calls(IMG + TXT)
    calls[("attn_fwd", "sdpa")] = (25, fwd)
    calls[("attn_fwd_bwd", "sdpa")] = (25, fwd_bwd)
    for name, (count, stock, fused_fn, args) in elementwise_groups(IMG,
                                                                   TXT).items():
        if any(s in name for s in ELEMENTWISE_SKIP):
            continue
        fn = fused_fn or stock
        outs = fn(*args)
        outs = list(outs) if isinstance(outs, tuple) else [outs]
        cots = [mx.random.normal(o.shape).astype(o.dtype) for o in outs]
        mx.eval(args, cots)
        calls[("elementwise", name)] = (
            count, lambda fn=fn, args=args, cots=cots: mx.vjp(fn, args, cots))
    calls[("optimizer", "adamw")] = (1, optimizer_call())
    return calls


def _stamp():
    return time.strftime("%H:%M:%S") + f"{time.time() % 1:.3f}"[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--heat", type=float, default=60.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--timer",
                        choices=("sync", "batched"),
                        default="sync",
                        help="sync: eval + sync every call (overstates small "
                        "ops by ~0.2 ms each); batched: --reps calls per eval.")
    args = parser.parse_args()
    timer = {"sync": time_ms, "batched": batched_ms}[args.timer]
    calls = build_calls()
    keys = list(calls)
    start = time.perf_counter()
    while time.perf_counter() - start < args.heat:
        for key in keys:
            mx.eval(calls[key][1]())
    window = [_stamp()]
    times = {key: [] for key in keys}
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            times[key].append(timer(calls[key][1], args.reps))
    window.append(_stamp())
    items = {}
    classes = {}
    for (cls, name), (count, _) in calls.items():
        ms = statistics.median(times[(cls, name)])
        items[f"{cls}/{name}"] = {"ms": ms, "count": count}
        classes[cls] = classes.get(cls, 0.0) + count * ms
    classes["attn_bwd"] = classes.pop("attn_fwd_bwd") - classes["attn_fwd"]
    for cls, ms in sorted(classes.items(), key=lambda kv: -kv[1]):
        print(f"{cls:12s} {ms:7.1f} ms/step", flush=True)
    print(f"sum {sum(classes.values()):.1f} ms/step", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": ("measured single ops after heat; per-step class "
                           "sums are estimates (median x count, no overlap)"),
                "mlx": mx.__version__,
                "timer": args.timer,
                "window": window,
                "classes_ms_per_step": classes,
                "sum_ms_per_step": sum(classes.values()),
                "items": items,
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
