"""Module-level check of one mflux single-stream block against h200 (#18).

Feeds the inputs that ``dump_single_block.py`` recorded on h200 (diffusers,
bf16 trajectory, step 0) to mflux's ``Flux2SingleTransformerBlock`` with the
same bf16 weights, and compares every intermediate with a float64 numpy
reference of the block and with h200's tensors of the same name:
  proj.qkv / proj.mlp   ``to_qkv_mlp_proj`` output, columns [:9216] / [9216:]
  attn                  attention output (``to_out`` input [:3072])
  swiglu                ``silu(gate) * up`` (``to_out`` input [3072:])
  to_out                ``to_out`` output
  delta                 ``gate * to_out`` (block output minus its input)
  block                 block output (gated residual)
M5 runs: ``path`` stock (mflux ops) or fused (O of ``bench_infer.py``: fused
LN-modulate, unpack, gated residual, bf16 attention) x ``linears`` bf16,
int8 ``to_qkv_mlp_proj`` or both int8 (``lora.Int8BaseLinear``, the
inference path) x ``stream`` dtype of the residual input: bf16 as recorded,
or fp32 as in mflux inference (latents are fp32).

Per intermediate it prints RMS(run - f64) / RMS(f64), the error against the
same path's bf16-linear run (h200's ``rms_ratio_vs_bf16`` definition) and
the ratio of that to h200's; the first ratio > 2 is the divergence.

Example: python benchmark/single_block_io_m5.py --io block19.safetensors \
    --weights block19_weights.safetensors --out block19_m5.json
"""
import argparse
import json

import mlx.core as mx
import numpy as np
from mflux.models.flux2.model.flux2_transformer.single_transformer_block import (
    Flux2SingleTransformerBlock,)
from mlx import nn

from tinytune import lora

DIM, HEADS, HEAD_DIM, MLP = 3072, 24, 128, 9216
QKV = 3 * DIM
NAMES = ("proj.qkv", "proj.mlp", "attn", "swiglu", "to_out", "delta", "block")
H200_RUNS = {"bf16": "bf16", "qkv": "int8_qkv_mlp", "both": "int8_both"}


class _Recorder(nn.Module):
    """Linear that keeps its last input and output."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.seen = None

    def __call__(self, x):
        y = self.linear(x)
        self.seen = (x, y)
        return y


def _np(x, dtype=np.float32):
    """``[tokens, cols]`` numpy copy (float32 holds bf16 / fp32 exactly)."""
    return np.asarray(x.astype(mx.float32),
                      dtype=dtype).reshape(-1, x.shape[-1])


def intermediates(proj, to_out_in, to_out, block_in, block_out):
    """{name: float32 [tokens, cols]} from the recorded tensors."""
    proj, to_out_in = _np(proj), _np(to_out_in)
    return {
        "proj.qkv": proj[:, :QKV],
        "proj.mlp": proj[:, QKV:],
        "attn": to_out_in[:, :DIM],
        "swiglu": to_out_in[:, DIM:],
        "to_out": _np(to_out),
        "delta": _np(block_out) - _np(block_in, np.float64),
        "block": _np(block_out),
    }


def _matmul_t(x, w, chunk=2048):
    """``x @ w.T`` summed in float64, stored float32, for an MLX ``w``
    converted ``chunk`` rows at a time (all of it in float64 is 680 MB)."""
    out = np.empty((x.shape[0], w.shape[0]), dtype=np.float32)
    for i in range(0, w.shape[0], chunk):
        out[:, i:i + chunk] = x @ _np(w[i:i + chunk], np.float64).T
    return out


def reference(inputs, weights):
    """Float64 block (diffusers / mflux math) on the MLX ``inputs`` /
    ``weights``. Returns float32 copies of the intermediates."""
    f64 = lambda t: _np(t, np.float64)  # pylint: disable=unnecessary-lambda-assignment
    hidden, mod, rope = inputs
    x = f64(hidden)
    shift, scale, gate = (f64(t) for t in mod)
    cos, sin = (f64(t) for t in rope)
    wq, wk = (f64(weights[f"attn.norm_{t}.weight"])[0] for t in "qk")
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu)**2).mean(-1, keepdims=True)
    h = (x - mu) / np.sqrt(var + 1e-6) * (1 + scale) + shift
    proj = _matmul_t(h, weights["attn.to_qkv_mlp_proj.weight"])
    q, k, v = (proj[:, i * DIM:(i + 1) * DIM].astype(np.float64).reshape(
        -1, HEADS, HEAD_DIM) for i in range(3))

    def norm_rope(t, w):
        t = t / np.sqrt((t * t).mean(-1, keepdims=True) + 1e-5) * w
        re, im = t[..., 0::2], t[..., 1::2]
        c, s = cos[:, None, :], sin[:, None, :]
        out = np.empty_like(t)
        out[..., 0::2] = re * c - im * s
        out[..., 1::2] = im * c + re * s
        return out

    q, k = norm_rope(q, wq), norm_rope(k, wk)
    attn = np.empty((x.shape[0], HEADS, HEAD_DIM))
    for i in range(HEADS):
        s = q[:, i] @ k[:, i].T / np.sqrt(HEAD_DIM)
        p = np.exp(s - s.max(-1, keepdims=True))
        attn[:, i] = (p / p.sum(-1, keepdims=True)) @ v[:, i]
    attn = attn.reshape(-1, DIM)
    up = proj[:, QKV:]
    g = up[:, :MLP].astype(np.float64)
    swiglu = g / (1 + np.exp(-g)) * up[:, MLP:]
    to_out = _matmul_t(np.concatenate([attn, swiglu], -1),
                       weights["attn.to_out.weight"])
    delta = gate * to_out
    out = {
        "proj.qkv": proj[:, :QKV],
        "proj.mlp": up,
        "attn": attn,
        "swiglu": swiglu,
        "to_out": to_out,
        "delta": delta,
        "block": x + delta,
    }
    return {n: v.astype(np.float32) for n, v in out.items()}


def _sumsq(a, rows=128):
    return sum(
        float(np.sum(np.square(a[i:i + rows], dtype=np.float64)))
        for i in range(0, a.shape[0], rows))


def rms(a):
    return (_sumsq(a) / a.size)**0.5


def rel(a, b, rows=128):
    """RMS(a - b) / RMS(b), in float64 a few rows at a time."""
    num = sum(
        _sumsq(a[i:i + rows].astype(np.float64) - b[i:i + rows])
        for i in range(0, a.shape[0], rows))
    den = _sumsq(b)
    assert den > 0, "reference is all zeros"
    return (num / den)**0.5


def make_block(weights, path, linears):
    """mflux single block with ``weights``; ``linears`` in {bf16, qkv, both}."""
    block = Flux2SingleTransformerBlock(DIM, HEADS, HEAD_DIM, mlp_ratio=3.0)
    block.load_weights(list(weights.items()))
    if path == "fused":
        block.__class__ = lora.FusedNormModSingleBlock
        block.attn.__class__ = lora.FusedUnpackParallelSelfAttention
        block.attn.bf16_attention = True
    int8 = {
        "bf16": (),
        "qkv": ("to_qkv_mlp_proj",),
        "both": ("to_qkv_mlp_proj", "to_out")
    }[linears]
    for name in ("to_qkv_mlp_proj", "to_out"):
        linear = getattr(block.attn, name)
        if name in int8:
            linear = lora.Int8BaseLinear(linear)
        setattr(block.attn, name, _Recorder(linear))
    mx.eval(block.parameters())
    return block


def run_m5(weights, inputs, path, linears, stream):
    """Intermediates of one M5 run."""
    hidden, (shift, scale, gate), rope = inputs
    if stream == "fp32":
        hidden = hidden.astype(mx.float32)
    block = make_block(weights, path, linears)
    out = block(hidden, (shift, scale, gate), rope)
    proj_in, proj = block.attn.to_qkv_mlp_proj.seen
    to_out_in, to_out = block.attn.to_out.seen
    mx.eval(out, proj, to_out_in, to_out, proj_in)
    got = intermediates(proj, to_out_in, to_out, hidden, out)
    dtypes = {
        "hidden": str(hidden.dtype),
        "proj_in": str(proj_in.dtype),
        "proj": str(proj.dtype),
        "to_out_in": str(to_out_in.dtype),
        "block": str(out.dtype)
    }
    return got, dtypes


def load_inputs(io):
    """(hidden, (shift, scale, gate), (cos, sin)) in mflux layout."""
    hidden = io["input.hidden_states"]
    mod = io["input.temb_mod"].reshape(1, 1, -1)
    shift, scale, gate = mx.split(mod, 3, axis=-1)
    cos, sin = io["input.image_rotary_emb.0"], io["input.image_rotary_emb.1"]
    # diffusers repeats each frequency twice; mflux keeps one per pair.
    for t in (cos, sin):
        assert mx.array_equal(t[:, 0::2], t[:, 1::2]), "unexpected RoPE layout"
    return hidden, (shift, scale, gate), (cos[:, 0::2], sin[:, 0::2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--io", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    io = mx.load(args.io)
    weights = {
        k: v for k, v in mx.load(args.weights).items() if k.startswith("attn.")
    }
    assert sorted(weights) == [
        "attn.norm_k.weight", "attn.norm_q.weight", "attn.to_out.weight",
        "attn.to_qkv_mlp_proj.weight"
    ], sorted(mx.load(args.weights))
    inputs = load_inputs(io)

    ref = reference(inputs, weights)

    def h200(run):
        return intermediates(io[f"{run}.attn.to_qkv_mlp_proj.out"],
                             io[f"{run}.attn.to_out.in"],
                             io[f"{run}.attn.to_out.out"], inputs[0],
                             io[f"{run}.block.out0"]), None

    groups = {"h200": lambda lin: h200(H200_RUNS[lin])}
    for path in ("stock", "fused"):
        for stream in ("bf16", "fp32"):
            groups[f"m5-{path}-{stream}"] = (lambda lin, p=path, s=stream:
                                             run_m5(weights, inputs, p, lin, s))
    # Runs are compared as they come; only the group's bf16 run is kept.
    table, dtypes = {}, {}
    for group, run in groups.items():
        base = {}
        for lin in ("bf16", "qkv", "both"):
            got, dtypes[f"{group}/{lin}"] = run(lin)
            table[f"{group}/{lin}"] = {
                n: {
                    "vs_f64": rel(got[n], ref[n]),
                    "vs_bf16": rel(got[n], base[n]) if base else None,
                } for n in NAMES
            }
            base = base or got
            mx.clear_cache()
        del base
    for key, row in table.items():
        theirs = table["h200/" + key.rsplit("/", 1)[1]]
        for n in NAMES:
            a, b = row[n]["vs_bf16"], theirs[n]["vs_bf16"]
            row[n]["vs_h200"] = None if a is None or not b else a / b
    ref_rms = {n: rms(ref[n]) for n in NAMES}

    print(f"{'run':24s}" + "".join(f"{n:>22s}" for n in NAMES))
    print(f"{'f64 RMS':24s}" + "".join(f"{ref_rms[n]:22.4g}" for n in NAMES))
    for key, row in table.items():
        cells = []
        for n in NAMES:
            c = row[n]
            s = f"{c['vs_f64']:.4f}"
            if c["vs_bf16"] is not None:
                s += f"/{c['vs_bf16']:.4f}"
            if c["vs_h200"] is not None:
                s += f"/{c['vs_h200']:.1f}x"
            cells.append(f"{s:>22s}")
        first = next((n for n in NAMES if (row[n]["vs_h200"] or 0) > 2), None)
        print(f"{key:24s}" + "".join(cells) + f"  first>2x: {first}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "ref_rms": ref_rms,
            "table": table,
            "dtypes": dtypes
        },
                  f,
                  indent=1)


if __name__ == "__main__":
    main()
