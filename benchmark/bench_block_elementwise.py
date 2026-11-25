"""Elementwise cost per klein training step, stock vs fused, by group.

Times forward + backward (outputs and input gradients evaluated together)
of each elementwise group of the double- and single-stream blocks at
klein-4B shapes and the dtypes seen in the int8 gc0 arm (fp32 residual
stream and base-linear outputs, bf16 modulation), and multiplies by the
group's count per step (5 double blocks, 20 single blocks) to rank what is
left after the fusions of ``tinytune.lora.set_fusions``. Groups:
  ln_mod        LayerNorm (no affine) + ``(1 + scale) * n + shift``
  qk_norm_rope  q / k RMSNorm in fp32 + RoPE, from the head-transposed view
                of the projection (double: text and image, then the concat)
  swiglu_concat attention transpose + SwiGLU + concat (single)
  swiglu        SwiGLU of the feed-forward (double, image and text)
  gated_resid   ``h + gate * y``
  joint_concat  concat of the text and image v and the split of the
                attention output (double; not fused)
  proj_split    single block: split of the to_qkv_mlp_proj output into
                head-transposed q / k / v and the mlp half, made contiguous
                as the fused kernels read them, and the gradient assembled
                back (the copies a strided-reading kernel would avoid)
  attn_core     single block, to_qkv_mlp_proj output to to_out input with
                bf16 attention: split + norm_rope + SDPA + swiglu_concat
                (stock column: the swiglu_norm_rope path) vs
                unpack_single_proj + SDPA + attn_concat (fused column)
  unpack_concat attn_core's fused column without the SDPA (the
                elementwise part of the current single-block attention)
  linear_glue   per base linear with LoRA: x fp32 -> bf16 for the int8
                GEMM, its bf16 output -> fp32, ``base + scale * lora``, and
                in the backward the casts back and the dX sum (not fused;
                the int8 quantize and GEMMs are not included)
Runs the groups round-robin (order reversing every round). Per-step totals
are estimates: single-op times summed, no overlap with other kernels.

Example: python benchmark/bench_block_elementwise.py --out elem.json
"""
import argparse
import json
import statistics

import mlx.core as mx
from mlx import nn
from bench_int8_gemm import batched_ms, time_ms
from mflux.models.flux.model.flux_transformer.common.attention_utils import AttentionUtils

from tinytune.ops import fused

DIM, HEADS, HEAD_DIM, FF = 3072, 24, 128, 9216
DOUBLE_BLOCKS, SINGLE_BLOCKS = 5, 20
EPS_LN, EPS_RMS = 1e-6, 1e-5
LORA_SCALE = 1.0


def _normal(shape, dtype=mx.float32):
    return mx.random.normal(shape).astype(dtype)


def _heads(t, m):
    """Head-transposed view ``[1, H, m, D]`` of a ``[1, m, H * D]`` slice."""
    return mx.transpose(mx.reshape(t, (1, m, HEADS, HEAD_DIM)), (0, 2, 1, 3))


def _rope(m):
    angles = mx.random.uniform(0, 6.28, (m, HEAD_DIM // 2))
    return mx.cos(angles), mx.sin(angles)


def _mods():
    return tuple(_normal((1, 1, DIM), mx.bfloat16) * 0.1 for _ in range(3))


def _ln_mod(m):
    h = _normal((1, m, DIM))
    shift, scale, _ = _mods()
    norm = nn.LayerNorm(DIM, eps=EPS_LN, affine=False)
    return ((lambda h: (1 + scale) * norm(h) + shift),
            (lambda h: fused.ln_modulate(h, shift, scale, eps=EPS_LN)), [h])


def _gated(m):
    h, y = _normal((1, m, DIM)), _normal((1, m, DIM))
    gate = _mods()[2]
    return ((lambda h, y: h + gate * y),
            (lambda h, y: fused.gated_residual(h, gate, y)), [h, y])


def _stock_norm_rope(q, k, weight, cos, sin, *, out_dtype):
    """Stock: RMSNorm in fp32, cast to ``out_dtype``, RoPE (fp32 inside)."""
    q, k = (mx.fast.rms_norm(t.astype(mx.float32), weight,
                             EPS_RMS).astype(out_dtype) for t in (q, k))
    return AttentionUtils.apply_rope_bshd(q, k, cos, sin)


def _fused_norm_rope(q, k, weight, cos, sin, *, out_dtype):
    return tuple(
        fused.norm_rope(t, weight, cos, sin, eps=EPS_RMS, out_dtype=out_dtype)
        for t in (q, k))


def _qk_single(m):
    """q / k of the single block: fp32 projection, bf16 out (stock dtype)."""
    qkv = _normal((1, m, 3 * DIM))
    weight = mx.ones((HEAD_DIM,))
    cos, sin = _rope(m)

    def make(norm_rope):

        def fn(qkv):
            q, k, _ = mx.split(qkv, 3, axis=-1)
            return norm_rope(_heads(q, m),
                             _heads(k, m),
                             weight,
                             cos,
                             sin,
                             out_dtype=mx.bfloat16)

        return fn

    return make(_stock_norm_rope), make(_fused_norm_rope), [qkv]


def _qk_double(m_img, m_txt):
    """Text and image q / k (fp32 throughout, as stock), joint concat."""
    img, txt = _normal((1, m_img, 2 * DIM)), _normal((1, m_txt, 2 * DIM))
    weight = mx.ones((HEAD_DIM,))
    cos, sin = _rope(m_txt + m_img)

    def make(norm_rope):

        def fn(img, txt):
            parts = []
            for x, m, rows in ((txt, m_txt, slice(0, m_txt)),
                               (img, m_img, slice(m_txt, None))):
                q, k = (_heads(t, m) for t in mx.split(x, 2, axis=-1))
                parts.append(
                    norm_rope(q,
                              k,
                              weight,
                              cos[rows],
                              sin[rows],
                              out_dtype=mx.float32))
            return tuple(mx.concatenate([t, i], axis=2) for t, i in zip(*parts))

        return fn

    return make(_stock_norm_rope), make(_fused_norm_rope), [img, txt]


def _swiglu_concat(m):
    attn, mlp = _normal((1, HEADS, m, HEAD_DIM)), 3 * _normal((1, m, 2 * FF))
    return fused.swiglu_concat_reference, fused.swiglu_concat, [attn, mlp]


def _proj_split(m):
    proj = _normal((1, m, 3 * DIM + 2 * FF))

    def fn(proj):
        q, k, v, mlp = mx.split(proj, [DIM, 2 * DIM, 3 * DIM], axis=-1)
        return tuple(
            mx.contiguous(t)
            for t in (_heads(q, m), _heads(k, m), _heads(v, m), mlp))

    return fn, None, [proj]


def _attn_core(m):
    proj = _normal((1, m, 3 * DIM + 2 * FF))
    weight = mx.ones((HEAD_DIM,))
    cos, sin = _rope(m)

    def sdpa(q, k, v):
        return mx.fast.scaled_dot_product_attention(q,
                                                    k,
                                                    v,
                                                    scale=HEAD_DIM**-0.5)

    def split_path(proj):
        qkv, mlp = mx.split(proj, [3 * DIM], axis=-1)
        q, k, v = (_heads(t, m) for t in mx.split(qkv, 3, axis=-1))
        q, k = _fused_norm_rope(q, k, weight, cos, sin, out_dtype=mx.bfloat16)
        return fused.swiglu_concat(sdpa(q, k, v.astype(mx.bfloat16)), mlp)

    def unpack_path(proj):
        q, k, v, gated = fused.unpack_single_proj(proj,
                                                  weight,
                                                  weight,
                                                  cos,
                                                  sin,
                                                  heads=HEADS,
                                                  eps=EPS_RMS,
                                                  qk_dtype=mx.bfloat16,
                                                  v_dtype=mx.bfloat16)
        return fused.attn_concat(sdpa(q, k, v), gated)

    return split_path, unpack_path, [proj]


def _unpack_concat(m):
    """unpack_single_proj + attn_concat without the SDPA (v stands in for
    the attention output; q / k get their own cotangents)."""
    proj = _normal((1, m, 3 * DIM + 2 * FF))
    weight = mx.ones((HEAD_DIM,))
    cos, sin = _rope(m)

    def fn(proj):
        q, k, v, gated = fused.unpack_single_proj(proj,
                                                  weight,
                                                  weight,
                                                  cos,
                                                  sin,
                                                  heads=HEADS,
                                                  eps=EPS_RMS,
                                                  qk_dtype=mx.bfloat16,
                                                  v_dtype=mx.bfloat16)
        return fused.attn_concat(v, gated), q, k

    return fn, None, [proj]


def _swiglu(m):
    return fused.swiglu_reference, fused.swiglu, [3 * _normal((1, m, 2 * FF))]


def _joint_concat(m_img, m_txt):
    v_img = _heads(_normal((1, m_img, DIM)), m_img)
    v_txt = _heads(_normal((1, m_txt, DIM)), m_txt)
    out = _normal((1, m_txt + m_img, DIM))

    def fn(v_img, v_txt, out):
        return (mx.concatenate([v_txt, v_img],
                               axis=2), out[:, :m_txt], out[:, m_txt:])

    return fn, None, [v_img, v_txt, out]


def _linear_glue(m, k, n):
    """Elementwise work around one LoRA'd int8 base linear (no GEMMs)."""
    x = _normal((m, k))
    y = _normal((m, n), mx.bfloat16)
    lora_out = _normal((m, n))

    def fn(x, y, lora_out):
        # x feeds the int8 GEMM (bf16) and the LoRA GEMM (fp32): the
        # backward casts one gradient back and sums the two.
        return x.astype(
            mx.bfloat16), x, y.astype(mx.float32) + LORA_SCALE * lora_out

    return fn, None, [x, y, lora_out]


def groups(m_img, m_txt):
    """name -> (count per step, stock fn, fused fn or None, inputs)."""
    m = m_img + m_txt
    d, s = DOUBLE_BLOCKS, SINGLE_BLOCKS
    specs = {
        "single.ln_mod": (s, _ln_mod(m)),
        "single.qk_norm_rope": (s, _qk_single(m)),
        "single.swiglu_concat": (s, _swiglu_concat(m)),
        "single.proj_split": (s, _proj_split(m)),
        "single.attn_core": (s, _attn_core(m)),
        "single.unpack_concat": (s, _unpack_concat(m)),
        "single.gated_resid": (s, _gated(m)),
        "single.linear_glue.qkv_mlp": (s, _linear_glue(m, DIM,
                                                       3 * DIM + 2 * FF)),
        "single.linear_glue.out": (s, _linear_glue(m, DIM + FF, DIM)),
        "double.ln_mod.img": (2 * d, _ln_mod(m_img)),
        "double.ln_mod.txt": (2 * d, _ln_mod(m_txt)),
        "double.qk_norm_rope": (d, _qk_double(m_img, m_txt)),
        "double.swiglu.img": (d, _swiglu(m_img)),
        "double.swiglu.txt": (d, _swiglu(m_txt)),
        "double.gated_resid.img": (2 * d, _gated(m_img)),
        "double.gated_resid.txt": (2 * d, _gated(m_txt)),
        "double.joint_concat": (d, _joint_concat(m_img, m_txt)),
    }
    for stream, tokens in (("img", m_img), ("txt", m_txt)):
        # q, k, v, out (3072 -> 3072), ff in (3072 -> 18432), ff out.
        specs[f"double.linear_glue.attn.{stream}"] = (4 * d,
                                                      _linear_glue(
                                                          tokens, DIM, DIM))
        specs[f"double.linear_glue.ff_in.{stream}"] = (d,
                                                       _linear_glue(
                                                           tokens, DIM, 2 * FF))
        specs[f"double.linear_glue.ff_out.{stream}"] = (d,
                                                        _linear_glue(
                                                            tokens, FF, DIM))
    return {
        name: (count, stock, fused_fn, args)
        for name, (count, (stock, fused_fn, args)) in specs.items()
    }


def vjp_closure(fn, args):
    """A no-argument call evaluating ``fn``'s outputs and input gradients."""
    outs = fn(*args)
    outs = list(outs) if isinstance(outs, tuple) else [outs]
    cots = [mx.random.normal(o.shape).astype(o.dtype) for o in outs]
    mx.eval(args, cots)
    return lambda: mx.vjp(fn, args, cots)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--img-tokens", type=int, default=1024)
    parser.add_argument("--txt-tokens", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--timer",
                        choices=("sync", "batched"),
                        default="sync",
                        help="sync: eval + sync every call; batched: --reps "
                        "calls per eval.")
    args = parser.parse_args()
    timer = {"sync": time_ms, "batched": batched_ms}[args.timer]
    specs = groups(args.img_tokens, args.txt_tokens)
    calls = {}
    for name, (_, stock, fused_fn, inputs) in specs.items():
        calls[(name, "stock")] = vjp_closure(stock, inputs)
        if fused_fn is not None:
            calls[(name, "fused")] = vjp_closure(fused_fn, inputs)
    keys = list(calls)
    times = {key: [] for key in keys}
    for r in range(args.rounds):
        for key in keys if r % 2 == 0 else reversed(keys):
            times[key].append(timer(calls[key], args.reps))
    rows = {}
    for name, (count, _, fused_fn, _) in specs.items():
        stock_ms = statistics.median(times[(name, "stock")])
        now_ms = (statistics.median(times[(name, "fused")])
                  if fused_fn is not None else stock_ms)
        rows[name] = {
            "count_per_step": count,
            "stock_ms": stock_ms,
            "fused_ms": now_ms if fused_fn is not None else None,
            "stock_per_step_ms": count * stock_ms,
            "now_per_step_ms": count * now_ms,
        }
    for name, row in sorted(rows.items(),
                            key=lambda kv: -kv[1]["now_per_step_ms"]):
        print(
            f"{name:32s} x{row['count_per_step']:3d} stock "
            f"{row['stock_per_step_ms']:7.1f} now "
            f"{row['now_per_step_ms']:7.1f} ms/step",
            flush=True)
    totals = {
        k: sum(r[k] for r in rows.values())
        for k in ("stock_per_step_ms", "now_per_step_ms")
    }
    print(json.dumps({k: round(v, 1) for k, v in totals.items()}), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": ("measured single ops, fwd + bwd; per-step totals "
                           "are estimates (count x median, no overlap)"),
                "img_tokens": args.img_tokens,
                "txt_tokens": args.txt_tokens,
                "mlx": mx.__version__,
                "groups": rows,
                "totals_ms": totals,
                "rounds_ms": {
                    f"{n}/{v}": t for (n, v), t in times.items()
                },
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
