"""Fused elementwise kernels for the FLUX.2 klein blocks, with custom vjps.

``norm_rope(x, weight, cos, sin, eps=, out_dtype=)`` fuses the q / k RMSNorm
and RoPE of the attention blocks.

``swiglu_concat(attn, mlp)`` builds the input of the single-stream block's
``to_out``: ``concat([transpose(attn), silu(h1) * h2])`` where ``attn`` is
the attention output ``[B, H, S, D]`` and ``mlp = [h1 | h2]`` is
``[B, S, 2F]``. Stock mflux does this in five passes (transpose copy,
split, sigmoid, two products, concat) and the backward in as many; here
each direction is one pass. Math is fp32 per element in the same operation
order as MLX's ``nn.silu(h1) * h2``; the output dtype is the promoted input
dtype, as in stock, so the model's numerics are unchanged.
"""
import functools

import mlx.core as mx

_FWD_SRC = r"""
  // One thread per 4 output columns of a token row.
  const uint K = H * D + F;
  const uint idx = thread_position_in_grid.x * 4;
  const uint row = idx / K, c0 = idx % K;
  const uint b = row / S, s = row % S;
  for (uint c = c0; c < c0 + 4; ++c) {
    float v;
    if (c < H * D) {
      const uint h = c / D, d = c % D;
      v = float(attn[((ulong(b) * H + h) * S + s) * D + d]);
    } else {
      const ulong j = ulong(row) * 2 * F + (c - H * D);
      const float g = float(mlp[j]), u = float(mlp[j + F]);
      v = g * (1.0f / (1.0f + metal::exp(-g))) * u;
    }
    out[ulong(row) * K + c] = OUT_T(v);
  }
"""

_BWD_SRC = r"""
  // One thread per 4 columns of [attn part | gate part] of a token row.
  const uint W = H * D + F;
  const uint K = H * D + F;
  const uint idx = thread_position_in_grid.x * 4;
  const uint row = idx / W, c0 = idx % W;
  const uint b = row / S, s = row % S;
  for (uint c = c0; c < c0 + 4; ++c) {
    const float dy = float(cot[ulong(row) * K + c]);
    if (c < H * D) {
      const uint h = c / D, d = c % D;
      d_attn[((ulong(b) * H + h) * S + s) * D + d] = A_T(dy);
    } else {
      const ulong j = ulong(row) * 2 * F + (c - H * D);
      const float g = float(mlp[j]), u = float(mlp[j + F]);
      const float sg = 1.0f / (1.0f + metal::exp(-g));
      const float silu = g * sg;
      d_mlp[j] = M_T(dy * u * (sg * (1.0f + g * (1.0f - sg))));
      d_mlp[j + F] = M_T(dy * silu);
    }
  }
"""

_FWD = mx.fast.metal_kernel(name="tt_swiglu_concat_fwd",
                            input_names=["attn", "mlp"],
                            output_names=["out"],
                            source=_FWD_SRC)
_BWD = mx.fast.metal_kernel(name="tt_swiglu_concat_bwd",
                            input_names=["cot", "mlp"],
                            output_names=["d_attn", "d_mlp"],
                            source=_BWD_SRC)
_THREADS = 256


def _dims(attn, mlp):
    b, h, s, d = attn.shape
    f = mlp.shape[-1] // 2
    assert mlp.shape == (b, s, 2 * f), (attn.shape, mlp.shape)
    assert (h * d) % 4 == 0 and f % 4 == 0, (h * d, f)
    return b, h, s, d, f


@mx.custom_function
def swiglu_concat(attn, mlp):
    """``concat([attn -> [B, S, H*D], silu(h1) * h2], -1)`` in one pass."""
    b, h, s, d, f = _dims(attn, mlp)
    out_dtype = mx.result_type(attn, mlp)
    k = h * d + f
    return _FWD(inputs=[attn, mlp],
                template=[("H", h), ("S", s), ("D", d), ("F", f),
                          ("OUT_T", out_dtype)],
                grid=(b * s * k // 4, 1, 1),
                threadgroup=(_THREADS, 1, 1),
                output_shapes=[(b, s, k)],
                output_dtypes=[out_dtype])[0]


@swiglu_concat.vjp
def _swiglu_concat_vjp(primals, cotangent, _):
    attn, mlp = primals
    b, h, s, d, f = _dims(attn, mlp)
    k = h * d + f
    return tuple(
        _BWD(inputs=[cotangent, mlp],
             template=[("H", h), ("S", s), ("D", d), ("F", f),
                       ("A_T", attn.dtype), ("M_T", mlp.dtype)],
             grid=(b * s * k // 4, 1, 1),
             threadgroup=(_THREADS, 1, 1),
             output_shapes=[attn.shape, mlp.shape],
             output_dtypes=[attn.dtype, mlp.dtype]))


def swiglu_concat_reference(attn, mlp):
    """Stock mflux ops: transpose + reshape, ``Flux2SwiGLU``, concat."""
    b, h, s, d = attn.shape
    a = mx.reshape(mx.transpose(attn, (0, 2, 1, 3)), (b, s, h * d))
    h1, h2 = mx.split(mlp, 2, axis=-1)
    return mx.concatenate([a, (h1 * mx.sigmoid(h1)) * h2], axis=-1)


# q / k RMSNorm + RoPE: one simdgroup per head row of D <= 128 features, four
# per lane; pairs (2i, 2i + 1) rotate by the angle whose cos / sin are
# cos[s, i] / sin[s, i], as in mflux's ``apply_rope_bshd``.
_NORM_ROPE_HEAD = r"""
  const uint row = threadgroup_position_in_grid.x * (TPG / 32) +
                   simdgroup_index_in_threadgroup;
  if (row >= ROWS) return;
  const uint d = thread_index_in_simdgroup * 4;
  const bool live = d < D;
  const ulong base = ulong(row) * D + d;
  const ulong cs = ulong(row % S) * (D / 2) + d / 2;
  float4 v = 0.0f, w = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, s0 = 0.0f, s1 = 0.0f;
  if (live) {
    v = float4(float(x[base]), float(x[base + 1]), float(x[base + 2]),
               float(x[base + 3]));
    w = float4(float(weight[d]), float(weight[d + 1]), float(weight[d + 2]),
               float(weight[d + 3]));
    c0 = float(cos_t[cs]); c1 = float(cos_t[cs + 1]);
    s0 = float(sin_t[cs]); s1 = float(sin_t[cs + 1]);
  }
  const float r = metal::rsqrt(simd_sum(dot(v, v)) / float(D) + EPS);
"""

_NORM_ROPE_FWD_SRC = _NORM_ROPE_HEAD + r"""
  if (!live) return;
  const float4 n = v * r * w;
  out[base] = OUT_T(n.x * c0 - n.y * s0);
  out[base + 1] = OUT_T(n.y * c0 + n.x * s0);
  out[base + 2] = OUT_T(n.z * c1 - n.w * s1);
  out[base + 3] = OUT_T(n.w * c1 + n.z * s1);
"""

_NORM_ROPE_BWD_SRC = _NORM_ROPE_HEAD + r"""
  float4 dy = 0.0f;
  if (live) {
    dy = float4(float(cot[base]), float(cot[base + 1]), float(cot[base + 2]),
                float(cot[base + 3]));
  }
  // Inverse rotation, then RMSNorm backward with g = w * dn:
  // dx = r * g - x * r^3 * <x, g> / D.
  const float4 dn = float4(dy.x * c0 + dy.y * s0, dy.y * c0 - dy.x * s0,
                           dy.z * c1 + dy.w * s1, dy.w * c1 - dy.z * s1);
  const float4 g = w * dn;
  const float xg = simd_sum(dot(v, g));
  if (!live) return;
  const float4 dx = r * g - v * (r * r * r * xg / float(D));
  d_x[base] = X_T(dx.x); d_x[base + 1] = X_T(dx.y);
  d_x[base + 2] = X_T(dx.z); d_x[base + 3] = X_T(dx.w);
"""

_NORM_ROPE_TPG = 256


@functools.lru_cache(maxsize=None)
def _norm_rope_kernels(eps):
    """Forward and backward kernels for one eps (a source literal: metal_kernel
    templates take no floats)."""
    literal = f"{float(eps)!r}f"
    tag = literal.replace(".", "p").replace("-", "m")
    fwd = mx.fast.metal_kernel(name=f"tt_norm_rope_fwd_{tag}",
                               input_names=["x", "weight", "cos_t", "sin_t"],
                               output_names=["out"],
                               source=_NORM_ROPE_FWD_SRC.replace(
                                   "EPS", literal))
    bwd = mx.fast.metal_kernel(
        name=f"tt_norm_rope_bwd_{tag}",
        input_names=["cot", "x", "weight", "cos_t", "sin_t"],
        output_names=["d_x"],
        source=_NORM_ROPE_BWD_SRC.replace("EPS", literal))
    return fwd, bwd


def _norm_rope_launch(kernel, inputs, x, out_dtype, extra_template):
    b, h, s, d = x.shape
    assert d % 4 == 0 and d <= 128, f"head dim {d} must be <= 128, mult. of 4"
    rows = b * h * s
    groups = -(-rows // (_NORM_ROPE_TPG // 32))
    return kernel(inputs=inputs,
                  template=[("ROWS", rows), ("S", s), ("D", d),
                            ("TPG", _NORM_ROPE_TPG)] + extra_template,
                  grid=(groups * _NORM_ROPE_TPG, 1, 1),
                  threadgroup=(_NORM_ROPE_TPG, 1, 1),
                  output_shapes=[x.shape],
                  output_dtypes=[out_dtype])[0]


def norm_rope(x, weight, cos, sin, *, eps, out_dtype):
    """RMSNorm over the head dim, then RoPE; ``x: [B, H, S, D]``.

    Equals ``apply_rope_bshd`` of ``RMSNorm(x)`` computed in fp32 and rounded
    once to ``out_dtype`` (stock mflux also rounds to bf16 between the norm
    and RoPE). Gradients flow to ``x`` only: the norm weight and the rotary
    tables are frozen in LoRA training and get zero cotangents.
    """
    fwd, bwd = _norm_rope_kernels(eps)

    @mx.custom_function
    def apply(x, weight, cos, sin):
        return _norm_rope_launch(fwd, [x, weight, cos, sin], x, out_dtype,
                                 [("OUT_T", out_dtype)])

    @apply.vjp
    def apply_vjp(primals, cotangent, _):
        x, weight, cos, sin = primals
        d_x = _norm_rope_launch(bwd, [cotangent, x, weight, cos, sin], x,
                                x.dtype, [("X_T", x.dtype)])
        return d_x, mx.zeros_like(weight), mx.zeros_like(cos), mx.zeros_like(
            sin)

    return apply(x, weight, cos, sin)


def norm_rope_reference(x, weight, cos, sin, *, eps, out_dtype):
    """Stock ops: ``RMSNorm`` in fp32, then mflux's ``apply_rope_bshd``."""
    n = mx.fast.rms_norm(x.astype(mx.float32), weight.astype(mx.float32), eps)
    n2 = n.reshape(*n.shape[:-1], -1, 2)
    c = cos.reshape(1, 1, *cos.shape)
    s = sin.reshape(1, 1, *sin.shape)
    real, imag = n2[..., 0], n2[..., 1]
    out = mx.stack([real * c - imag * s, imag * c + real * s], axis=-1)
    return out.reshape(n.shape).astype(out_dtype)
