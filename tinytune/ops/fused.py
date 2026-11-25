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


# SwiGLU alone, for the double-stream feed-forwards: same math as the gate
# part of the kernels above on an ``[R, 2F]`` input.
_SWIGLU_FWD_SRC = r"""
  const uint idx = thread_position_in_grid.x * 4;
  const uint row = idx / F, c0 = idx % F;
  for (uint c = c0; c < c0 + 4; ++c) {
    const ulong j = ulong(row) * 2 * F + c;
    const float g = float(x[j]), u = float(x[j + F]);
    out[ulong(row) * F + c] = OUT_T(g * (1.0f / (1.0f + metal::exp(-g))) * u);
  }
"""

_SWIGLU_BWD_SRC = r"""
  const uint idx = thread_position_in_grid.x * 4;
  const uint row = idx / F, c0 = idx % F;
  for (uint c = c0; c < c0 + 4; ++c) {
    const float dy = float(cot[ulong(row) * F + c]);
    const ulong j = ulong(row) * 2 * F + c;
    const float g = float(x[j]), u = float(x[j + F]);
    const float sg = 1.0f / (1.0f + metal::exp(-g));
    d_x[j] = OUT_T(dy * u * (sg * (1.0f + g * (1.0f - sg))));
    d_x[j + F] = OUT_T(dy * g * sg);
  }
"""

_SWIGLU_FWD = mx.fast.metal_kernel(name="tt_swiglu_fwd",
                                   input_names=["x"],
                                   output_names=["out"],
                                   source=_SWIGLU_FWD_SRC)
_SWIGLU_BWD = mx.fast.metal_kernel(name="tt_swiglu_bwd",
                                   input_names=["cot", "x"],
                                   output_names=["d_x"],
                                   source=_SWIGLU_BWD_SRC)


def _swiglu_launch(kernel, inputs, x, out_shape):
    f = x.shape[-1] // 2
    assert f % 4 == 0, f"half width {f} must be a multiple of 4"
    return kernel(inputs=inputs,
                  template=[("F", f), ("OUT_T", x.dtype)],
                  grid=(x.size // 2 // 4, 1, 1),
                  threadgroup=(_THREADS, 1, 1),
                  output_shapes=[out_shape],
                  output_dtypes=[x.dtype])[0]


@mx.custom_function
def swiglu(x):
    """``silu(x1) * x2`` for ``x = [x1 | x2]`` in one pass; dtype of ``x``."""
    return _swiglu_launch(_SWIGLU_FWD, [x], x,
                          (*x.shape[:-1], x.shape[-1] // 2))


@swiglu.vjp
def _swiglu_vjp(x, cotangent, _):
    # A one-input custom_function passes the primal itself, not a tuple.
    return _swiglu_launch(_SWIGLU_BWD, [cotangent, x], x, x.shape)


def swiglu_reference(x):
    """Stock ``Flux2SwiGLU``: split, ``nn.silu(x1) * x2``."""
    x1, x2 = mx.split(x, 2, axis=-1)
    return (x1 * mx.sigmoid(x1)) * x2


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


# Single-stream proj unpack: the to_qkv_mlp_proj output [B, S, W] with
# W = 3 H D + 2 F is read in place (no split copies). One simdgroup per
# (token, unit) of D = 128 columns; per token the units are H q heads, H k
# heads, H v heads and F / D chunks of the mlp half. q / k get the RMSNorm +
# RoPE of norm_rope (same arithmetic and reduction order), v is cast, the
# mlp chunk gets the SwiGLU of swiglu_concat. The backward writes the whole
# d_proj from dq / dk / dv / d_gated in the same layout.
_UNPACK_HEAD = r"""
  const uint gid = threadgroup_position_in_grid.x * (TPG / 32) +
                   simdgroup_index_in_threadgroup;
  if (gid >= TOKENS * UNITS) return;
  const uint tok = gid / UNITS, u = gid % UNITS;
  const uint s = tok % S, b = tok / S;
  const uint d = thread_index_in_simdgroup * 4;
  const ulong row = ulong(tok) * W;
  const ulong head = ((ulong(b) * H + u % H) * S + s) * D + d;
  const ulong cs = ulong(s) * (D / 2) + d / 2;
"""

_UNPACK_QK_LOAD = r"""
    const bool is_k = u >= H;
    const ulong src = row + (is_k ? H * D : 0) + (u % H) * D + d;
    const float4 v = float4(float(proj[src]), float(proj[src + 1]),
                            float(proj[src + 2]), float(proj[src + 3]));
    const float4 w = is_k ? float4(float(wk[d]), float(wk[d + 1]),
                                   float(wk[d + 2]), float(wk[d + 3]))
                          : float4(float(wq[d]), float(wq[d + 1]),
                                   float(wq[d + 2]), float(wq[d + 3]));
    const float c0 = float(cos_t[cs]), c1 = float(cos_t[cs + 1]);
    const float s0 = float(sin_t[cs]), s1 = float(sin_t[cs + 1]);
    const float r = metal::rsqrt(simd_sum(dot(v, v)) / float(D) + EPS);
"""

_UNPACK_FWD_SRC = _UNPACK_HEAD + r"""
  if (u < 2 * H) {
""" + _UNPACK_QK_LOAD + r"""
    const float4 n = v * r * w;
    device QK_T *out = is_k ? k_out : q_out;
    out[head] = QK_T(n.x * c0 - n.y * s0);
    out[head + 1] = QK_T(n.y * c0 + n.x * s0);
    out[head + 2] = QK_T(n.z * c1 - n.w * s1);
    out[head + 3] = QK_T(n.w * c1 + n.z * s1);
  } else if (u < 3 * H) {
    const ulong src = row + 2 * H * D + (u - 2 * H) * D + d;
    for (uint i = 0; i < 4; ++i) v_out[head + i] = V_T(proj[src + i]);
  } else {
    const uint c = (u - 3 * H) * D + d;
    const ulong j = row + 3 * H * D + c;
    for (uint i = 0; i < 4; ++i) {
      const float g = float(proj[j + i]), up = float(proj[j + i + F]);
      gated[ulong(tok) * F + c + i] =
          G_T(g * (1.0f / (1.0f + metal::exp(-g))) * up);
    }
  }
"""

_UNPACK_BWD_SRC = _UNPACK_HEAD + r"""
  if (u < 2 * H) {
""" + _UNPACK_QK_LOAD + r"""
    const device QK_T *dy_in = is_k ? dk : dq;
    const float4 dy = float4(float(dy_in[head]), float(dy_in[head + 1]),
                             float(dy_in[head + 2]), float(dy_in[head + 3]));
    const float4 dn = float4(dy.x * c0 + dy.y * s0, dy.y * c0 - dy.x * s0,
                             dy.z * c1 + dy.w * s1, dy.w * c1 - dy.z * s1);
    const float4 g = w * dn;
    const float xg = simd_sum(dot(v, g));
    const float4 dx = r * g - v * (r * r * r * xg / float(D));
    d_proj[src] = P_T(dx.x); d_proj[src + 1] = P_T(dx.y);
    d_proj[src + 2] = P_T(dx.z); d_proj[src + 3] = P_T(dx.w);
  } else if (u < 3 * H) {
    const ulong src = row + 2 * H * D + (u - 2 * H) * D + d;
    for (uint i = 0; i < 4; ++i) d_proj[src + i] = P_T(dv[head + i]);
  } else {
    const uint c = (u - 3 * H) * D + d;
    const ulong j = row + 3 * H * D + c;
    for (uint i = 0; i < 4; ++i) {
      const float dy = float(d_gated[ulong(tok) * F + c + i]);
      const float g = float(proj[j + i]), up = float(proj[j + i + F]);
      const float sg = 1.0f / (1.0f + metal::exp(-g));
      d_proj[j + i] = P_T(dy * up * (sg * (1.0f + g * (1.0f - sg))));
      d_proj[j + i + F] = P_T(dy * (g * sg));
    }
  }
"""


@functools.lru_cache(maxsize=None)
def _unpack_kernels(eps):
    """Forward and backward unpack kernels for one eps."""
    literal = f"{float(eps)!r}f"
    tag = literal.replace(".", "p").replace("-", "m")
    fwd = mx.fast.metal_kernel(
        name=f"tt_unpack_fwd_{tag}",
        input_names=["proj", "wq", "wk", "cos_t", "sin_t"],
        output_names=["q_out", "k_out", "v_out", "gated"],
        source=_UNPACK_FWD_SRC.replace("EPS", literal))
    bwd = mx.fast.metal_kernel(name=f"tt_unpack_bwd_{tag}",
                               input_names=[
                                   "dq", "dk", "dv", "d_gated", "proj", "wq",
                                   "wk", "cos_t", "sin_t"
                               ],
                               output_names=["d_proj"],
                               source=_UNPACK_BWD_SRC.replace("EPS", literal))
    return fwd, bwd


def unpack_single_proj(proj, wq, wk, cos, sin, *, heads, eps, qk_dtype,
                       v_dtype):
    """q, k, v ``[B, H, S, D]`` and ``silu(h1) * h2`` ``[B, S, F]`` from the
    single-stream projection ``proj = [q | k | v | h1 | h2]`` in one pass.

    q / k are RMSNorm + RoPE as ``norm_rope`` (``qk_dtype``), v is cast to
    ``v_dtype``, the SwiGLU is as ``swiglu_concat`` (dtype of ``proj``).
    The same values as splitting ``proj`` and calling those kernels, without
    the copies of the split views; gradients flow to ``proj`` only.
    """
    b, s, width = proj.shape
    d = wq.shape[0]
    f = (width - 3 * heads * d) // 2
    assert d == 128 and f % d == 0 and width == 3 * heads * d + 2 * f, (
        proj.shape, heads, d)
    units = 3 * heads + f // d
    groups = -(-b * s * units // (_NORM_ROPE_TPG // 32))
    fwd, bwd = _unpack_kernels(eps)

    def launch(kernel, inputs, extra, shapes, dtypes):
        return kernel(inputs=inputs,
                      template=[("TOKENS", b * s), ("UNITS", units), ("S", s),
                                ("W", width), ("H", heads), ("D", d), ("F", f),
                                ("TPG", _NORM_ROPE_TPG)] + extra,
                      grid=(groups * _NORM_ROPE_TPG, 1, 1),
                      threadgroup=(_NORM_ROPE_TPG, 1, 1),
                      output_shapes=shapes,
                      output_dtypes=dtypes)

    head_shape = (b, heads, s, d)

    @mx.custom_function
    def apply(proj, wq, wk, cos, sin):
        return tuple(
            launch(fwd, [proj, wq, wk, cos, sin], [("QK_T", qk_dtype),
                                                   ("V_T", v_dtype),
                                                   ("G_T", proj.dtype)],
                   [head_shape] * 3 + [(b, s, f)],
                   [qk_dtype, qk_dtype, v_dtype, proj.dtype]))

    @apply.vjp
    def apply_vjp(primals, cotangents, _):
        proj, wq, wk, cos, sin = primals
        d_q, d_k, d_v, d_g = cotangents
        d_proj = launch(bwd, [d_q, d_k, d_v, d_g, proj, wq, wk, cos, sin],
                        [("QK_T", d_q.dtype),
                         ("P_T", proj.dtype)], [proj.shape], [proj.dtype])[0]
        return (d_proj,) + tuple(mx.zeros_like(p) for p in primals[1:])

    return apply(proj, wq, wk, cos, sin)


_ATTN_CONCAT_FWD_SRC = r"""
  // One thread per 4 output columns of a token row: [attn -> H*D | gated].
  const uint K = H * D + F;
  const uint idx = thread_position_in_grid.x * 4;
  const uint row = idx / K, c0 = idx % K;
  const uint b = row / S, s = row % S;
  for (uint c = c0; c < c0 + 4; ++c) {
    out[ulong(row) * K + c] = c < H * D
        ? OUT_T(attn[((ulong(b) * H + c / D) * S + s) * D + c % D])
        : OUT_T(gated[ulong(row) * F + c - H * D]);
  }
"""

_ATTN_CONCAT_BWD_SRC = r"""
  const uint K = H * D + F;
  const uint idx = thread_position_in_grid.x * 4;
  const uint row = idx / K, c0 = idx % K;
  const uint b = row / S, s = row % S;
  for (uint c = c0; c < c0 + 4; ++c) {
    const float dy = float(cot[ulong(row) * K + c]);
    if (c < H * D) {
      d_attn[((ulong(b) * H + c / D) * S + s) * D + c % D] = A_T(dy);
    } else {
      d_gated[ulong(row) * F + c - H * D] = G_T(dy);
    }
  }
"""

_ATTN_CONCAT_FWD = mx.fast.metal_kernel(name="tt_attn_concat_fwd",
                                        input_names=["attn", "gated"],
                                        output_names=["out"],
                                        source=_ATTN_CONCAT_FWD_SRC)
_ATTN_CONCAT_BWD = mx.fast.metal_kernel(name="tt_attn_concat_bwd",
                                        input_names=["cot"],
                                        output_names=["d_attn", "d_gated"],
                                        source=_ATTN_CONCAT_BWD_SRC)


@mx.custom_function
def attn_concat(attn, gated):
    """``concat([attn -> [B, S, H*D], gated], -1)`` in one pass; the
    ``swiglu_concat`` output when ``gated`` is the SwiGLU already."""
    b, h, s, d = attn.shape
    f = gated.shape[-1]
    assert gated.shape == (b, s, f) and (h * d) % 4 == 0 and f % 4 == 0
    out_dtype = mx.result_type(attn, gated)
    return _ATTN_CONCAT_FWD(inputs=[attn, gated],
                            template=[("H", h), ("S", s), ("D", d), ("F", f),
                                      ("OUT_T", out_dtype)],
                            grid=(b * s * (h * d + f) // 4, 1, 1),
                            threadgroup=(_THREADS, 1, 1),
                            output_shapes=[(b, s, h * d + f)],
                            output_dtypes=[out_dtype])[0]


@attn_concat.vjp
def _attn_concat_vjp(primals, cotangent, _):
    attn, gated = primals
    b, h, s, d = attn.shape
    f = gated.shape[-1]
    return tuple(
        _ATTN_CONCAT_BWD(inputs=[cotangent],
                         template=[("H", h), ("S", s), ("D", d), ("F", f),
                                   ("A_T", attn.dtype), ("G_T", gated.dtype)],
                         grid=(b * s * (h * d + f) // 4, 1, 1),
                         threadgroup=(_THREADS, 1, 1),
                         output_shapes=[attn.shape, gated.shape],
                         output_dtypes=[attn.dtype, gated.dtype]))


# LayerNorm (no affine) + modulation, and the gated residual, of the klein
# blocks. One threadgroup per token row; each thread holds V float4 of the
# row in registers, so the row is read once per direction.
_ROW_SUM_HEADER = r"""
template <uint NSG>
float2 row_sum(float2 v, threadgroup float2* buf, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0) buf[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 t = 0.0f;
  for (uint i = 0; i < NSG; ++i) t += buf[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}
"""

_LN_HEAD = r"""
  const uint row = threadgroup_position_in_grid.x;
  const uint t = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const ulong base = ulong(row) * D;
  const uint mod = (row / S) * MOD_STRIDE;
  threadgroup float2 buf[TPG / 32];
  float4 v[V];
  float sum = 0.0f;
  for (uint i = 0; i < V; ++i) {
    const uint c = (i * TPG + t) * 4;
    v[i] = 0.0f;
    if (c < D) {
      v[i] = float4(float(x[base + c]), float(x[base + c + 1]),
                    float(x[base + c + 2]), float(x[base + c + 3]));
    }
    sum += v[i].x + v[i].y + v[i].z + v[i].w;
  }
  const float mean = row_sum<TPG / 32>(float2(sum, 0.0f), buf, sg, lane).x /
                     float(D);
  float sq = 0.0f;
  for (uint i = 0; i < V; ++i) {
    if ((i * TPG + t) * 4 < D) {
      const float4 c = v[i] - mean;
      sq += dot(c, c);
    }
  }
  const float r = metal::rsqrt(
      row_sum<TPG / 32>(float2(sq, 0.0f), buf, sg, lane).x / float(D) + EPS);
"""

_LN_MOD_FWD_SRC = _LN_HEAD + r"""
  for (uint i = 0; i < V; ++i) {
    const uint c = (i * TPG + t) * 4;
    if (c >= D) break;
    for (uint k = 0; k < 4; ++k) {
      const float n = (v[i][k] - mean) * r;
      out[base + c + k] = OUT_T((1.0f + float(scale[mod + c + k])) * n +
                                float(shift[mod + c + k]));
    }
  }
"""

# dn = dy * (1 + scale); dx = r * (dn - mean(dn) - n * mean(dn * n)).
_LN_MOD_BWD_SRC = _LN_HEAD + r"""
  float4 dn[V];
  float2 acc = 0.0f;
  for (uint i = 0; i < V; ++i) {
    const uint c = (i * TPG + t) * 4;
    dn[i] = 0.0f;
    if (c < D) {
      for (uint k = 0; k < 4; ++k) {
        dn[i][k] = float(cot[base + c + k]) *
                   (1.0f + float(scale[mod + c + k]));
      }
      acc += float2(dn[i].x + dn[i].y + dn[i].z + dn[i].w,
                    dot(dn[i], (v[i] - mean) * r));
    }
  }
  const float2 m = row_sum<TPG / 32>(acc, buf, sg, lane) / float(D);
  for (uint i = 0; i < V; ++i) {
    const uint c = (i * TPG + t) * 4;
    if (c >= D) break;
    const float4 dx = r * (dn[i] - m.x - (v[i] - mean) * r * m.y);
    for (uint k = 0; k < 4; ++k) d_x[base + c + k] = X_T(dx[k]);
  }
"""


@functools.lru_cache(maxsize=None)
def _ln_mod_kernels(eps):
    """Forward and backward kernels for one eps (a source literal)."""
    literal = f"{float(eps)!r}f"
    tag = literal.replace(".", "p").replace("-", "m")
    fwd = mx.fast.metal_kernel(name=f"tt_ln_mod_fwd_{tag}",
                               input_names=["x", "shift", "scale"],
                               output_names=["out"],
                               header=_ROW_SUM_HEADER,
                               source=_LN_MOD_FWD_SRC.replace("EPS", literal))
    bwd = mx.fast.metal_kernel(name=f"tt_ln_mod_bwd_{tag}",
                               input_names=["cot", "x", "scale"],
                               output_names=["d_x"],
                               header=_ROW_SUM_HEADER,
                               source=_LN_MOD_BWD_SRC.replace("EPS", literal))
    return fwd, bwd


def _ln_mod_launch(kernel, inputs, x, mod, *, out_dtype, types):
    b, s, d = x.shape
    assert d % 4 == 0, f"feature dim {d} must be a multiple of 4"
    assert mod.shape in ((1, 1, d), (b, 1, d)), (x.shape, mod.shape)
    tpg = min(256, -(-d // 128) * 32)
    return kernel(inputs=inputs,
                  template=[("S", s), ("D", d), ("TPG", tpg),
                            ("V", -(-d // (4 * tpg))),
                            ("MOD_STRIDE", d if mod.shape[0] > 1 else 0)] +
                  types,
                  grid=(b * s * tpg, 1, 1),
                  threadgroup=(tpg, 1, 1),
                  output_shapes=[x.shape],
                  output_dtypes=[out_dtype])[0]


def _sum_to(g, shape, dtype):
    """Sum a cotangent over the axes a ``shape`` operand was broadcast on."""
    axes = [i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1]
    return mx.sum(g.astype(mx.float32), axis=axes, keepdims=True).astype(dtype)


def ln_modulate(x, shift, scale, *, eps):
    """``(1 + scale) * LayerNorm(x) + shift`` (no affine); ``x: [B, S, D]``.

    ``shift`` and ``scale`` are ``[1 or B, 1, D]``. Computed in fp32 and
    rounded once to the promoted dtype; stock MLX rounds ``1 + scale`` to
    the modulation's dtype first. The modulation gradients are plain MLX
    reductions, so they cost nothing when unused (frozen temb in LoRA).
    """
    assert shift.shape == scale.shape, (shift.shape, scale.shape)
    fwd, bwd = _ln_mod_kernels(eps)
    out_dtype = mx.result_type(x, shift, scale)

    @mx.custom_function
    def apply(x, shift, scale):
        return _ln_mod_launch(fwd, [x, shift, scale],
                              x,
                              shift,
                              out_dtype=out_dtype,
                              types=[("OUT_T", out_dtype)])

    @apply.vjp
    def apply_vjp(primals, cotangent, _):
        x, shift, scale = primals
        d_x = _ln_mod_launch(bwd, [cotangent, x, scale],
                             x,
                             scale,
                             out_dtype=x.dtype,
                             types=[("X_T", x.dtype)])
        n = mx.fast.layer_norm(x.astype(mx.float32), None, None, eps)
        return (d_x, _sum_to(cotangent, shift.shape, shift.dtype),
                _sum_to(
                    cotangent.astype(mx.float32) * n, scale.shape, scale.dtype))

    return apply(x, shift, scale)


def ln_modulate_reference(x, shift, scale, *, eps):
    """Stock mflux ops: ``LayerNorm(affine=False)`` then the modulation."""
    return (1 + scale) * mx.fast.layer_norm(x, None, None, eps) + shift


_GATED_RESID_FWD_SRC = r"""
  // One thread per 4 elements; gate is [1 or B, 1, D] (GATE_STRIDE 0 or D).
  const ulong i0 = ulong(thread_position_in_grid.x) * 4;
  const uint g0 = uint(i0 / (ulong(S) * D)) * GATE_STRIDE + uint(i0 % D);
  for (uint k = 0; k < 4; ++k) {
    out[i0 + k] = OUT_T(float(h[i0 + k]) +
                        float(gate[g0 + k]) * float(y[i0 + k]));
  }
"""

_GATED_RESID_BWD_SRC = r"""
  const ulong i0 = ulong(thread_position_in_grid.x) * 4;
  const uint g0 = uint(i0 / (ulong(S) * D)) * GATE_STRIDE + uint(i0 % D);
  for (uint k = 0; k < 4; ++k) {
    d_y[i0 + k] = Y_T(float(gate[g0 + k]) * float(cot[i0 + k]));
  }
"""

_GATED_RESID_FWD = mx.fast.metal_kernel(name="tt_gated_resid_fwd",
                                        input_names=["h", "gate", "y"],
                                        output_names=["out"],
                                        source=_GATED_RESID_FWD_SRC)
_GATED_RESID_BWD = mx.fast.metal_kernel(name="tt_gated_resid_bwd",
                                        input_names=["cot", "gate"],
                                        output_names=["d_y"],
                                        source=_GATED_RESID_BWD_SRC)


def _gated_resid_launch(kernel, inputs, h, gate, *, out_dtype, types):
    b, s, d = h.shape
    assert d % 4 == 0, f"feature dim {d} must be a multiple of 4"
    assert gate.shape in ((1, 1, d), (b, 1, d)), (h.shape, gate.shape)
    return kernel(inputs=inputs,
                  template=[("S", s), ("D", d),
                            ("GATE_STRIDE", d if gate.shape[0] > 1 else 0)] +
                  types,
                  grid=(b * s * d // 4, 1, 1),
                  threadgroup=(_THREADS, 1, 1),
                  output_shapes=[h.shape],
                  output_dtypes=[out_dtype])[0]


@mx.custom_function
def gated_residual(h, gate, y):
    """``h + gate * y`` in one pass; ``h, y: [B, S, D]``, gate ``[1|B, 1, D]``.

    Computed in fp32 and rounded once to the promoted dtype (stock rounds
    ``gate * y`` first when that product is bf16).
    """
    out_dtype = mx.result_type(h, gate, y)
    assert y.shape == h.shape, (h.shape, y.shape)
    return _gated_resid_launch(_GATED_RESID_FWD, [h, gate, y],
                               h,
                               gate,
                               out_dtype=out_dtype,
                               types=[("OUT_T", out_dtype)])


@gated_residual.vjp
def _gated_residual_vjp(primals, cotangent, _):
    h, gate, y = primals
    d_y = _gated_resid_launch(_GATED_RESID_BWD, [cotangent, gate],
                              y,
                              gate,
                              out_dtype=y.dtype,
                              types=[("Y_T", y.dtype)])
    return (cotangent.astype(h.dtype),
            _sum_to(cotangent.astype(mx.float32) * y, gate.shape,
                    gate.dtype), d_y)


def gated_residual_reference(h, gate, y):
    """Stock mflux ops."""
    return h + gate * y
