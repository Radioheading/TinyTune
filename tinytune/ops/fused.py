"""Fused elementwise kernels for the FLUX.2 klein blocks, with custom vjps.

``swiglu_concat(attn, mlp)`` builds the input of the single-stream block's
``to_out``: ``concat([transpose(attn), silu(h1) * h2])`` where ``attn`` is
the attention output ``[B, H, S, D]`` and ``mlp = [h1 | h2]`` is
``[B, S, 2F]``. Stock mflux does this in five passes (transpose copy,
split, sigmoid, two products, concat) and the backward in as many; here
each direction is one pass. Math is fp32 per element in the same operation
order as MLX's ``nn.silu(h1) * h2``; the output dtype is the promoted input
dtype, as in stock, so the model's numerics are unchanged.
"""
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
