"""Tests for ``tinytune.ops.fused`` against the stock mflux ops.

The reference is the stock ops evaluated in fp32 on the same inputs and cast
to the output dtype. The kernels compute each element in fp32 and round
once, so fp32 outputs differ only by Metal's fast-math ``exp`` (rel 1e-5)
and bf16 outputs by at most one bf16 ulp (2^-7 relative). Stock ops on bf16
tensors round every intermediate and are less accurate than that (the
``silu`` derivative cancels in ``1 - sigmoid``), so they are not the bar.
"""
import mlx.core as mx
import numpy as np
import pytest

from tinytune.ops import fused

B, H, S, D, F = 2, 4, 40, 32, 96
TOL = {mx.float32: 1e-5, mx.bfloat16: 2.0**-7}
DTYPES = [(mx.float32, mx.float32), (mx.bfloat16, mx.bfloat16),
          (mx.bfloat16, mx.float32)]


def _inputs(attn_dtype, mlp_dtype, seed):
    mx.random.seed(seed)
    attn = mx.random.normal((B, H, S, D)).astype(attn_dtype)
    mlp = (3 * mx.random.normal((B, S, 2 * F))).astype(mlp_dtype)
    return attn, mlp


def _f32(arrays):
    return [a.astype(mx.float32) for a in arrays]


def _assert_close(got, ref_f32):
    """Max error relative to |ref| (floored at 1e-3 of the largest |ref|)."""
    ref = np.array(ref_f32.astype(got.dtype).astype(mx.float32))
    err = np.abs(np.array(got.astype(mx.float32)) - ref)
    err = np.max(err / (np.abs(ref) + 1e-3 * np.abs(ref).max()))
    assert err <= TOL[got.dtype], err


@pytest.mark.parametrize("attn_dtype,mlp_dtype", DTYPES)
def test_swiglu_concat_forward(attn_dtype, mlp_dtype):
    """Forward matches transpose + SwiGLU + concat."""
    attn, mlp = _inputs(attn_dtype, mlp_dtype, 0)
    out = fused.swiglu_concat(attn, mlp)
    assert out.dtype == mx.result_type(attn, mlp)
    assert out.shape == (B, S, H * D + F)
    _assert_close(out, fused.swiglu_concat_reference(*_f32([attn, mlp])))


@pytest.mark.parametrize("attn_dtype,mlp_dtype", DTYPES)
def test_swiglu_concat_vjp(attn_dtype, mlp_dtype):
    """Input gradients match the vjp of the stock ops."""
    attn, mlp = _inputs(attn_dtype, mlp_dtype, 1)
    cot = mx.random.normal((B, S, H * D + F)).astype(mx.result_type(attn, mlp))
    _, grads = mx.vjp(fused.swiglu_concat, [attn, mlp], [cot])
    _, refs = mx.vjp(fused.swiglu_concat_reference, _f32([attn, mlp]),
                     _f32([cot]))
    for got, primal, ref in zip(grads, (attn, mlp), refs):
        assert got.dtype == primal.dtype and got.shape == primal.shape
        _assert_close(got, ref)


ROPE_B, ROPE_H, ROPE_S, ROPE_D = 1, 3, 20, 128


def _rope_inputs(x_dtype, seed):
    mx.random.seed(seed)
    x = (2 * mx.random.normal((ROPE_B, ROPE_H, ROPE_S, ROPE_D))).astype(x_dtype)
    weight = mx.random.uniform(0.5, 1.5, (ROPE_D,))
    angles = mx.random.uniform(0, 6.28, (ROPE_S, ROPE_D // 2))
    return x, weight, mx.cos(angles), mx.sin(angles)


@pytest.mark.parametrize("x_dtype,out_dtype", [(mx.float32, mx.float32),
                                               (mx.float32, mx.bfloat16),
                                               (mx.bfloat16, mx.bfloat16)])
def test_norm_rope_forward(x_dtype, out_dtype):
    """RMSNorm + RoPE matches the stock ops evaluated in fp32."""
    x, weight, cos, sin = _rope_inputs(x_dtype, 2)
    out = fused.norm_rope(x, weight, cos, sin, eps=1e-5, out_dtype=out_dtype)
    assert out.dtype == out_dtype and out.shape == x.shape
    ref = fused.norm_rope_reference(x.astype(mx.float32),
                                    weight,
                                    cos,
                                    sin,
                                    eps=1e-5,
                                    out_dtype=mx.float32)
    _assert_close(out, ref)


@pytest.mark.parametrize("x_dtype,out_dtype", [(mx.float32, mx.float32),
                                               (mx.float32, mx.bfloat16),
                                               (mx.bfloat16, mx.bfloat16)])
def test_norm_rope_vjp(x_dtype, out_dtype):
    """The x gradient matches the vjp of the stock ops in fp32."""
    x, weight, cos, sin = _rope_inputs(x_dtype, 3)
    cot = mx.random.normal(x.shape).astype(out_dtype)
    _, (grad,) = mx.vjp(
        lambda x: fused.norm_rope(
            x, weight, cos, sin, eps=1e-5, out_dtype=out_dtype), [x], [cot])
    _, (ref,) = mx.vjp(
        lambda x: fused.norm_rope_reference(
            x, weight, cos, sin, eps=1e-5, out_dtype=mx.float32),
        [x.astype(mx.float32)], [cot.astype(mx.float32)])
    assert grad.dtype == x.dtype
    _assert_close(grad, ref)
