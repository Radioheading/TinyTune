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
