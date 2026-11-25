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


def _assert_close(got, ref_f32, tol=None):
    """Max error relative to |ref| (floored at 1e-3 of the largest |ref|)."""
    ref = np.array(ref_f32.astype(got.dtype).astype(mx.float32))
    err = np.abs(np.array(got.astype(mx.float32)) - ref)
    err = np.max(err / (np.abs(ref) + 1e-3 * np.abs(ref).max()))
    assert err <= (tol or TOL[got.dtype]), err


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


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_swiglu_forward_and_vjp(dtype):
    """``swiglu`` and its x gradient match ``Flux2SwiGLU`` in fp32."""
    mx.random.seed(4)
    x = (3 * mx.random.normal((B, S, 2 * F))).astype(dtype)
    cot = mx.random.normal((B, S, F)).astype(dtype)
    (out,), (grad,) = mx.vjp(fused.swiglu, [x], [cot])
    (ref,), (ref_grad,) = mx.vjp(fused.swiglu_reference, _f32([x]), _f32([cot]))
    assert out.dtype == dtype and out.shape == (B, S, F)
    assert grad.dtype == dtype and grad.shape == x.shape
    _assert_close(out, ref)
    _assert_close(grad, ref_grad)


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


# Row widths: 96 (one partial simdgroup), 1032 (two float4 per thread, last
# partly idle) and the klein width 3072. Modulation is per batch or shared.
LN_SHAPES = [(2, 5, 96, 2), (1, 7, 1032, 1), (2, 3, 3072, 1)]
# In fp32, (1 + scale) * n and shift cancel near zero and the two LayerNorms
# sum in different orders, so the bar is one fp32 ulp of the largest output
# (2^-23 / the 1e-3 floor); both kernel and MLX sit near 1e-5 of float64.
LN_F32_TOL = 2.0**-23 / 1e-3
LN_DTYPES = [(mx.float32, mx.float32), (mx.float32, mx.bfloat16),
             (mx.bfloat16, mx.bfloat16)]


def _ln_inputs(shape, x_dtype, mod_dtype, seed):
    b, s, d, mod_b = shape
    mx.random.seed(seed)
    x = (3 * mx.random.normal((b, s, d)) + 0.5).astype(x_dtype)
    shift, scale = ((0.3 * mx.random.normal((mod_b, 1, d))).astype(mod_dtype)
                    for _ in range(2))
    return x, shift, scale


def _grads_close(grads, primals, refs):
    for got, primal, ref in zip(grads, primals, refs):
        assert got.dtype == primal.dtype and got.shape == primal.shape
        _assert_close(got, ref)


@pytest.mark.parametrize("shape", LN_SHAPES)
@pytest.mark.parametrize("x_dtype,mod_dtype", LN_DTYPES)
def test_ln_modulate_forward(shape, x_dtype, mod_dtype):
    """LayerNorm + modulation matches the stock ops evaluated in fp32."""
    primals = _ln_inputs(shape, x_dtype, mod_dtype, 4)
    out = fused.ln_modulate(*primals, eps=1e-6)
    assert out.dtype == mx.result_type(*primals)
    _assert_close(out, fused.ln_modulate_reference(*_f32(primals), eps=1e-6),
                  LN_F32_TOL if out.dtype == mx.float32 else None)


@pytest.mark.parametrize("shape", LN_SHAPES)
@pytest.mark.parametrize("x_dtype,mod_dtype", LN_DTYPES)
def test_ln_modulate_vjp(shape, x_dtype, mod_dtype):
    """Gradients of x, shift and scale match the stock ops in fp32."""
    primals = _ln_inputs(shape, x_dtype, mod_dtype, 5)
    cot = mx.random.normal(primals[0].shape).astype(mx.result_type(*primals))
    _, grads = mx.vjp(lambda *a: fused.ln_modulate(*a, eps=1e-6), primals,
                      [cot])
    _, refs = mx.vjp(lambda *a: fused.ln_modulate_reference(*a, eps=1e-6),
                     _f32(primals), _f32([cot]))
    _grads_close(grads, primals, refs)


@pytest.mark.parametrize("shape", LN_SHAPES)
@pytest.mark.parametrize("h_dtype,gate_dtype", LN_DTYPES)
def test_gated_residual(shape, h_dtype, gate_dtype):
    """Forward and all three gradients match ``h + gate * y`` in fp32."""
    h, gate, _ = _ln_inputs(shape, h_dtype, gate_dtype, 6)
    y = mx.random.normal(h.shape).astype(h_dtype)
    primals = [h, gate, y]
    out = fused.gated_residual(*primals)
    assert out.dtype == mx.result_type(*primals)
    _assert_close(out, fused.gated_residual_reference(*_f32(primals)))
    cot = mx.random.normal(h.shape).astype(out.dtype)
    _, grads = mx.vjp(fused.gated_residual, primals, [cot])
    _, refs = mx.vjp(fused.gated_residual_reference, _f32(primals), _f32([cot]))
    _grads_close(grads, primals, refs)
