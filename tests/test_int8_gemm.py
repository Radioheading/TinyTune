"""Tests for the int8 quantize / GEMM kernels against ``tinytune.quant``.

Tolerances: codes may differ from the numpy reference by 1 where Metal's
fast-math reciprocal moves ``v * inv`` across a rounding boundary (see
``tinytune.quant``); with identical codes the int32 accumulation is exact,
so the GEMM output differs from the reference only by the final bf16
rounding plus fp32 epilogue error (<= 2^-8 relative, one rounding of each).
"""
import mlx.core as mx
import numpy as np

from tinytune import quant
from tinytune.ops import int8_gemm

BF16_REL = 2.0**-8  # two bf16 roundings of at most 2^-9 each


def _bf16(shape, seed):
    x = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    x[3] = 0.0  # all-zero row
    x[5, 7] = 40.0  # outlier
    xb = mx.array(x).astype(mx.bfloat16)
    return xb, np.array(xb.astype(mx.float32))


def _check_codes(codes, scale, ref_codes, ref_scale):
    np.testing.assert_allclose(scale, ref_scale, rtol=1e-6)
    diff = np.abs(codes.astype(np.int32) - ref_codes.astype(np.int32))
    assert diff.max() <= 1 and diff.mean() < 1e-3, (diff.max(), diff.mean())


def test_quantize_rows_matches_reference():
    """Codes and scales agree with the numpy reference."""
    xb, xf = _bf16((70, 1024), 0)
    codes, scale = int8_gemm.quantize_rows(xb)
    _check_codes(np.array(codes), np.array(scale), *quant.quantize_rows(xf))
    assert np.array(scale)[3] == 0 and not np.array(codes)[3].any()


def test_quantize_rows_column_scale():
    """The fp32 column multiplier (dY * s_w) is applied before quantizing."""
    xb, xf = _bf16((33, 512), 1)
    col = np.random.default_rng(2).uniform(0.1, 2.0, 512).astype(np.float32)
    codes, scale = int8_gemm.quantize_rows(xb, mx.array(col))
    _check_codes(np.array(codes), np.array(scale),
                 *quant.quantize_rows(xf * col[None]))


def test_quantize_rows_long_rows():
    """Klein's long rows (1024 threads, up to 7 float4 each in registers;
    9216 leaves the last float4 slot partly empty) from fp32 input, without
    and with a column scale."""
    for k in (9216, 12288, 27648):
        x = np.random.default_rng(k).standard_normal((8, k)).astype(np.float32)
        x[5, k - 1] = 40.0  # outlier in the last float4 of the row
        xf = np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32))
        codes, scale = int8_gemm.quantize_rows(mx.array(x))
        _check_codes(np.array(codes), np.array(scale), *quant.quantize_rows(xf))
        col = np.random.default_rng(1).uniform(0.1, 2.0, k).astype(np.float32)
        codes, scale = int8_gemm.quantize_rows(mx.array(x), mx.array(col))
        _check_codes(np.array(codes), np.array(scale),
                     *quant.quantize_rows(xf * col[None]))


def test_quantize_rows_partial_simdgroup():
    """Row lengths whose float4 count is not a multiple of 32 (520: 130
    float4) still reduce the amax over every thread (K3, #3)."""
    for k in (520, 1000, 4):
        x = np.random.default_rng(k).standard_normal((6, k)).astype(np.float32)
        x[2, k - 1] = 50.0  # the largest value in the last float4
        xf = np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32))
        codes, scale = int8_gemm.quantize_rows(mx.array(x))
        _check_codes(np.array(codes), np.array(scale), *quant.quantize_rows(xf))


def _ref_epilogue(acc, sa, sb):
    y = acc.astype(np.float32) * (sa[:, None] * sb[None])
    return np.array(mx.array(y).astype(mx.bfloat16).astype(mx.float32))


def _assert_bf16_close(y, ref):
    tol = BF16_REL * np.abs(ref) + 1e-30
    assert np.all(np.abs(y - ref) <= tol), np.max(np.abs(y - ref) / tol)


def test_int8_gemm_transposed_b():
    """Forward layout: ``a[M, K] @ b[N, K].T`` with M not a tile multiple."""
    rng = np.random.default_rng(3)
    a = rng.integers(-127, 128, (200, 384), dtype=np.int8)
    b = rng.integers(-127, 128, (256, 384), dtype=np.int8)
    sa = rng.uniform(1e-3, 1e-2, 200).astype(np.float32)
    sb = rng.uniform(1e-3, 1e-2, 256).astype(np.float32)
    y = int8_gemm.gemm(mx.array(a), mx.array(b), mx.array(sa), mx.array(sb))
    _assert_bf16_close(np.array(y.astype(mx.float32)),
                       _ref_epilogue(quant.int8_matmul(a, b.T), sa, sb))


def test_int8_gemm_plain_b():
    """Backward layout: ``g[M, N] @ W[N, K]`` reading W untransposed."""
    rng = np.random.default_rng(4)
    a = rng.integers(-127, 128, (130, 256), dtype=np.int8)
    b = rng.integers(-127, 128, (256, 512), dtype=np.int8)
    sa = rng.uniform(1e-3, 1e-2, 130).astype(np.float32)
    sb = np.ones(512, dtype=np.float32)
    y = int8_gemm.gemm(mx.array(a),
                       mx.array(b),
                       mx.array(sa),
                       mx.array(sb),
                       transpose_b=False)
    _assert_bf16_close(np.array(y.astype(mx.float32)),
                       _ref_epilogue(quant.int8_matmul(a, b), sa, sb))


def test_int8_linear_matches_reference():
    """quantize + GEMM end to end equals ``quant.linear_forward`` / dX."""
    xb, xf = _bf16((96, 512), 5)
    wf = np.random.default_rng(6).standard_normal((384, 512)).astype(np.float32)
    w_q, s_w = quant.quantize_rows(wf)
    codes, scale = int8_gemm.quantize_rows(xb)
    y = int8_gemm.gemm(codes, mx.array(w_q), scale, mx.array(s_w))
    ref = quant.linear_forward(xf, w_q, s_w)
    rel = np.abs(np.array(y.astype(mx.float32)) - ref).max() / np.abs(ref).max()
    assert rel < 0.02, rel  # one-code flips are allowed, see module docstring

    dyb, dyf = _bf16((96, 384), 7)
    g, s_g = int8_gemm.quantize_rows(dyb, mx.array(s_w))
    dx = int8_gemm.gemm(g,
                        mx.array(w_q),
                        s_g,
                        mx.ones((512,), dtype=mx.float32),
                        transpose_b=False)
    ref = quant.linear_backward_dx(dyf, w_q, s_w)
    rel = np.abs(np.array(dx.astype(mx.float32)) -
                 ref).max() / np.abs(ref).max()
    assert rel < 0.02, rel


def test_bf16_gemm_matches_matmul():
    """The bf16 path of the same kernel agrees with ``mx.matmul``."""
    a, _ = _bf16((150, 256), 8)
    b, _ = _bf16((128, 256), 9)
    for transpose_b, bb in ((True, b), (False, b.T)):
        y = int8_gemm.gemm(a, mx.array(bb), transpose_b=transpose_b)
        ref = mx.matmul(a.astype(mx.float32), b.T.astype(mx.float32))
        err = mx.abs(y.astype(mx.float32) - ref).max().item()
        assert err <= 2 * BF16_REL * mx.abs(ref).max().item(), err


def test_fp32_input_and_addend_match_cast_path():
    """fp32 input to the quantizer and the GEMM addend are bit-identical to
    casting to bf16 first and adding in MLX afterwards (no new numerics)."""
    rng = np.random.default_rng(9)
    x = mx.array(rng.standard_normal((70, 256)).astype(np.float32))
    w_q, s_w = int8_gemm.quantize_rows(
        mx.array(rng.standard_normal((128, 256))).astype(mx.bfloat16))
    col = mx.array(rng.uniform(0.5, 2.0, 256).astype(np.float32))
    for kwargs in ({}, {"col_scale": col}):
        got = int8_gemm.quantize_rows(x, **kwargs)
        ref = int8_gemm.quantize_rows(x.astype(mx.bfloat16), **kwargs)
        for g, r in zip(got, ref):
            np.testing.assert_array_equal(np.array(g), np.array(r))
    codes, s_x = int8_gemm.quantize_rows(x)
    addend = mx.array(rng.standard_normal((70, 128)).astype(np.float32))
    ref = int8_gemm.gemm(codes, w_q, s_x, s_w).astype(mx.float32) + addend
    got = int8_gemm.gemm(codes,
                         w_q,
                         s_x,
                         s_w,
                         addend=addend,
                         out_dtype=mx.float32)
    np.testing.assert_array_equal(np.array(got), np.array(ref))
    dy = mx.array(rng.standard_normal((70, 128)).astype(np.float32))
    g, s_g = int8_gemm.quantize_rows(dy, s_w)
    ones = mx.ones((256,), dtype=mx.float32)
    add_x = mx.array(rng.standard_normal((70, 256)).astype(np.float32))
    ref = int8_gemm.gemm(g, w_q, s_g, ones, transpose_b=False).astype(
        mx.float32) + add_x
    got = int8_gemm.gemm(g,
                         w_q,
                         s_g,
                         ones,
                         transpose_b=False,
                         addend=add_x,
                         out_dtype=mx.float32)
    np.testing.assert_array_equal(np.array(got), np.array(ref))
