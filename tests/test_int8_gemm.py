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


def test_quantize_rows_stochastic_matches_reference():
    """SR codes of dY * s_w match the numpy hash reference, also grouped."""
    xb, xf = _bf16((70, 1024), 7)
    col = np.random.default_rng(8).uniform(0.1, 2.0, 1024).astype(np.float32)
    seed = quant.sr_seed(1234, 56, 78)
    for group in (None, 128):
        codes, scale = int8_gemm.quantize_rows(xb, mx.array(col), group, seed)
        ref = quant.quantize_rows(xf * col[None], "stochastic", seed, group)
        _check_codes(np.array(codes), np.array(scale), *ref)
    nearest, _ = int8_gemm.quantize_rows(xb, mx.array(col))
    assert (np.array(codes) != np.array(nearest)).mean() > 0.3


def test_quantize_rows_long_rows():
    """Klein's long rows (1024 threads, up to 7 float4 each in registers;
    9216 leaves the last float4 slot partly empty) from fp32 input, nearest
    and SR with a column scale."""
    for k in (9216, 12288, 27648):
        x = np.random.default_rng(k).standard_normal((8, k)).astype(np.float32)
        x[5, k - 1] = 40.0  # outlier in the last float4 of the row
        xf = np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32))
        codes, scale = int8_gemm.quantize_rows(mx.array(x))
        _check_codes(np.array(codes), np.array(scale), *quant.quantize_rows(xf))
        col = np.random.default_rng(1).uniform(0.1, 2.0, k).astype(np.float32)
        seed = quant.sr_seed(1, 2, 3)
        codes, scale = int8_gemm.quantize_rows(mx.array(x),
                                               mx.array(col),
                                               seed=seed)
        _check_codes(np.array(codes), np.array(scale),
                     *quant.quantize_rows(xf * col[None], "stochastic", seed))


def test_quantize_rows_partial_simdgroup():
    """Row lengths whose float4 count is not a multiple of 32 (520: 130
    float4) still reduce the amax over every thread (K3, #3)."""
    for k in (520, 1000, 4):
        x = np.random.default_rng(k).standard_normal((6, k)).astype(np.float32)
        x[2, k - 1] = 50.0  # the largest value in the last float4
        xf = np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32))
        codes, scale = int8_gemm.quantize_rows(mx.array(x))
        _check_codes(np.array(codes), np.array(scale), *quant.quantize_rows(xf))


def test_quantize_rows_stochastic_unbiased():
    """Over 400 seeds the mean of code * scale is the input, per element."""
    xb, xf = _bf16((16, 512), 9)
    total = mx.zeros(xb.shape, dtype=mx.float32)
    for step in range(400):
        codes, scale = int8_gemm.quantize_rows(xb,
                                               seed=quant.sr_seed(0, step, 5))
        total = total + codes.astype(mx.float32) * scale[:, None]
    mean = np.array(total) / 400
    s = np.array(quant.quantize_rows(xf)[1])[:, None]
    err = (mean - xf) / np.where(s > 0, s, 1)
    # One draw has std <= s / 2, so the mean of 400 has std <= s / 40:
    # 6 sigma per element, and the average bias far tighter.
    assert np.abs(err).max() < 0.15 and abs(
        err.mean()) < 0.01, (np.abs(err).max(), err.mean())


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


def test_quantize_grouped_matches_reference():
    """Per-(row, group) codes and scales, with the column multiplier."""
    xb, xf = _bf16((20, 1024), 10)
    col = np.random.default_rng(11).uniform(0.1, 2.0, 1024).astype(np.float32)
    codes, scale = int8_gemm.quantize_rows(xb, mx.array(col), group=128)
    assert scale.shape == (20, 8)
    _check_codes(np.array(codes), np.array(scale),
                 *quant.quantize_rows(xf * col[None], group=128))


def test_grouped_gemm_matches_reference():
    """Grouped GEMM equals ``quant.grouped_matmul`` up to fp32 summation.

    Group sums are fp32, so the order of the per-group adds can move the
    result by a few fp32 ulps before the bf16 rounding, which can flip the
    rounded value by one bf16 ulp; tolerance is one ulp (2^-7) plus 1e-5
    relative to the largest output.
    """
    rng = np.random.default_rng(12)
    m, k, n = 136, 1024, 256
    a = rng.integers(-127, 128, (m, k), dtype=np.int8)
    b = rng.integers(-127, 128, (n, k), dtype=np.int8)
    sb = rng.uniform(1e-3, 1e-2, n).astype(np.float32)
    for group in (128, 256, 512):
        sa = rng.uniform(1e-3, 1e-2, (m, k // group)).astype(np.float32)
        ref = quant.grouped_matmul(a, sa, b.T, group) * sb[None]
        ref_bf16 = np.array(
            mx.array(ref).astype(mx.bfloat16).astype(mx.float32))
        for transpose_b, bb in ((True, b), (False, np.ascontiguousarray(b.T))):
            y = int8_gemm.gemm(mx.array(a),
                               mx.array(bb),
                               mx.array(sa),
                               mx.array(sb),
                               transpose_b=transpose_b,
                               group=group)
            y = np.array(y.astype(mx.float32))
            tol = 2 * BF16_REL * np.abs(ref_bf16) + 1e-5 * np.abs(ref).max()
            assert np.all(np.abs(y - ref_bf16) <= tol), (group, transpose_b)


def test_smoothquant_matches_reference():
    """SmoothQuant with existing slots: x / s via ``col_scale``, dX via ``sb``.

    Forward ``(x / s) @ (W * s).T`` and dX ``(dY @ (W * s)) / s`` must equal
    the numpy reference on the same smoothed operands (one-code flips aside).
    """
    xb, xf = _bf16((64, 512), 13)
    rng = np.random.default_rng(14)
    w = rng.standard_normal((256, 512)).astype(np.float32)
    s = rng.uniform(0.25, 4.0, 512).astype(np.float32)
    inv_s = (1.0 / s).astype(np.float32)
    w_q, s_w = quant.quantize_rows(w * s[None])
    codes, scale = int8_gemm.quantize_rows(xb, mx.array(inv_s))
    y = int8_gemm.gemm(codes, mx.array(w_q), scale, mx.array(s_w))
    ref = quant.linear_forward(xf * inv_s[None], w_q, s_w)
    rel = np.abs(np.array(y.astype(mx.float32)) - ref).max() / np.abs(ref).max()
    assert rel < 0.02, rel

    dyb, dyf = _bf16((64, 256), 15)
    g, s_g = int8_gemm.quantize_rows(dyb, mx.array(s_w))
    dx = int8_gemm.gemm(g,
                        mx.array(w_q),
                        s_g,
                        mx.array(inv_s),
                        transpose_b=False)
    ref = quant.linear_backward_dx(dyf, w_q, s_w) * inv_s[None]
    rel = np.abs(np.array(dx.astype(mx.float32)) -
                 ref).max() / np.abs(ref).max()
    assert rel < 0.02, rel


def test_fp32_input_and_addend_match_cast_path():
    """fp32 input to the quantizer and the GEMM addend are bit-identical to
    casting to bf16 first and adding in MLX afterwards (no new numerics)."""
    rng = np.random.default_rng(9)
    x = mx.array(rng.standard_normal((70, 256)).astype(np.float32))
    w_q, s_w = int8_gemm.quantize_rows(
        mx.array(rng.standard_normal((128, 256))).astype(mx.bfloat16))
    col = mx.array(rng.uniform(0.5, 2.0, 256).astype(np.float32))
    seed = mx.array([77], dtype=mx.uint32)
    for kwargs in ({}, {"col_scale": col, "seed": seed}):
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


def _check_lora_epilogue(got, base, h, w, out_dtype):
    """``got`` vs float64 ``base + h @ w``: the epilogue sums the R products
    in fp32 (R * 2^-24 of sum |h_r w_r|) and rounds once to the output; a
    bf16 output also rounds the product sum to bf16 first (as MLX would)."""
    h64 = np.array(h.astype(mx.float32)).astype(np.float64)
    w64 = np.array(w.astype(mx.float32)).astype(np.float64)
    lora, bound = h64 @ w64, np.abs(h64) @ np.abs(w64)
    expect = np.array(base).astype(np.float64) + lora
    ulp = 2.0**-24 if out_dtype == mx.float32 else 2.0**-8
    lora_ulp = 0.0 if out_dtype == mx.float32 else 2.0**-8
    err = np.abs(np.array(got.astype(mx.float32)) - expect)
    tol = (h.shape[1] * 2.0**-24 * bound + lora_ulp * np.abs(lora) +
           ulp * np.abs(expect))
    assert np.all(err <= tol * (1 + 1e-6)), np.max(err - tol)


def test_lora_epilogue_against_float64():
    """The rank-R epilogue is exact fp32 against a float64 reference, in
    both layouts. (MLX's GPU fp32 matmul, which the addend path uses, is
    not: measured ~1e-3 of sum |h_r w_r|, 05_K2_lepi_diag, so the two paths
    are compared in tests/test_lora.py at that level.)"""
    rng = np.random.default_rng(10)
    m, k, n, r = 70, 256, 384, 16
    w_q, s_w = int8_gemm.quantize_rows(
        mx.array(rng.standard_normal((n, k))).astype(mx.bfloat16))
    for dtype in (mx.float32, mx.bfloat16):
        x = mx.array(rng.standard_normal((m, k)).astype(np.float32))
        codes, s_x = int8_gemm.quantize_rows(x)
        h = mx.array(rng.standard_normal(
            (m, r)).astype(np.float32)).astype(dtype)
        w = mx.array(rng.standard_normal(
            (r, n)).astype(np.float32)).astype(dtype)
        base = int8_gemm.gemm(codes, w_q, s_x, s_w, out_dtype=mx.float32)
        got = int8_gemm.gemm(codes, w_q, s_x, s_w, lora=(h, w), out_dtype=dtype)
        _check_lora_epilogue(got, base, h, w, dtype)
    dy = mx.array(rng.standard_normal((m, n)).astype(np.float32))
    g, s_g = int8_gemm.quantize_rows(dy, s_w)
    ones = mx.ones((k,), dtype=mx.float32)
    d_h = mx.array(rng.standard_normal((m, r)).astype(np.float32))
    a_t = mx.array(rng.standard_normal((k, r)).astype(np.float32)).T
    base = int8_gemm.gemm(g,
                          w_q,
                          s_g,
                          ones,
                          transpose_b=False,
                          out_dtype=mx.float32)
    got = int8_gemm.gemm(g,
                         w_q,
                         s_g,
                         ones,
                         transpose_b=False,
                         lora=(d_h, a_t),
                         out_dtype=mx.float32)
    _check_lora_epilogue(got, base, d_h, a_t, mx.float32)


def _check_lora_h(h, x, a):
    """``h`` vs float64 ``x @ a``: within fp32 summation error, and no worse
    than MLX's ``mx.matmul`` on the same inputs (the path it replaces)."""
    x64 = np.array(x.astype(mx.float32)).astype(np.float64)
    a64 = np.array(a.astype(mx.float32)).astype(np.float64)
    ref, bound = x64 @ a64, np.abs(x64) @ np.abs(a64)
    out_ulp = 0.0 if x.dtype == mx.float32 else 2.0**-8
    err = np.abs(np.array(h.astype(mx.float32)) - ref)
    tol = x.shape[1] * 2.0**-24 * bound + out_ulp * np.abs(ref)
    assert np.all(err <= tol * (1 + 1e-6)), np.max(err - tol)
    mlx_err = np.abs(np.array(mx.matmul(x, a).astype(mx.float32)) - ref)
    assert err.max() <= mlx_err.max() and err.mean() <= mlx_err.mean(), (
        err.max(), mlx_err.max(), err.mean(), mlx_err.mean())


def test_quantize_rows_lora():
    """Codes / scales bit-identical to ``quantize_rows`` (nearest and SR with
    a column scale), ``h = x @ a`` from the raw input against float64, for
    the one-pass (K <= 12288) and two-pass (27648) kernels."""
    rng = np.random.default_rng(11)
    for k, dtype in ((3072, mx.float32), (3072, mx.bfloat16),
                     (12288, mx.float32), (27648, mx.float32), (520,
                                                                mx.float32)):
        x = rng.standard_normal((48, k)).astype(np.float32)
        x[3] = 0.0
        x[5, k - 1] = 40.0
        x = mx.array(x).astype(dtype)
        a = mx.array(rng.standard_normal(
            (k, 16)).astype(np.float32) * 0.02).astype(dtype)
        col = mx.array(rng.uniform(0.1, 2.0, k).astype(np.float32))
        for cs, seed in ((None, None), (col, quant.sr_seed(1, 2, 3))):
            codes, scale, h = int8_gemm.quantize_rows_lora(x, a, cs, seed)
            if k % 128:
                # quantize_rows needs K / 4 to be a multiple of 32 here.
                xf = np.array(x.astype(mx.bfloat16).astype(mx.float32))
                if cs is not None:
                    xf = xf * np.array(cs)[None]
                _check_codes(
                    np.array(codes), np.array(scale),
                    *quant.quantize_rows(xf,
                                         "stochastic" if seed else "nearest",
                                         seed))
            else:
                ref_codes, ref_scale = int8_gemm.quantize_rows(x, cs, seed=seed)
                assert np.array_equal(np.array(codes), np.array(ref_codes))
                assert np.array_equal(np.array(scale), np.array(ref_scale))
            assert h.dtype == dtype
            _check_lora_h(h, x, a)
