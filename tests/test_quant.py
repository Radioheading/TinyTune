"""Tests for the numpy reference of the W8A8G8 format."""
import numpy as np

from tinytune import quant


def test_quantize_rows_error_bound():
    """Nearest rounding error is at most half a step per element."""
    x = np.random.default_rng(0).standard_normal((64, 256)).astype(np.float32)
    q, s = quant.quantize_rows(x)
    assert np.all(
        np.abs(q.astype(np.float32) * s[:, None] - x) <= 0.5 * s[:, None] +
        1e-7)


def test_stochastic_rounding_unbiased():
    """Averaged over draws, stochastic rounding reproduces the input."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 128)).astype(np.float32)
    mean = np.mean([
        q * s[:, None] for q, s in (quant.quantize_rows(x, "stochastic", rng)
                                    for _ in range(2000))
    ],
                   axis=0)
    _, s = quant.quantize_rows(x)
    assert np.abs(mean - x).max() < 0.1 * s.max()


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_linear_close_to_fp32():
    """Forward and dX stay within 2% of the fp32 linear on Gaussian data."""
    rng = np.random.default_rng(0)
    x, w, dy = (rng.standard_normal(s).astype(np.float32)
                for s in ((128, 512), (256, 512), (128, 256)))
    w_q, s_w = quant.quantize_rows(w)
    assert _rel(quant.linear_forward(x, w_q, s_w), x @ w.T) < 0.02
    assert _rel(quant.linear_backward_dx(dy, w_q, s_w), dy @ w) < 0.02


def test_grouped_close_to_fp32_and_matches_whole_row():
    """Grouped scales are no worse than per-row; group = K is per-row."""
    rng = np.random.default_rng(1)
    x, w, dy = (rng.standard_normal(s).astype(np.float32)
                for s in ((64, 512), (256, 512), (64, 256)))
    x[:, :8] *= 30.0  # outlier columns: grouping should help here
    w_q, s_w = quant.quantize_rows(w)
    ref = x @ w.T
    err_row = _rel(quant.linear_forward(x, w_q, s_w), ref)
    err_grp = _rel(quant.linear_forward(x, w_q, s_w, group=128), ref)
    assert err_grp < err_row, (err_grp, err_row)
    np.testing.assert_allclose(quant.linear_forward(x, w_q, s_w, group=512),
                               quant.linear_forward(x, w_q, s_w),
                               rtol=1e-5,
                               atol=1e-5)
    assert _rel(quant.linear_backward_dx(dy, w_q, s_w, group=128),
                dy @ w) < 0.02
