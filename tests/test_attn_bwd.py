"""Tests for tinytune.ops.attn_bwd against fp32 references and MLX's VJP."""
import mlx.core as mx
import numpy as np
import pytest

from tinytune.ops import attn_bwd, flash_attn

D = 128


def _inputs(n, heads=2, seed=0):
    mx.random.seed(seed)
    shape = (1, heads, n, D)
    q, k = (
        (mx.random.normal(shape) * 0.5).astype(mx.bfloat16) for _ in range(2))
    v, do = (mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2))
    return q, k, v, do


def _ref_grads(q, k, v, do, scale):
    """fp32 autodiff of softmax attention on the bf16 inputs."""

    def f(q, k, v):
        s = (q @ k.swapaxes(-1, -2)) * scale
        return mx.softmax(s, axis=-1) @ v

    f32 = [x.astype(mx.float32) for x in (q, k, v)]
    return mx.vjp(f, f32, [do.astype(mx.float32)])[1]


def f(x):
    """fp32 copy."""
    return x.astype(mx.float32)


def _rel(a, b):
    a, b = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.mark.parametrize("n", [128, 256, 512])
def test_probs_and_dscores(n):
    """P and dS against fp32 from the same L and delta: <= 1 bf16 ulp scale."""
    q, k, v, do = _inputs(n)
    scale = D**-0.5
    l2 = flash_attn.row_logsumexp2(q, k, scale)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    delta = (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1)
    p, ds = attn_bwd.probs_and_dscores(q, k, v, do, l2, delta, scale=scale)
    s = f(q) @ f(k).swapaxes(-1, -2)
    p_ref = mx.power(2.0, s * (scale * attn_bwd.LOG2E) - l2[..., None])
    ds_ref = scale * p_ref * (f(do) @ f(v).swapaxes(-1, -2) - delta[..., None])
    assert _rel(p, p_ref) < 2**-7
    assert _rel(ds, ds_ref) < 2**-7


@pytest.mark.parametrize("n", [256, 1024])
def test_attention_bwd_vs_mlx(n):
    """dq / dk / dv error vs fp32 no worse than 1.5x MLX's own bf16 VJP."""
    q, k, v, do = _inputs(n)
    scale = D**-0.5
    ref = _ref_grads(q, k, v, do, scale)

    def mlx_sdpa(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

    mlx_g = mx.vjp(mlx_sdpa, [q, k, v], [do])[1]
    ours = mx.vjp(
        lambda q, k, v: attn_bwd.scaled_dot_product_attention(q, k, v, scale),
        [q, k, v], [do])
    assert _rel(ours[0][0], mlx_sdpa(q, k, v)) < 2**-7
    for name, g, m, r in zip("qkv", ours[1], mlx_g, ref):
        e_ours, e_mlx = _rel(g, r), _rel(m, r)
        print(name, n, e_ours, e_mlx)
        assert e_ours <= 1.5 * e_mlx + 1e-3, (name, e_ours, e_mlx)
