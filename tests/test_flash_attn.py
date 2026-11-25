"""Tests for the flash attention backward against an fp32 reference.

Error metric: max |grad - ref| / max |ref| per gradient, the reference being
the VJP of an explicit fp32 softmax attention on the same (bf16-rounded)
inputs. The MLX bf16 VJP (``mx.fast.scaled_dot_product_attention``) is
measured against the same reference; it rounds S / P / dS to bf16 between its
GEMMs and its gradients to bf16 at the end, which costs ~0.4% relative error.
Ours keeps S / P / dP in fp32 and only rounds P / dS to bf16 as GEMM inputs
and the result at the end. Both land at 0.3-0.5%, about one bf16 step
(2^-8 = 0.39%) of the largest gradient, and which one is lower changes with
the seed (N=200: ours 0.41% vs MLX 0.33% on dQ, N=512: 0.35% vs 0.43%). So
we require being within 1.5x of MLX's error on every gradient and below
0.6%, i.e. at most ~1.5 bf16 steps.
"""
import mlx.core as mx
import pytest

from tinytune.ops import flash_attn

HEADS = 2
HEAD_DIM = 128


def _inputs(n, seed):
    mx.random.seed(seed)
    shape = (1, HEADS, n, HEAD_DIM)
    q, k = [
        (mx.random.normal(shape) * 0.5).astype(mx.bfloat16) for _ in range(2)
    ]
    v, do = [mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2)]
    return q, k, v, do


def _reference_attention(scale):

    def attention(q, k, v):
        s = (q * scale) @ k.swapaxes(-1, -2)
        return mx.softmax(s, axis=-1) @ v

    return attention


def _vjp(fn, q, k, v, do, dtype):
    _, grads = mx.vjp(fn, [x.astype(dtype) for x in (q, k, v)],
                      [do.astype(dtype)])
    return [g.astype(mx.float32) for g in grads]


def _rel_errors(grads, ref):
    return [(mx.abs(g - r).max() / mx.abs(r).max()).item()
            for g, r in zip(grads, ref)]


@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("n", [200, 512, 1000])
def test_backward_matches_fp32(n, split):
    """dQ / dK / dV within 1.5x of MLX's bf16 VJP error, N unaligned too."""
    q, k, v, do = _inputs(n, seed=n)
    scale = HEAD_DIM**-0.5
    ref = _vjp(_reference_attention(scale), q, k, v, do, mx.float32)
    mlx_err = _rel_errors(
        _vjp(
            lambda a, b, c: mx.fast.scaled_dot_product_attention(
                a, b, c, scale=scale), q, k, v, do, mx.bfloat16), ref)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    ours = flash_attn.flash_attention_bwd(q, k, v, o, do, scale, split=split)
    ours_err = _rel_errors([g.astype(mx.float32) for g in ours], ref)
    for name, ours_e, mlx_e in zip("qkv", ours_err, mlx_err):
        assert ours_e <= 1.5 * mlx_e and ours_e < 6e-3, (
            f"d{name}: ours {ours_e:.4%} vs mlx {mlx_e:.4%} (n={n})")


def test_custom_function_uses_flash_backward():
    """The custom_function VJP equals calling the backward directly."""
    q, k, v, do = _inputs(300, seed=1)
    scale = HEAD_DIM**-0.5
    _, grads = mx.vjp(
        lambda a, b, c: flash_attn.scaled_dot_product_attention(a, b, c, scale),
        [q, k, v], [do])
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    direct = flash_attn.flash_attention_bwd(q, k, v, o, do, scale)
    for g, d in zip(grads, direct):
        assert mx.array_equal(g, d).item()
