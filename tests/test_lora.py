"""Tests for the frozen base linears in ``tinytune.lora``.

``Bf16BaseLinear`` must give the same dX as ``nn.Linear`` bit for bit. Its
forward rounds the matmul to bf16 before adding the bias, where
``nn.Linear`` uses a fused ``addmm``; each of the three roundings is at
most half a bf16 ulp (2^-9 relative), so the forward may differ by up to
2^-7 of ``|xW^T| + |b|``.
``Int8BaseLinear`` is compared with the numpy W8A8G8 reference; the 2%
bound on max error relative to max output allows the one-code flips
documented in ``tinytune.quant``.
"""
from mflux.models.flux2.model.flux2_transformer.feed_forward import Flux2FeedForward
import mlx.core as mx
from mlx import nn
import numpy as np

from tinytune import lora
from tinytune import quant


def _setup(seed=0):
    mx.random.seed(seed)
    lin = nn.Linear(512, 256)
    lin.set_dtype(mx.bfloat16)
    x = mx.random.normal((2, 48, 512)).astype(mx.bfloat16)
    dy = mx.random.normal((2, 48, 256)).astype(mx.bfloat16)
    return lin, x, dy


def _vjp(module, x, dy):
    (y,), (dx,) = mx.vjp(module, [x], [dy])
    return np.array(y.astype(mx.float32)), np.array(dx.astype(mx.float32))


def test_bf16_base_linear_matches_nn_linear():
    """dX is bit-identical; the forward is within the double rounding."""
    lin, x, dy = _setup()
    y_ref, dx_ref = _vjp(lin, x, dy)
    y, dx = _vjp(lora.Bf16BaseLinear(lin), x, dy)
    np.testing.assert_array_equal(dx, dx_ref)
    xw = np.array((x.astype(mx.float32) @ lin.weight.astype(mx.float32).T))
    bias = np.array(lin.bias.astype(mx.float32))
    assert np.all(np.abs(y - y_ref) <= 2.0**-7 * (np.abs(xw) + np.abs(bias)))


def test_int8_base_linear_matches_reference():
    """Forward and dX agree with ``quant.linear_forward`` / dX."""
    lin, x, dy = _setup(1)
    w = np.array(lin.weight.astype(mx.float32))
    b = np.array(lin.bias.astype(mx.float32))
    w_q, s_w = quant.quantize_rows(w)
    xf = np.array(x.astype(mx.float32)).reshape(-1, 512)
    dyf = np.array(dy.astype(mx.float32)).reshape(-1, 256)
    y_ref = quant.linear_forward(xf, w_q, s_w, b)
    dx_ref = quant.linear_backward_dx(dyf, w_q, s_w)
    y, dx = _vjp(lora.Int8BaseLinear(lin), x, dy)
    for got, ref in ((y.reshape(-1, 256), y_ref), (dx.reshape(-1,
                                                              512), dx_ref)):
        rel = np.abs(got - ref).max() / np.abs(ref).max()
        assert rel < 0.02, rel


def test_convert_base_linears_counts_block_linears():
    """Only linears under the block roots are replaced."""

    class Block(nn.Module):

        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(128, 256)

    class Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(128, 128)
            self.transformer_blocks = [Block()]
            self.single_transformer_blocks = [Block(), Block()]

    model = Model()
    assert lora.convert_base_linears(model, "int8") == 3
    assert isinstance(model.single_transformer_blocks[1].proj,
                      lora.Int8BaseLinear)
    assert isinstance(model.embed, nn.Linear)


def test_fused_single_attention_matches_stock():
    """Fused to_out input gives the stock output and gradients (fp32 input).

    Only the elementwise math moves into a kernel (fp32 per element, same
    operation order), so differences are fast-math ``exp`` ulps.
    """
    mx.random.seed(3)
    attn = lora.Flux2ParallelSelfAttention(dim=64, heads=2, dim_head=32)
    x = mx.random.normal((1, 24, 64))
    cot = mx.random.normal((1, 24, 64))

    def run():
        (y,), (dx,) = mx.vjp(lambda x: attn(x, None), [x], [cot])
        return np.array(y), np.array(dx)

    y_ref, dx_ref = run()
    blocks = _SingleBlocks(attn)
    lora.set_fused_single_attention(blocks, "swiglu")
    y, dx = run()
    np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dx, dx_ref, rtol=1e-4, atol=1e-5)
    # Fused norm + RoPE drops stock's bf16 rounding of q / k after the norm,
    # so agreement is at bf16 level: within 2^-5 of the largest value (a few
    # bf16 ulps once the q / k differences pass through attention).
    rope = _rope_tables(24, 16)
    (y_ref,), (dx_ref,) = _stock_vjp(attn, blocks, x, cot, rope)
    lora.set_fused_single_attention(blocks, "swiglu_norm_rope")
    (y,), (dx,) = mx.vjp(lambda x: attn(x, rope), [x], [cot])
    for got, ref in ((y, y_ref), (dx, dx_ref)):
        err = np.abs(np.array(got) - np.array(ref)).max()
        assert err <= 2.0**-5 * np.abs(np.array(ref)).max(), err


def test_fused_double_blocks_match_stock():
    """Fused double-stream attention and FF give stock outputs and grads.

    With fp32 inputs stock q / k stay fp32 between the norm and RoPE, so
    there is no rounding to drop: differences are fp32 summation order and
    fast-math ``exp`` / ``rsqrt``, bounded by 1e-4 of the largest value
    (measured: at most 1.4e-5 absolute).
    """
    mx.random.seed(5)
    block = nn.Module()
    block.attn = lora.Flux2Attention(dim=64,
                                     heads=2,
                                     dim_head=32,
                                     added_kv_proj_dim=64)
    block.ff = Flux2FeedForward(dim=64, mult=3.0)
    block.ff_context = Flux2FeedForward(dim=64, mult=3.0)
    blocks = _DoubleBlocks(block)
    img, txt = mx.random.normal((1, 24, 64)), mx.random.normal((1, 8, 64))
    cots = [mx.random.normal((1, 24, 64)), mx.random.normal((1, 8, 64))]
    rope = _rope_tables(32, 16)

    def run():
        outs, grads = mx.vjp(
            lambda img, txt: block.attn(img, txt, rope) + (block.ff(img),),
            [img, txt], cots + [cots[0]])
        return [np.array(a) for a in list(outs) + list(grads)]

    refs = run()
    lora.set_fused_double_blocks(blocks, True)
    assert isinstance(block.ff_context.act, lora.FusedSwiGLU)
    for got, ref in zip(run(), refs):
        assert np.abs(got - ref).max() <= 1e-4 * np.abs(ref).max()


def test_fused_norm_mod_blocks_match_stock():
    """Fused LayerNorm + modulation and gated residuals match stock blocks.

    With fp32 residuals and modulation stock rounds nothing in between, so
    the bound is fp32-level, as in ``test_fused_double_blocks_match_stock``.
    """
    mx.random.seed(6)
    double = lora.Flux2TransformerBlock(dim=64,
                                        num_attention_heads=2,
                                        attention_head_dim=32)
    single = lora.Flux2SingleTransformerBlock(dim=64,
                                              num_attention_heads=2,
                                              attention_head_dim=32)
    img, txt = mx.random.normal((1, 24, 64)), mx.random.normal((1, 8, 64))
    cots = [mx.random.normal((1, 8, 64)), mx.random.normal((1, 24, 64))]
    rope = _rope_tables(32, 16)

    def mods(n):
        return tuple(0.3 * mx.random.normal((1, 1, 64)) for _ in range(n))

    mod_img, mod_txt, mod_single = (mods(3), mods(3)), (mods(3),
                                                        mods(3)), mods(3)

    def run():
        outs, grads = mx.vjp(
            lambda img, txt: double(img, txt, mod_img, mod_txt, rope) +
            (single(mx.concatenate([txt, img], axis=1), mod_single, rope),),
            [img, txt], cots + [mx.concatenate(cots, axis=1)])
        return [np.array(a) for a in list(outs) + list(grads)]

    refs = run()
    model = nn.Module()
    model.transformer_blocks = [double]
    model.single_transformer_blocks = [single]
    lora.set_fused_norm_mod(model, True)
    assert isinstance(single, lora.FusedNormModSingleBlock)
    for got, ref in zip(run(), refs):
        assert np.abs(got - ref).max() <= 1e-4 * np.abs(ref).max()


def _rope_tables(seq, half_dim):
    angles = mx.random.uniform(0, 6.28, (seq, half_dim))
    return mx.cos(angles), mx.sin(angles)


def _stock_vjp(attn, blocks, x, cot, rope):
    lora.set_fused_single_attention(blocks, None)
    return mx.vjp(lambda x: attn(x, rope), [x], [cot])


class _SingleBlocks:
    """Minimal transformer stand-in holding one single-stream block."""

    def __init__(self, attn):
        block = nn.Module()
        block.attn = attn
        self.single_transformer_blocks = [block]


class _DoubleBlocks:
    """Minimal transformer stand-in holding one double-stream block."""

    def __init__(self, block):
        self.transformer_blocks = [block]
