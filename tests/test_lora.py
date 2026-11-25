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
import json
import pathlib

from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.flux.model.flux_transformer.common import attention_utils
from mflux.models.flux2.model.flux2_transformer.feed_forward import Flux2FeedForward
import mlx.core as mx
from mlx import nn
import numpy as np
import pytest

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


def test_bf16_attention_close_to_stock():
    """bf16 attention (opt-in) stays within bf16 level of stock fp32.

    q / k / v round to bf16 before attention, so the bound is the 2^-5 of
    the largest value used for the single-stream norm + RoPE fusion.
    """
    mx.random.seed(7)
    model = nn.Module()
    double, single = nn.Module(), nn.Module()
    double.attn = lora.Flux2Attention(dim=64,
                                      heads=2,
                                      dim_head=32,
                                      added_kv_proj_dim=64)
    double.ff = Flux2FeedForward(dim=64, mult=3.0)
    double.ff_context = Flux2FeedForward(dim=64, mult=3.0)
    single.attn = lora.Flux2ParallelSelfAttention(dim=64, heads=2, dim_head=32)
    model.transformer_blocks = [double]
    model.single_transformer_blocks = [single]
    img, txt = mx.random.normal((1, 24, 64)), mx.random.normal((1, 8, 64))
    cots = [mx.random.normal((1, 24, 64)), mx.random.normal((1, 8, 64))]
    rope = _rope_tables(32, 16)

    def run():
        outs, grads = mx.vjp(
            lambda img, txt: double.attn(img, txt, rope) +
            (single.attn(mx.concatenate([txt, img], axis=1), rope),),
            [img, txt], cots + [mx.concatenate(cots[::-1], axis=1)])
        return [np.array(a) for a in list(outs) + list(grads)]

    refs = run()
    lora.set_fused_single_attention(model, "swiglu_norm_rope")
    lora.set_fused_double_blocks(model, True)
    lora.set_bf16_attention(model, True)
    for got, ref in zip(run(), refs):
        assert np.abs(got - ref).max() <= 2.0**-5 * np.abs(ref).max()


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("stochastic", [False, True])
def test_fused_lora_int8_linear_matches_unfused(smooth, stochastic):
    """``FusedLoRAInt8Linear`` equals mflux ``LoRALinear`` over
    ``Int8BaseLinear``: output and dX bit for bit (same roundings, the
    sums move into the GEMM epilogue), LoRA grads to fp32 rounding."""
    mx.random.seed(8)
    lin = nn.Linear(512, 256, bias=False)
    lin.set_dtype(mx.bfloat16)
    s = mx.exp(mx.random.uniform(-1, 1, (512,))) if smooth else None
    seeds = lora.StepSeed(5) if stochastic else None
    module = LoRALinear.from_linear(lin, r=16)
    module.linear = lora.Int8BaseLinear(lin, s=s, seeds=seeds, layer=2)
    module.lora_B = 0.1 * mx.random.normal(module.lora_B.shape)
    x = mx.random.normal((2, 48, 512))
    cot = mx.random.normal((2, 48, 256))

    def run():

        def f(x, a, b):
            module.lora_A, module.lora_B = a, b
            return module(x)

        (y,), grads = mx.vjp(f, [x, module.lora_A, module.lora_B], [cot])
        return [np.array(t) for t in [y] + list(grads)]

    refs = run()
    module.__class__ = lora.FusedLoRAInt8Linear
    got = run()
    for g, r in zip(got[:2], refs[:2]):
        np.testing.assert_array_equal(g, r)
    for g, r in zip(got[2:], refs[2:]):
        np.testing.assert_allclose(g, r, rtol=1e-5, atol=1e-5 * np.abs(r).max())


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_lora_epilogue_matches_addend_path(dtype):
    """``lora_epilogue`` changes only how the rank-16 terms are summed: the
    epilogue in exact fp32, the addend path through MLX's GPU fp32 matmul
    (~1e-3 of sum |terms|, 05_K2_lepi_diag; test_int8_gemm checks the
    epilogue against float64). Output and dX agree within 2^-9 of the
    largest value; LoRA grads are computed the same way, bit for bit."""
    mx.random.seed(9)
    lin = nn.Linear(512, 256, bias=False)
    lin.set_dtype(mx.bfloat16)
    module = LoRALinear.from_linear(lin, r=16)
    module.linear = lora.Int8BaseLinear(lin)
    module.lora_B = 0.1 * mx.random.normal(module.lora_B.shape)
    module.__class__ = lora.FusedLoRAInt8Linear
    x = mx.random.normal((2, 48, 512)).astype(dtype)
    cot = mx.random.normal((2, 48, 256)).astype(dtype)

    def run():

        def f(x, a, b):
            module.lora_A, module.lora_B = a, b
            return module(x)

        (y,), grads = mx.vjp(f, [x, module.lora_A, module.lora_B], [cot])
        return [np.array(t.astype(mx.float32)) for t in [y] + list(grads)]

    refs = run()
    module.lora_epilogue = True
    got = run()
    for g, r in zip(got[:2], refs[:2]):
        assert np.abs(g - r).max() <= 2.0**-9 * np.abs(r).max()
    for g, r in zip(got[2:], refs[2:]):
        np.testing.assert_array_equal(g, r)


@pytest.mark.parametrize("epilogue", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_keep_lora_h_bit_identical(dtype, epilogue):
    """Keeping ``h = x @ A`` from the forward instead of recomputing it in
    the backward reuses the same matmul's value: output and all gradients
    bit for bit."""
    mx.random.seed(10)
    lin = nn.Linear(512, 256, bias=False)
    lin.set_dtype(mx.bfloat16)
    module = LoRALinear.from_linear(lin, r=16)
    module.linear = lora.Int8BaseLinear(lin)
    module.lora_B = 0.1 * mx.random.normal(module.lora_B.shape)
    module.__class__ = lora.FusedLoRAInt8Linear
    module.lora_epilogue = epilogue
    x = mx.random.normal((2, 48, 512)).astype(dtype)
    cot = mx.random.normal((2, 48, 256)).astype(dtype)

    def run():

        def f(x, a, b):
            module.lora_A, module.lora_B = a, b
            return module(x)

        (y,), grads = mx.vjp(f, [x, module.lora_A, module.lora_B], [cot])
        return [np.array(t.astype(mx.float32)) for t in [y] + list(grads)]

    refs = run()
    module.keep_lora_h = True
    for g, r in zip(run(), refs):
        np.testing.assert_array_equal(g, r)


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_lora_in_quant_matches_matmul_path(dtype, stochastic, smooth):
    """``lora_in_quant`` takes ``h = x @ A`` and ``d_h = dY @ B.T`` from the
    quantize kernels (raw x / dY, fp32 sums; test_int8_gemm checks them
    against float64 and against MLX's matmul): the int8 codes are the same,
    so output and dX differ from the matmul path only by the rank-16 sums,
    within 2^-9 of the largest value, and the LoRA grads to fp32 level."""
    mx.random.seed(12)
    lin = nn.Linear(512, 256, bias=False)
    lin.set_dtype(mx.bfloat16)
    s = mx.exp(mx.random.uniform(-1, 1, (512,))) if smooth else None
    seeds = lora.StepSeed(5) if stochastic else None
    module = LoRALinear.from_linear(lin, r=16)
    module.linear = lora.Int8BaseLinear(lin, s=s, seeds=seeds, layer=2)
    module.lora_B = 0.1 * mx.random.normal(module.lora_B.shape)
    module.__class__ = lora.FusedLoRAInt8Linear
    module.keep_lora_h = True
    x = mx.random.normal((2, 48, 512)).astype(dtype)
    cot = mx.random.normal((2, 48, 256)).astype(dtype)

    def run():

        def f(x, a, b):
            module.lora_A, module.lora_B = a, b
            return module(x)

        (y,), grads = mx.vjp(f, [x, module.lora_A, module.lora_B], [cot])
        return [np.array(t.astype(mx.float32)) for t in [y] + list(grads)]

    refs = run()
    module.lora_in_quant = True
    got = run()
    for g, r in zip(got[:2], refs[:2]):
        assert np.abs(g - r).max() <= 2.0**-9 * np.abs(r).max()
    # LoRA grads against float64 (scale 1): no worse than the matmul path.
    x64 = np.array(x.astype(mx.float32)).reshape(-1, 512).astype(np.float64)
    c64 = np.array(cot.astype(mx.float32)).reshape(-1, 256).astype(np.float64)
    a64 = np.array(module.lora_A.astype(dtype).astype(mx.float32)).astype(
        np.float64)
    b64 = np.array(module.lora_B.astype(dtype).astype(mx.float32)).astype(
        np.float64)
    exact = [x64.T @ (c64 @ b64.T), (x64 @ a64).T @ c64]
    for g, r, e in zip(got[2:], refs[2:], exact):
        assert np.abs(g - e).max() <= np.abs(r - e).max() * (1 + 1e-3) + (
            2.0**-24 * np.abs(e).max()), (np.abs(g - e).max(),
                                          np.abs(r - e).max())


@pytest.mark.parametrize("bf16_attention", [False, True])
def test_unpack_single_attention_bit_identical(bf16_attention):
    """Reading the projection in place gives the split path's values: same
    kernels' arithmetic, only the copies are gone, so output and dX are
    bit-identical (head dim 128 and an mlp width multiple of 128, as klein).
    """
    mx.random.seed(11)
    attn = lora.Flux2ParallelSelfAttention(dim=256,
                                           heads=2,
                                           dim_head=128,
                                           mlp_ratio=3.0)
    blocks = _SingleBlocks(attn)
    x = mx.random.normal((1, 24, 256))
    cot = mx.random.normal((1, 24, 256))
    rope = _rope_tables(24, 64)

    def run(mode):
        lora.set_fused_single_attention(blocks, mode)
        attn.bf16_attention = bf16_attention
        (y,), (dx,) = mx.vjp(lambda x: attn(x, rope), [x], [cot])
        return np.array(y), np.array(dx)

    for got, ref in zip(run("unpack"), run("swiglu_norm_rope")):
        np.testing.assert_array_equal(got, ref)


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


def test_base_linear_table_matches_h200_order():
    """Layer numbers and names equal QX's list from the h200 emulation."""
    path = pathlib.Path(__file__).parents[1] / "results/sq/base_linears.json"
    with open(path, encoding="utf-8") as f:
        expected = [(l["index"], l["name"]) for l in json.load(f)["layers"]]
    table = lora.base_linear_table(5, 20)
    assert sorted(table.values()) == expected


def test_step_seed_matches_sr_seed():
    """``StepSeed`` wraps mod 2^32 exactly like ``quant.sr_seed``."""
    seeds = lora.StepSeed(train_seed=1234)
    for step in (0, 1, 499, 2**31 + 5):
        seeds.set_step(step)
        for layer in (0, 3, 99):
            assert seeds.layer_seed(layer).item() == quant.sr_seed(
                1234, step, layer)


def _smooth_reference(lin, x, dy, s, seed):
    """numpy forward / dX with SmoothQuant ``s`` and optional SR ``seed``."""
    w = np.array(lin.weight.astype(mx.float32))
    inv_s = (1 / s).astype(np.float32)
    w_q, s_w = quant.quantize_rows(w * s[None])
    xf = np.array(x.astype(mx.float32)).reshape(-1, w.shape[1]) * inv_s
    dyf = np.array(dy.astype(mx.float32)).reshape(-1, w.shape[0])
    rounding = "nearest" if seed is None else "stochastic"
    y = quant.linear_forward(xf, w_q, s_w,
                             np.array(lin.bias.astype(mx.float32)))
    dx = quant.linear_backward_dx(dyf, w_q, s_w, rounding=rounding,
                                  seed=seed) * inv_s
    return w_q, y, dx


def _mean_rel(got, ref):
    """Mean error relative to mean |ref|, after rounding ref to bf16 as the
    module rounds its outputs."""
    ref = np.array(mx.array(ref).astype(mx.bfloat16).astype(mx.float32))
    return np.abs(got.reshape(ref.shape) - ref).mean() / np.abs(ref).mean()


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("stochastic", [False, True])
def test_int8_base_linear_smooth_sr(smooth, stochastic):
    """SmoothQuant and SR dY against ``quant``; SR codes follow the seed.

    The kernels and numpy agree code for code except at rint / floor
    boundaries (fast math): dX matches the bf16-rounded reference (measured
    bit for bit); the forward rounds the GEMM to bf16 and again after the
    bias, so it may be one bf16 ulp off (2^-8). A wrong seed is ~1e-2 off.
    """
    lin, x, dy = _setup(2)
    s = np.ones(512, np.float32)
    if smooth:
        s = np.exp(np.random.default_rng(0).uniform(-2, 2,
                                                    512)).astype(np.float32)
    seeds, layer = (lora.StepSeed(7), 41) if stochastic else (None, None)
    if seeds is not None:
        seeds.set_step(3)
    module = lora.Int8BaseLinear(lin,
                                 s=mx.array(s) if smooth else None,
                                 seeds=seeds,
                                 layer=layer)
    seed = quant.sr_seed(7, 3, layer) if stochastic else None
    w_q, y_ref, dx_ref = _smooth_reference(lin, x, dy, s, seed)
    flips = np.array(module.w_q).astype(np.int32) - w_q
    assert np.abs(flips).max() <= 1 and np.mean(flips != 0) < 1e-3
    y, dx = _vjp(module, x, dy)
    assert _mean_rel(y, y_ref) < 2.0**-8
    err = _mean_rel(dx, dx_ref)
    assert err < 2e-4, err
    if stochastic:
        _, _, dx_other = _smooth_reference(lin, x, dy, s, seed + 1)
        assert _mean_rel(dx, dx_other) > 1e-2


def _fake_klein(n_double, n_single):
    """Blocks with klein's base-linear paths (128 x 128); one LoRALinear."""

    def linears(*names):
        holder = nn.Module()
        for name in names:
            setattr(holder, name, nn.Linear(128, 128, bias=False))
        return holder

    class Double(nn.Module):

        def __init__(self):
            super().__init__()
            self.attn = linears("to_q", "to_k", "to_v", "to_out", "add_q_proj",
                                "add_k_proj", "add_v_proj", "to_add_out")
            self.attn.to_q = LoRALinear.from_linear(self.attn.to_q)
            self.ff = linears("linear_in", "linear_out")
            self.ff_context = linears("linear_in", "linear_out")

    class Single(nn.Module):

        def __init__(self):
            super().__init__()
            self.attn = linears("to_qkv_mlp_proj", "to_out")

    model = nn.Module()
    model.transformer_blocks = [Double() for _ in range(n_double)]
    model.single_transformer_blocks = [Single() for _ in range(n_single)]
    return model


def _base_modules(model):
    """{diffusers name: base module} via ``base_linear_table``."""
    table = lora.base_linear_table(len(model.transformer_blocks),
                                   len(model.single_transformer_blocks))
    found = {}
    for (root, block, path), (_, name) in table.items():
        module = getattr(model, root)[block]
        for part in path.split("."):
            module = getattr(module, part)
        found[name] = module.linear if isinstance(module,
                                                  LoRALinear) else module
    return found


def test_convert_base_linears_smooth_sr_by_name():
    """Each layer gets the s of its diffusers name and its layer number."""
    model = _fake_klein(2, 1)
    table = lora.base_linear_table(2, 1)
    smooth = {
        name: np.full(128, 1.0 + layer, np.float32)
        for layer, name in table.values()
    }
    seeds = lora.StepSeed(0)
    assert lora.convert_base_linears(model, "int8", smooth=smooth,
                                     seeds=seeds) == 26
    layers = dict(table.values())
    for name, module in _base_modules(model).items():
        layer = {n: l for l, n in layers.items()}[name]
        assert module._layer == layer  # pylint: disable=protected-access
        np.testing.assert_allclose(np.array(module.inv_s), 1 / (1.0 + layer))


def test_convert_base_linears_keeps_bf16_layers():
    """``KEEP_BF16`` layers skip int8 and a second pass makes them bf16c."""
    model = _fake_klein(2, 3)
    assert lora.convert_base_linears(model, "int8", keep=lora.KEEP_BF16) == 23
    assert lora.convert_base_linears(model, "bf16c") == 7
    for name, module in _base_modules(model).items():
        kept = name.endswith(
            ("ff.linear_out",
             "ff_context.linear_out")) or (name.startswith("single") and
                                           name.endswith("attn.to_out"))
        assert isinstance(
            module, lora.Bf16BaseLinear if kept else lora.Int8BaseLinear), name


def test_base_linear_weight_amax_by_name():
    """Column max|W| per diffusers name, through a LoRALinear wrapper too."""
    model = _fake_klein(1, 1)
    amax = lora.base_linear_weight_amax(model)
    assert len(amax) == 14
    for name, module in _base_modules(model).items():
        w = np.abs(np.array(module.weight.astype(mx.float32)))
        np.testing.assert_array_equal(amax[name], w.max(0))


def test_bf16_base_linear_close_to_fp32_stream():
    """On the fp32 residual stream stock runs an fp32 GEMM; ``bf16c`` rounds
    x, dY and both outputs to bf16 (2^-9 relative each), so y and dX stay
    within 2^-7 of ``|x| |W|^T + |b|`` and ``|dY| |W|``."""
    mx.random.seed(11)
    lin = nn.Linear(512, 256)
    lin.set_dtype(mx.bfloat16)
    x = 4 * mx.random.normal((2, 48, 512))
    dy = mx.random.normal((2, 48, 256))
    (y_ref,), (dx_ref,) = mx.vjp(lin, [x], [dy])
    (y,), (dx,) = mx.vjp(lora.Bf16BaseLinear(lin), [x], [dy])
    assert y.dtype == dx.dtype == mx.float32
    w = np.abs(np.array(lin.weight.astype(mx.float32)))
    y_bound = np.abs(np.array(x)) @ w.T + np.abs(
        np.array(lin.bias.astype(mx.float32)))
    dx_bound = np.abs(np.array(dy)) @ w
    assert np.all(np.abs(np.array(y - y_ref)) <= 2.0**-7 * y_bound)
    assert np.all(np.abs(np.array(dx - dx_ref)) <= 2.0**-7 * dx_bound)


def _record_sdpa_dtypes(monkeypatch):
    """Record the q / k / v dtypes of every SDPA mflux's attention calls."""
    seen = []
    sdpa = attention_utils.scaled_dot_product_attention

    def recording(query, key, value, **kwargs):
        seen.append((query.dtype, key.dtype, value.dtype))
        return sdpa(query, key, value, **kwargs)

    monkeypatch.setattr(attention_utils, "scaled_dot_product_attention",
                        recording)
    return seen


def test_bf16_attention_on_stock_path(monkeypatch):
    """Without the fused classes ``set_bf16_attention`` still feeds the SDPA
    bf16 q / k / v (stock feeds fp32 v), stays within the bf16 bound of
    ``test_bf16_attention_close_to_stock``, and switching it off restores
    stock bit for bit."""
    mx.random.seed(7)
    model = nn.Module()
    double, single = nn.Module(), nn.Module()
    double.attn = lora.Flux2Attention(dim=64,
                                      heads=2,
                                      dim_head=32,
                                      added_kv_proj_dim=64)
    single.attn = lora.Flux2ParallelSelfAttention(dim=64, heads=2, dim_head=32)
    model.transformer_blocks = [double]
    model.single_transformer_blocks = [single]
    img, txt = mx.random.normal((1, 24, 64)), mx.random.normal((1, 8, 64))
    cots = [mx.random.normal((1, 24, 64)), mx.random.normal((1, 8, 64))]
    rope = _rope_tables(32, 16)
    seen = _record_sdpa_dtypes(monkeypatch)

    def run():
        seen.clear()
        outs, grads = mx.vjp(
            lambda img, txt: double.attn(img, txt, rope) +
            (single.attn(mx.concatenate([txt, img], axis=1), rope),),
            [img, txt], cots + [mx.concatenate(cots[::-1], axis=1)])
        return [np.array(a) for a in list(outs) + list(grads)]

    refs = run()
    assert len(seen) == 2 and all(v == mx.float32 for _, _, v in seen), seen
    stock_compute = lora.AttentionUtils.compute_attention
    lora.set_bf16_attention(model, True)
    assert isinstance(double.attn, lora.Bf16SdpaAttention)
    assert isinstance(single.attn, lora.Bf16SdpaParallelSelfAttention)
    got = run()
    assert seen == [(mx.bfloat16,) * 3] * 2, seen
    assert lora.AttentionUtils.compute_attention is stock_compute
    for g, ref in zip(got, refs):
        assert np.abs(g - ref).max() <= 2.0**-5 * np.abs(ref).max()
    lora.set_bf16_attention(model, False)
    assert double.attn.__class__ is lora.Flux2Attention
    assert single.attn.__class__ is lora.Flux2ParallelSelfAttention
    for g, ref in zip(run(), refs):
        np.testing.assert_array_equal(g, ref)
