"""Frozen base linears for LoRA training of mflux FLUX.2 klein.

``convert_base_linears`` replaces the ``nn.Linear`` modules inside the
double- and single-stream blocks (including the ``linear`` wrapped by an
mflux ``LoRALinear``) with one of two frozen variants that share the same
custom-vjp code path, so they differ only in the GEMM:

* ``"int8"``: ``Int8BaseLinear``, the W8A8G8 format of ``tinytune.quant``
  on the kernels of ``tinytune.ops.int8_gemm``. Only the int8 weight is
  kept.
* ``"bf16c"``: ``Bf16BaseLinear``, the control arm: bf16 ``mx.matmul``
  with the same 2-D reshape, bf16 casts and dX-only vjp.

Both skip dW (the base is frozen); the LoRA branch is untouched. The int8
variant optionally takes SmoothQuant scales and stochastic dY rounding
(#10), keyed by the diffusers names / layer numbers of
``base_linear_table``; both are off by default.

``set_fused_single_attention`` switches the single-stream attention to a
fused path (``tinytune.ops.fused``): ``"swiglu"`` fuses the ``to_out``
input, ``"swiglu_norm_rope"`` also the q / k RMSNorm + RoPE.
``set_fused_double_blocks`` fuses the double-stream blocks' image and text
q / k RMSNorm + RoPE and their feed-forward SwiGLUs.
``set_fused_norm_mod`` fuses every block's LayerNorm + modulation and gated
residual adds. ``set_fused_lora_linears`` moves the casts and LoRA sums
around each int8 base linear into its kernels. ``set_fusions`` switches all
of the above at once.
``set_bf16_attention`` runs the attentions in bf16 (a numerics change, off by
default): the fused classes cast q / k / v themselves, the stock ones are
switched to ``Bf16SdpaAttention`` / ``Bf16SdpaParallelSelfAttention``.
"""
import contextlib
import fnmatch
import functools

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_map_with_path
import numpy as np

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.flux.model.flux_transformer.common.attention_utils import AttentionUtils
from mflux.models.flux2.model.flux2_transformer.attention import Flux2Attention
from mflux.models.flux2.model.flux2_transformer.feed_forward import Flux2SwiGLU
from mflux.models.flux2.model.flux2_transformer.parallel_self_attention import (
    Flux2ParallelSelfAttention)
from mflux.models.flux2.model.flux2_transformer.single_transformer_block import (
    Flux2SingleTransformerBlock)
from mflux.models.flux2.model.flux2_transformer.transformer_block import (
    Flux2TransformerBlock)

from tinytune import quant
from tinytune.ops import attn_bwd
from tinytune.ops import fused
from tinytune.ops import int8_gemm

BLOCK_ROOTS = ("transformer_blocks", "single_transformer_blocks")

# Base linears of one block as (mflux path, diffusers name), in the order of
# ``emulation.smoothquant.base_linears`` (torch ``named_modules``); the
# position over all blocks is the layer number of #10
# (``results/sq/base_linears.json``). diffusers wraps the double block's
# ``to_out`` in a ModuleList, hence ``to_out.0``.
DOUBLE_LINEARS = (("attn.to_q", "attn.to_q"), ("attn.to_k", "attn.to_k"),
                  ("attn.to_v", "attn.to_v"), ("attn.to_out", "attn.to_out.0"),
                  ("attn.add_q_proj", "attn.add_q_proj"), ("attn.add_k_proj",
                                                           "attn.add_k_proj"),
                  ("attn.add_v_proj", "attn.add_v_proj"), ("attn.to_add_out",
                                                           "attn.to_add_out"),
                  ("ff.linear_in", "ff.linear_in"), ("ff.linear_out",
                                                     "ff.linear_out"),
                  ("ff_context.linear_in",
                   "ff_context.linear_in"), ("ff_context.linear_out",
                                             "ff_context.linear_out"))
SINGLE_LINEARS = (("attn.to_qkv_mlp_proj", "attn.to_qkv_mlp_proj"),
                  ("attn.to_out", "attn.to_out"))
# Linears left in bf16 by the "keep" arm (#10 PI2 01:29): the three types
# with the largest W8A8 error; as ``emulation.int8_linear.KEEP_BF16``.
KEEP_BF16 = ("transformer_blocks.*.ff.linear_out",
             "transformer_blocks.*.ff_context.linear_out",
             "single_transformer_blocks.*.attn.to_out")
# Per-layer seed step of ``tinytune.quant.sr_seed``.
_SR_LAYER_MUL = 0xC2B2AE3D


def base_linear_table(n_double, n_single):
    """{(root, block, mflux path): (layer number, diffusers name)}."""
    table = {}
    for root, n, linears in ((BLOCK_ROOTS[0], n_double, DOUBLE_LINEARS),
                             (BLOCK_ROOTS[1], n_single, SINGLE_LINEARS)):
        for block in range(n):
            for path, name in linears:
                table[(root, block, path)] = (len(table),
                                              f"{root}.{block}.{name}")
    return table


class StepSeed:
    """Stochastic-rounding seeds of one training step, shared by all layers.

    ``quant.sr_seed(train_seed, step, layer)`` is ``base + layer * C`` mod
    2^32 with ``base = sr_seed(train_seed, step, 0)``. The trainer calls
    ``set_step`` once per step; ``base`` is a graph input, so a new step
    does not recompile anything.
    """

    def __init__(self, train_seed):
        self.train_seed = train_seed
        self.set_step(0)

    def set_step(self, step):
        """Point every layer's seed at ``step``."""
        base = quant.sr_seed(self.train_seed, step, 0)
        self.base = mx.array([int(base)], dtype=mx.uint32)

    def layer_seed(self, layer):
        """uint32 ``[1]`` seed of ``layer`` at the current step."""
        offset = (layer * _SR_LAYER_MUL) % 2**32
        return self.base + mx.array([offset], dtype=mx.uint32)


def base_linear_weight_amax(transformer):
    """{diffusers name: fp32 numpy max|W_j| over output rows} of the stock
    base linears, the weight side of ``smooth.smooth_scales_from_amax``."""
    found = {}
    for (root, block, path), (_, name) in base_linear_table(
            len(transformer.transformer_blocks),
            len(transformer.single_transformer_blocks)).items():
        module = getattr(transformer, root)[block]
        for part in path.split("."):
            module = getattr(module, part)
        if "linear" in module and isinstance(module.linear, nn.Linear):
            module = module.linear
        assert isinstance(module, nn.Linear), f"{name} is {type(module)}"
        found[name] = np.array(
            mx.max(mx.abs(module.weight.astype(mx.float32)), axis=0))
    return found


def quantize_weight(w, s=None):
    """Per-output-channel int8 codes and fp32 scales of ``W * s`` (``[N, K]``).

    Without SmoothQuant the bf16 weight goes through the quantize kernel.
    ``W * s`` is not a bf16 value, so it is quantized in fp32 with MLX ops,
    following ``quant.quantize_rows`` as the h200 emulation does.
    """
    if s is None:
        return int8_gemm.quantize_rows(w.astype(mx.bfloat16))
    ws = w.astype(mx.float32) * s.astype(mx.float32)[None]
    amax = mx.max(mx.abs(ws), axis=1)
    coded = amax > quant.MIN_AMAX
    safe = mx.where(coded, amax, 1.0)
    inv = mx.where(coded, quant.QMAX / safe, 0.0)
    codes = mx.clip(mx.round(ws * inv[:, None]), -quant.QMAX, quant.QMAX)
    return codes.astype(mx.int8), mx.where(coded, safe / quant.QMAX, 0.0)


@functools.lru_cache(maxsize=None)
def _int8_linear(smooth, stochastic):
    """W8A8G8 GEMM ``f(x, w_q, s_w, inv_s, seed)`` with a dX-only vjp.

    With ``smooth`` x is quantized as ``x * inv_s`` (``inv_s = 1 / s``);
    dX always gets ``inv_s`` in the GEMM epilogue (ones without
    SmoothQuant). With ``stochastic`` dY is rounded with ``seed``.
    """

    @mx.custom_function
    def apply(x, w_q, s_w, inv_s, seed):
        del seed
        codes, s_x = int8_gemm.quantize_rows(x, inv_s if smooth else None)
        return int8_gemm.gemm(codes, w_q, s_x, s_w)

    @apply.vjp
    def apply_vjp(primals, cotangent, _):
        _, w_q, s_w, inv_s, seed = primals
        # dY @ (s_w * W_q) == (dY * s_w) @ W_q: fold the weight scale into dY.
        g, s_g = int8_gemm.quantize_rows(cotangent.astype(mx.bfloat16),
                                         s_w,
                                         seed=seed if stochastic else None)
        dx = int8_gemm.gemm(g, w_q, s_g, inv_s, transpose_b=False)
        return (dx,) + tuple(mx.zeros_like(p) for p in primals[1:])

    return apply


@mx.custom_function
def _bf16_linear(x, w):
    return mx.matmul(x, w.T)


@_bf16_linear.vjp
def _bf16_linear_vjp(primals, cotangent, _):
    _, w = primals
    return mx.matmul(cotangent.astype(mx.bfloat16), w), mx.zeros_like(w)


class _FrozenBaseLinear(nn.Module):
    """Shared wrapper: flatten to 2-D bf16, call the GEMM, add bias."""

    def __init__(self, linear):
        super().__init__()
        self.out_dims, self.in_dims = linear.weight.shape
        self.bias = linear.bias if "bias" in linear else None

    def _matmul(self, x):
        raise NotImplementedError

    def __call__(self, x):
        dtype = x.dtype
        y = self._matmul(x.reshape(-1, self.in_dims).astype(mx.bfloat16))
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y.reshape(*x.shape[:-1], self.out_dims).astype(dtype)


class Int8BaseLinear(_FrozenBaseLinear):
    """W8A8G8 frozen base linear; stores only the int8 weight.

    ``s`` is an optional SmoothQuant vector over input channels
    (``tinytune.smooth``); ``seeds`` (a ``StepSeed``) with this ``layer``
    number switches dY to stochastic rounding.
    """

    def __init__(self, linear, *, s=None, seeds=None, layer=None):
        super().__init__(linear)
        assert seeds is None or layer is not None, "SR needs a layer number"
        self.w_q, self.s_w = quantize_weight(linear.weight, s)
        self.inv_s = (mx.ones(
            (self.in_dims,), dtype=mx.float32) if s is None else 1 /
                      s.astype(mx.float32))
        self.smooth = s is not None
        self.stochastic = seeds is not None
        self._seeds, self._layer = seeds, layer
        mx.eval(self.w_q, self.s_w, self.inv_s)
        self.freeze()

    def seed(self):
        """uint32 ``[1]`` dY rounding seed of this layer and step."""
        if self._seeds is None:
            return mx.zeros((1,), dtype=mx.uint32)
        return self._seeds.layer_seed(self._layer)

    def _matmul(self, x):
        return _int8_linear(self.smooth, self.stochastic)(x, self.w_q,
                                                          self.s_w, self.inv_s,
                                                          self.seed())


class Bf16BaseLinear(_FrozenBaseLinear):
    """bf16 frozen base linear on the same custom-vjp path (control arm)."""

    def __init__(self, linear):
        super().__init__(linear)
        self.weight = linear.weight.astype(mx.bfloat16)
        self.freeze()

    def _matmul(self, x):
        return _bf16_linear(x, self.weight)


KINDS = {"int8": Int8BaseLinear, "bf16c": Bf16BaseLinear}


def convert_base_linears(transformer,
                         kind,
                         select=lambda root, path: True,
                         *,
                         smooth=None,
                         seeds=None,
                         keep=()):
    """Replace selected block linears by ``KINDS[kind]``; returns the count.

    Linears whose diffusers name matches an fnmatch pattern in ``keep``
    stay as they are (e.g. ``KEEP_BF16``; a second call with ``"bf16c"``
    then converts just those). int8 only: ``smooth`` maps diffusers names
    to SmoothQuant vectors (every replaced layer needs one); ``seeds`` (a
    ``StepSeed``) turns on stochastic dY rounding with each layer's number
    from ``base_linear_table``.
    """
    cls = KINDS[kind]
    assert kind == "int8" or (smooth is None and seeds is None), kind
    table = base_linear_table(len(transformer.transformer_blocks),
                              len(transformer.single_transformer_blocks))
    count = 0

    def replace(root, block, path, module):
        nonlocal count
        if not isinstance(module, nn.Linear) or not select(root, path):
            return module
        # An mflux LoRALinear keeps the base layer as ``.linear``.
        layer, name = table.get((root, block, path.removesuffix(".linear")),
                                (None, None))
        if keep:
            assert name is not None, f"{root}.{block}.{path} not in the table"
            if any(fnmatch.fnmatchcase(name, p) for p in keep):
                return module
        n, k = module.weight.shape
        tile = int8_gemm.TILE
        assert n % tile["BN"] == 0 and k % tile["BK"] == 0, (
            f"{root}.{path} has shape {(n, k)}, not a tile multiple")
        count += 1
        if smooth is None and seeds is None:
            return cls(module)
        assert name is not None, f"{root}.{block}.{path} not in the table"
        s = None if smooth is None else mx.array(smooth[name])
        return cls(module, s=s, seeds=seeds, layer=layer)

    for root in BLOCK_ROOTS:
        for i, block in enumerate(getattr(transformer, root)):
            block.update_modules(
                tree_map_with_path(
                    lambda p, m, r=root, i=i: replace(r, i, p, m),
                    block.leaf_modules(),
                    is_leaf=lambda m: isinstance(m, nn.Module)))
            # Give each block's replaced weights back at once, so that the
            # stock and converted copies of the base never coexist whole
            # (the trainer converts under the 24 GB budget).
            mx.clear_cache()
    return count


class FusedParallelSelfAttention(Flux2ParallelSelfAttention):
    """Single-stream attention whose ``to_out`` input is built in one pass.

    Identical to the stock ``__call__`` except that SwiGLU, the concat and
    the attention transpose run as ``tinytune.ops.fused.swiglu_concat``.
    ``bf16_attention`` (see ``set_bf16_attention``) also casts v to bf16;
    stock's fp32 v promotes the attention to fp32.
    """

    bf16_attention = False
    own_attention_bwd = False

    def __call__(self,
                 hidden_states,
                 image_rotary_emb,
                 kv_cache=None,
                 kv_cache_layer_idx=None):
        assert kv_cache is None, "fused path is for training (no kv cache)"
        dtype = hidden_states.dtype
        proj = self.to_qkv_mlp_proj(
            self.compute_precision.to_compute(hidden_states))
        qkv, mlp_hidden = mx.split(proj, [self.inner_dim * 3], axis=-1)
        batch, seq_len, _ = qkv.shape

        def heads(t):
            t = mx.reshape(t, (batch, seq_len, self.heads, self.dim_head))
            return mx.transpose(t, (0, 2, 1, 3))

        query, key, value = (heads(t) for t in mx.split(qkv, 3, axis=-1))
        query, key = self._norm_rope(query, key, image_rotary_emb)
        if self.bf16_attention:
            value = value.astype(mx.bfloat16)
        attn = mx.fast.scaled_dot_product_attention(query,
                                                    key,
                                                    value,
                                                    scale=1 /
                                                    mx.sqrt(query.shape[-1]))
        hidden_states = self.to_out(fused.swiglu_concat(attn, mlp_hidden))
        return self.compute_precision.to_stream(hidden_states, dtype)

    def _norm_rope(self, query, key, image_rotary_emb):
        """Stock q / k RMSNorm (fp32, cast) and RoPE."""
        qk_dtype = self.compute_precision.dtype_or(ModelConfig.precision)
        query = self.norm_q(query.astype(mx.float32)).astype(qk_dtype)
        key = self.norm_k(key.astype(mx.float32)).astype(qk_dtype)
        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            query, key = AttentionUtils.apply_rope_bshd(query, key, cos, sin)
        return query, key


class FusedNormRopeParallelSelfAttention(FusedParallelSelfAttention):
    """``FusedParallelSelfAttention`` with q / k RMSNorm + RoPE also fused.

    ``tinytune.ops.fused.norm_rope`` rounds q / k to bf16 once, after RoPE;
    stock rounds after the norm as well, so outputs differ at bf16 level.
    """

    def _norm_rope(self, query, key, image_rotary_emb):
        assert image_rotary_emb is not None, "fused path needs RoPE tables"
        cos, sin = image_rotary_emb
        qk_dtype = self.compute_precision.dtype_or(ModelConfig.precision)
        return tuple(
            fused.norm_rope(
                t, norm.weight, cos, sin, eps=norm.eps, out_dtype=qk_dtype)
            for t, norm in ((query, self.norm_q), (key, self.norm_k)))


class FusedUnpackParallelSelfAttention(FusedParallelSelfAttention):
    """Single-stream attention reading ``to_qkv_mlp_proj``'s output in place.

    ``tinytune.ops.fused.unpack_single_proj`` builds q / k (RMSNorm + RoPE),
    v and the SwiGLU from the projection without the split copies, and
    ``attn_concat`` the ``to_out`` input; same values as
    ``FusedNormRopeParallelSelfAttention``.
    """

    def __call__(self,
                 hidden_states,
                 image_rotary_emb,
                 kv_cache=None,
                 kv_cache_layer_idx=None):
        assert kv_cache is None, "fused path is for training (no kv cache)"
        assert image_rotary_emb is not None, "fused path needs RoPE tables"
        assert self.norm_q.eps == self.norm_k.eps
        dtype = hidden_states.dtype
        proj = self.to_qkv_mlp_proj(
            self.compute_precision.to_compute(hidden_states))
        cos, sin = image_rotary_emb
        query, key, value, gated = fused.unpack_single_proj(
            proj,
            self.norm_q.weight,
            self.norm_k.weight,
            cos,
            sin,
            heads=self.heads,
            eps=self.norm_q.eps,
            qk_dtype=self.compute_precision.dtype_or(ModelConfig.precision),
            v_dtype=mx.bfloat16 if self.bf16_attention else proj.dtype)
        if self.own_attention_bwd:
            attn = _own_bwd_attention(query, key, value)
        else:
            attn = mx.fast.scaled_dot_product_attention(
                query, key, value, scale=1 / mx.sqrt(query.shape[-1]))
        hidden_states = self.to_out(fused.attn_concat(attn, gated))
        return self.compute_precision.to_stream(hidden_states, dtype)


FUSED_ATTENTION = {
    None: Flux2ParallelSelfAttention,
    "swiglu": FusedParallelSelfAttention,
    "swiglu_norm_rope": FusedNormRopeParallelSelfAttention,
    "unpack": FusedUnpackParallelSelfAttention,
}


def set_fused_single_attention(transformer, mode):
    """Set the single-stream attention path: ``FUSED_ATTENTION[mode]``."""
    cls = FUSED_ATTENTION[mode]
    for block in transformer.single_transformer_blocks:
        assert isinstance(block.attn, Flux2ParallelSelfAttention)
        block.attn.__class__ = cls


class FusedAttention(Flux2Attention):
    """Double-stream attention with the four q / k RMSNorm + RoPE fused.

    Text tokens come first in the joint sequence, so the text q / k take the
    first rows of the rotary tables and the image q / k the rest. The q / k
    dtype stays stock (the dtype of the projections); as in the single
    stream, only stock's rounding between the norm and RoPE is dropped.
    ``bf16_attention`` (see ``set_bf16_attention``) makes q / k / v bf16.
    """

    bf16_attention = False
    own_attention_bwd = False

    def __call__(  # pylint: disable=too-many-positional-arguments
            self,
            hidden_states,
            encoder_hidden_states,
            image_rotary_emb,
            kv_cache=None,
            kv_cache_layer_idx=None):
        assert kv_cache is None, "fused path is for training (no kv cache)"
        assert image_rotary_emb is not None, "fused path needs RoPE tables"
        assert encoder_hidden_states is not None and self.added_kv_proj_dim
        cos, sin = image_rotary_emb
        n_txt = encoder_hidden_states.shape[1]
        dtype = hidden_states.dtype
        txt = self._qkv(encoder_hidden_states, (cos[:n_txt], sin[:n_txt]),
                        (self.add_q_proj, self.add_k_proj, self.add_v_proj),
                        (self.norm_added_q, self.norm_added_k))
        img = self._qkv(hidden_states, (cos[n_txt:], sin[n_txt:]),
                        (self.to_q, self.to_k, self.to_v),
                        (self.norm_q, self.norm_k))
        query, key, value = (
            mx.concatenate([t, i], axis=2) for t, i in zip(txt, img))
        if self.own_attention_bwd:
            attn = mx.transpose(_own_bwd_attention(query, key, value),
                                (0, 2, 1, 3))
            attn = mx.reshape(attn,
                              (query.shape[0], -1, self.heads * self.dim_head))
        else:
            attn = AttentionUtils.compute_attention(query=query,
                                                    key=key,
                                                    value=value,
                                                    batch_size=query.shape[0],
                                                    num_heads=self.heads,
                                                    head_dim=self.dim_head)
        context_dtype = encoder_hidden_states.dtype
        encoder_hidden_states = self.compute_precision.to_stream(
            self.to_add_out(attn[:, :n_txt]), context_dtype)
        hidden_states = self.to_out(attn[:, n_txt:])
        return (self.compute_precision.to_stream(hidden_states,
                                                 dtype), encoder_hidden_states)

    def _qkv(self, x, rope, projs, norms):
        """q / k / v projections to ``[B, H, S, D]``; q / k get ``norm_rope``
        with the ``rope = (cos, sin)`` rows of this stream."""
        cos, sin = rope
        x = self.compute_precision.to_compute(x)
        batch, seq_len, _ = x.shape

        def heads(t):
            t = mx.reshape(t, (batch, seq_len, self.heads, self.dim_head))
            return mx.transpose(t, (0, 2, 1, 3))

        query, key, value = (heads(proj(x)) for proj in projs)
        dtype = mx.bfloat16 if self.bf16_attention else value.dtype
        query, key = (fused.norm_rope(t,
                                      norm.weight,
                                      cos,
                                      sin,
                                      eps=norm.eps,
                                      out_dtype=dtype)
                      for t, norm in zip((query, key), norms))
        return query, key, value.astype(dtype)


class FusedSwiGLU(Flux2SwiGLU):
    """``Flux2SwiGLU`` as one ``tinytune.ops.fused.swiglu`` pass."""

    def __call__(self, x):
        return fused.swiglu(x)


def set_fused_double_blocks(transformer, enabled):
    """Switch the double-stream attention and FF SwiGLUs to fused / stock."""
    attn_cls = FusedAttention if enabled else Flux2Attention
    act_cls = FusedSwiGLU if enabled else Flux2SwiGLU
    for block in transformer.transformer_blocks:
        assert isinstance(block.attn, Flux2Attention)
        block.attn.__class__ = attn_cls
        for ff in (block.ff, block.ff_context):
            assert isinstance(ff.act, Flux2SwiGLU)
            ff.act.__class__ = act_cls


class FusedNormModSingleBlock(Flux2SingleTransformerBlock):
    """Single-stream block with ``ln_modulate`` and ``gated_residual``."""

    def __call__(  # pylint: disable=too-many-positional-arguments
            self,
            hidden_states,
            temb_mod_params,
            image_rotary_emb,
            kv_cache=None,
            kv_cache_layer_idx=None):
        shift, scale, gate = temb_mod_params
        attn_output = self.attn(fused.ln_modulate(hidden_states,
                                                  shift,
                                                  scale,
                                                  eps=self.norm.eps),
                                image_rotary_emb,
                                kv_cache=kv_cache,
                                kv_cache_layer_idx=kv_cache_layer_idx)
        return fused.gated_residual(hidden_states, gate, attn_output)


class FusedNormModDoubleBlock(Flux2TransformerBlock):
    """Double-stream block with ``ln_modulate`` and ``gated_residual``."""

    def __call__(  # pylint: disable=too-many-positional-arguments
            self,
            hidden_states,
            encoder_hidden_states,
            temb_mod_params_img,
            temb_mod_params_txt,
            image_rotary_emb,
            kv_cache=None,
            kv_cache_layer_idx=None):
        (shift, scale, gate), (shift_ff, scale_ff,
                               gate_ff) = temb_mod_params_img
        ((c_shift, c_scale, c_gate), (c_shift_ff, c_scale_ff,
                                      c_gate_ff)) = temb_mod_params_txt
        attn_output, encoder_attn_output = self.attn(
            hidden_states=fused.ln_modulate(hidden_states,
                                            shift,
                                            scale,
                                            eps=self.norm1.eps),
            encoder_hidden_states=fused.ln_modulate(encoder_hidden_states,
                                                    c_shift,
                                                    c_scale,
                                                    eps=self.norm1_context.eps),
            image_rotary_emb=image_rotary_emb,
            kv_cache=kv_cache,
            kv_cache_layer_idx=kv_cache_layer_idx)
        hidden_states = fused.gated_residual(hidden_states, gate, attn_output)
        encoder_hidden_states = fused.gated_residual(encoder_hidden_states,
                                                     c_gate,
                                                     encoder_attn_output)
        hidden_states = fused.gated_residual(
            hidden_states, gate_ff,
            self.ff(
                fused.ln_modulate(hidden_states,
                                  shift_ff,
                                  scale_ff,
                                  eps=self.norm2.eps)))
        encoder_hidden_states = fused.gated_residual(
            encoder_hidden_states, c_gate_ff,
            self.ff_context(
                fused.ln_modulate(encoder_hidden_states,
                                  c_shift_ff,
                                  c_scale_ff,
                                  eps=self.norm2_context.eps)))
        return encoder_hidden_states, hidden_states


def set_fused_norm_mod(transformer, enabled):
    """Switch every block's LayerNorm + modulation and gated residuals."""
    for blocks, stock, fused_cls in (
        (transformer.transformer_blocks, Flux2TransformerBlock,
         FusedNormModDoubleBlock),
        (transformer.single_transformer_blocks, Flux2SingleTransformerBlock,
         FusedNormModSingleBlock),
    ):
        for block in blocks:
            assert isinstance(block, stock)
            block.__class__ = fused_cls if enabled else stock


@functools.lru_cache(maxsize=None)
def _lora_int8_linear(smooth,
                      stochastic,
                      scale,
                      epilogue,
                      *,
                      keep_h=False,
                      in_quant=False):
    """``Int8BaseLinear`` + LoRA on 2-D ``x`` with the glue in the kernels.

    ``f(x, lora_a, lora_b, w_q, s_w, inv_s, seed)`` returns, in the dtype of
    ``x``, the bf16-rounded int8 product plus ``scale * (x @ A) @ B``: the
    quantize kernel reads ``x`` and dY without a bf16 cast pass, the GEMM
    epilogues add the LoRA output (forward) and the LoRA dX (backward). The
    numerics are those of mflux ``LoRALinear`` over ``Int8BaseLinear``.
    With ``epilogue`` the rank-R products ``h @ B`` and ``dh @ A.T`` run in
    the GEMM epilogues too, so the output- and input-sized LoRA terms are
    never written; only their fp32 summation order changes.
    With ``keep_h`` the forward also returns ``h = x @ A`` and the backward
    reads it for ``dB`` instead of recomputing it: the same matmul on the
    same inputs, so the gradients are bit-identical.
    With ``in_quant`` the quantize kernels also compute ``h = x @ A`` and
    ``d_h = dY @ B.T`` from the same read of the raw (unquantized) ``x`` /
    dY, summed in fp32: only the summation order changes.
    """
    assert scale == 1.0 or not epilogue, "LoRA epilogue assumes scale 1"
    assert scale == 1.0 or not in_quant, "LoRA in quantize assumes scale 1"

    def scaled(t):
        return t if scale == 1.0 else scale * t

    def gemm_plus(codes, w_q, s_a, s_b, *, lora, rescale, **kwargs):
        """int8 GEMM + ``h @ w`` (``lora = (h, w)``), in the epilogue or as
        an MLX addend multiplied by ``scale`` when ``rescale``."""
        if epilogue:
            return int8_gemm.gemm(codes, w_q, s_a, s_b, lora=lora, **kwargs)
        addend = mx.matmul(*lora)
        return int8_gemm.gemm(codes,
                              w_q,
                              s_a,
                              s_b,
                              addend=scaled(addend) if rescale else addend,
                              **kwargs)

    # custom_function differentiates positional array inputs only.
    @mx.custom_function
    def apply(x, lora_a, lora_b, w_q, s_w, inv_s, seed):  # pylint: disable=too-many-positional-arguments
        del seed
        col = inv_s if smooth else None
        if in_quant:
            codes, s_x, h = int8_gemm.quantize_rows_lora(
                x, lora_a.astype(x.dtype), col)
        else:
            codes, s_x = int8_gemm.quantize_rows(x, col)
            h = mx.matmul(x, lora_a.astype(x.dtype))
        y = gemm_plus(codes,
                      w_q,
                      s_x,
                      s_w,
                      lora=(h, lora_b.astype(x.dtype)),
                      rescale=True,
                      out_dtype=x.dtype)
        return (y, h) if keep_h else y

    @apply.vjp
    def apply_vjp(primals, cotangent, outputs):
        x, lora_a, lora_b, w_q, s_w, inv_s, seed = primals
        a, b = lora_a.astype(x.dtype), lora_b.astype(x.dtype)
        # h's cotangent is zero: only y is used downstream.
        cotangent = cotangent[0] if keep_h else cotangent
        h = outputs[1] if keep_h else mx.matmul(x, a)
        d_lora = scaled(cotangent)
        seed = seed if stochastic else None
        if in_quant:
            g, s_g, d_h = int8_gemm.quantize_rows_lora(cotangent, b.T, s_w,
                                                       seed)
        else:
            g, s_g = int8_gemm.quantize_rows(cotangent, s_w, seed=seed)
            d_h = mx.matmul(d_lora, b.T)
        d_a = mx.matmul(x.T, d_h).astype(lora_a.dtype)
        d_b = mx.matmul(h.T, d_lora).astype(lora_b.dtype)
        dx = gemm_plus(g,
                       w_q,
                       s_g,
                       inv_s,
                       lora=(d_h, a.T),
                       rescale=False,
                       transpose_b=False,
                       out_dtype=x.dtype)
        return (dx, d_a, d_b) + tuple(mx.zeros_like(p) for p in primals[3:])

    return apply


class FusedLoRAInt8Linear(LoRALinear):
    """mflux ``LoRALinear`` over an ``Int8BaseLinear``, run as one
    ``_lora_int8_linear``; same parameters (adapters save as before).
    ``lora_epilogue`` (see ``set_lora_epilogue``) moves the rank-16 products
    into the GEMM epilogues."""

    lora_epilogue = False
    keep_lora_h = False
    lora_in_quant = False

    def __call__(self, x):
        base = self.linear
        assert base.bias is None, "fused LoRA linear has no bias epilogue"
        y = _lora_int8_linear(base.smooth,
                              base.stochastic,
                              self.scale,
                              self.lora_epilogue,
                              keep_h=self.keep_lora_h,
                              in_quant=self.lora_in_quant)(x.reshape(
                                  -1, base.in_dims), self.lora_A, self.lora_B,
                                                           base.w_q, base.s_w,
                                                           base.inv_s,
                                                           base.seed())
        if self.keep_lora_h:
            y = y[0]
        return y.reshape(*x.shape[:-1], base.out_dims)


def set_fused_lora_linears(transformer, enabled):
    """Fuse (or unfuse) every block ``LoRALinear`` whose base is
    ``Int8BaseLinear``; returns how many are fused."""
    count = 0
    for root in BLOCK_ROOTS:
        for block in getattr(transformer, root):
            for _, module in block.named_modules():
                if not isinstance(module, LoRALinear):
                    continue
                fuse = enabled and isinstance(module.linear, Int8BaseLinear)
                module.__class__ = FusedLoRAInt8Linear if fuse else LoRALinear
                count += fuse
    return count


def set_lora_epilogue(transformer, enabled):
    """Run the LoRA rank-R products of every fused LoRA linear in the int8
    GEMM epilogues (needs ``set_fused_lora_linears``)."""
    count = 0
    for root in BLOCK_ROOTS:
        for block in getattr(transformer, root):
            for _, module in block.named_modules():
                if isinstance(module, FusedLoRAInt8Linear):
                    module.lora_epilogue = enabled
                    count += 1
    assert count or not enabled, "no fused LoRA linears to switch"
    return count


def set_keep_lora_h(transformer, enabled):
    """Keep ``h = x @ A`` of every fused LoRA linear from the forward for the
    backward instead of recomputing it (needs ``set_fused_lora_linears``)."""
    count = 0
    for root in BLOCK_ROOTS:
        for block in getattr(transformer, root):
            for _, module in block.named_modules():
                if isinstance(module, FusedLoRAInt8Linear):
                    module.keep_lora_h = enabled
                    count += 1
    assert count or not enabled, "no fused LoRA linears to switch"
    return count


def set_lora_in_quant(transformer, enabled):
    """Compute ``x @ A`` and ``dY @ B.T`` of every fused LoRA linear in the
    quantize kernels that read ``x`` / dY (needs ``set_fused_lora_linears``)."""
    count = 0
    for root in BLOCK_ROOTS:
        for block in getattr(transformer, root):
            for _, module in block.named_modules():
                if isinstance(module, FusedLoRAInt8Linear):
                    module.lora_in_quant = enabled
                    count += 1
    assert count or not enabled, "no fused LoRA linears to switch"
    return count


@contextlib.contextmanager
def _bf16_compute_attention():
    """Round q / k / v to bf16 in mflux's ``AttentionUtils.compute_attention``
    while a stock attention builds its graph."""
    stock = AttentionUtils.compute_attention

    def bf16(*, query, key, value, **kwargs):
        return stock(query=query.astype(mx.bfloat16),
                     key=key.astype(mx.bfloat16),
                     value=value.astype(mx.bfloat16),
                     **kwargs)

    AttentionUtils.compute_attention = staticmethod(bf16)
    try:
        yield
    finally:
        AttentionUtils.compute_attention = staticmethod(stock)


class Bf16SdpaAttention(Flux2Attention):
    """Stock double-stream attention with q / k / v cast to bf16 at the
    SDPA, as ``FusedAttention`` with ``bf16_attention``."""

    def __call__(self, *args, **kwargs):
        with _bf16_compute_attention():
            return super().__call__(*args, **kwargs)


class Bf16SdpaParallelSelfAttention(Flux2ParallelSelfAttention):
    """Stock single-stream attention with q / k / v cast to bf16 at the
    SDPA, as ``FusedParallelSelfAttention`` with ``bf16_attention``."""

    def __call__(self, *args, **kwargs):
        with _bf16_compute_attention():
            return super().__call__(*args, **kwargs)


_BF16_SDPA = {
    Flux2Attention: Bf16SdpaAttention,
    Flux2ParallelSelfAttention: Bf16SdpaParallelSelfAttention,
}
_STOCK_ATTENTION = {
    cls: stock for stock, bf16 in _BF16_SDPA.items() for cls in (stock, bf16)
}


def set_bf16_attention(transformer, enabled):
    """Run every block's attention in bf16 (q / k / v). Changes numerics:
    stock attention runs in fp32. Set the fused paths first: switching them
    afterwards drops the stock classes' bf16."""
    attns = [b.attn for b in transformer.transformer_blocks]
    attns += [b.attn for b in transformer.single_transformer_blocks]
    for attn in attns:
        if isinstance(attn, (FusedAttention, FusedParallelSelfAttention)):
            attn.bf16_attention = enabled
            continue
        stock = _STOCK_ATTENTION[type(attn)]
        attn.__class__ = _BF16_SDPA[stock] if enabled else stock


def _own_bwd_attention(query, key, value):
    """bf16 SDPA with ``tinytune.ops.attn_bwd``'s forward and backward."""
    assert query.dtype == key.dtype == value.dtype == mx.bfloat16, (
        "own attention backward needs bf16 attention")
    return attn_bwd.scaled_dot_product_attention(query, key, value,
                                                 query.shape[-1]**-0.5)


def set_own_attention_bwd(transformer, enabled):
    """Run the fused attentions with ``tinytune.ops.attn_bwd`` (flash forward
    that keeps L, P / dS kernel + ``mx.matmul`` backward) instead of MLX's
    SDPA and its VJP. Needs the fused single-stream attention (unpack), the
    fused double blocks and ``set_bf16_attention``."""
    attns = [b.attn for b in transformer.transformer_blocks]
    attns += [b.attn for b in transformer.single_transformer_blocks]
    for attn in attns:
        own = (FusedAttention, FusedUnpackParallelSelfAttention)
        assert isinstance(attn, own) or not enabled, (
            f"{type(attn).__name__} has no own backward path")
        if isinstance(attn, (FusedAttention, FusedParallelSelfAttention)):
            attn.own_attention_bwd = enabled


def set_fusions(transformer, enabled):
    """All elementwise fusions on (``enabled``) or all stock."""
    set_fused_single_attention(transformer,
                               "swiglu_norm_rope" if enabled else None)
    set_fused_double_blocks(transformer, enabled)
    set_fused_norm_mod(transformer, enabled)
    set_fused_lora_linears(transformer, enabled)
