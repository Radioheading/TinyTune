"""Qwen3 + LoRA with TinyTune's frozen base linears and fusions.

``load_lora_model(path, base, fused=...)`` loads an mlx_lm Qwen3 in bf16,
wraps every attention and MLP linear of every decoder layer in an mlx_lm
``LoRALinear`` and replaces the frozen base under it:

* ``"bf16c"``: ``tinytune.lora.Bf16BaseLinear`` (bf16 GEMM, dX-only vjp),
  the control arm.
* ``"int8"``: ``tinytune.lora.Int8BaseLinear`` (W8A8G8, ``tinytune.quant``).

The token embedding (tied with the LM head), the norms and the LoRA branch
stay bf16, as the embedders and LoRA branch of the FLUX.2 trainer do.

``fused=True`` (int8 only) adds the two fusions that carry over from FLUX.2:

* every ``LoRALinear`` runs as ``tinytune.lora._lora_int8_linear`` (the
  casts and the LoRA sum inside the int8 kernels);
* the q / k RMSNorm + RoPE run as ``tinytune.ops.fused.norm_rope``. That
  kernel rotates adjacent pairs ``(2i, 2i + 1)``; Qwen3 rotates ``(i,
  i + D/2)``. The q_proj / k_proj output rows (and their LoRA ``B``
  columns) and the q_norm / k_norm weights are permuted per head so that
  pair ``(i, i + D/2)`` lands on ``(2i, 2i + 1)``. q and k get the same
  permutation of the head dimension, so ``q . k`` and the attention are
  unchanged; v and o_proj are untouched.
"""
import mlx.core as mx
from mlx import nn
from mlx_lm.models import qwen3
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load

from tinytune import lora as ttlora
from tinytune.ops import fused as ttfused
from tinytune.ops import int8_gemm

LORA_KEYS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
             "mlp.down_proj")
BASES = ("bf16c", "int8")


def load_lora_model(path, base, *, rank=16, scale=2.0, seed=0, fused=False):
    """(model, tokenizer) with LoRA on every decoder linear and ``base``."""
    assert base in BASES, base
    assert not fused or base == "int8", "fusions are int8-only"
    model, tokenizer = load(str(path))
    model.freeze()
    mx.random.seed(seed)
    linear_to_lora_layers(model, len(model.model.layers), {
        "rank": rank,
        "scale": scale,
        "dropout": 0.0,
        "keys": list(LORA_KEYS)
    })
    cls = ttlora.KINDS[base]
    tile = int8_gemm.TILE
    for layer in model.model.layers:
        for _, module in layer.named_modules():
            if isinstance(module, LoRALinear):
                n, k = module.linear.weight.shape
                assert n % tile["BN"] == 0 and k % tile["BK"] == 0, (n, k)
                module.linear = cls(module.linear)
                module.__class__ = Bf16LoRALinear
        mx.clear_cache()
    if fused:
        set_fusions(model)
    mx.eval(model.parameters())
    return model, tokenizer


class Bf16LoRALinear(LoRALinear):
    """mlx_lm ``LoRALinear`` with the LoRA products in bf16 (fp32 master
    weights, cast at use), the precision of ``_lora_int8_linear``; every arm
    uses it so the arms differ only in the base GEMM."""

    def __call__(self, x):
        y = self.linear(x)
        a = self.lora_a.astype(x.dtype)
        b = self.lora_b.astype(x.dtype)
        return y + (self.scale * ((x @ a) @ b)).astype(x.dtype)


class FusedLoRALinear(Bf16LoRALinear):
    """``Bf16LoRALinear`` over ``Int8BaseLinear`` as one
    ``tinytune.lora._lora_int8_linear`` (same parameters)."""

    def __call__(self, x):
        base = self.linear
        fn = ttlora._lora_int8_linear(base.smooth, base.stochastic,  # pylint: disable=protected-access
                                      float(self.scale), False)
        y = fn(x.reshape(-1, base.in_dims), self.lora_a, self.lora_b,
               base.w_q, base.s_w, base.inv_s, base.seed())
        return y.reshape(*x.shape[:-1], base.out_dims)


def _pair_perm(head_dim):
    """New position ``2i`` <- old ``i``, ``2i + 1`` <- old ``i + D/2``."""
    half = head_dim // 2
    return [j // 2 + (j % 2) * half for j in range(head_dim)]


def _permute_rows(base, perm):
    """Permute the output rows of a frozen base linear (int8: codes and
    scales; bf16c: the weight)."""
    idx = mx.array(perm)
    if isinstance(base, ttlora.Int8BaseLinear):
        base.w_q = base.w_q[idx]
        base.s_w = base.s_w[idx]
    else:
        base.weight = base.weight[idx]


class FusedNormRopeAttention(qwen3.Attention):
    """Qwen3 attention with q / k RMSNorm + RoPE as ``norm_rope`` (training
    and full-sequence scoring; no KV cache). Needs ``permute_qk``."""

    def __call__(self, x, mask=None, cache=None):
        assert cache is None, "fused attention is for full sequences"
        b, length, _ = x.shape
        q = self.q_proj(x).reshape(b, length, self.n_heads,
                                   -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, length, self.n_kv_heads,
                                   -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, length, self.n_kv_heads,
                                   -1).transpose(0, 2, 1, 3)
        cos, sin = rope_tables(length, q.shape[-1], self.rope_base)
        q = ttfused.norm_rope(q, self.q_norm.weight, cos, sin,
                              eps=self.q_norm.eps, out_dtype=x.dtype)
        k = ttfused.norm_rope(k, self.k_norm.weight, cos, sin,
                              eps=self.k_norm.eps, out_dtype=x.dtype)
        out = scaled_dot_product_attention(q, k, v, cache=None,
                                           scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, length, -1))


_ROPE_CACHE = {}


def rope_tables(length, head_dim, base):
    """fp32 ``cos, sin [length, D/2]`` of the non-traditional Qwen3 RoPE."""
    key = (length, head_dim, base)
    if key not in _ROPE_CACHE:
        inv = base**(-mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim)
        ang = mx.arange(length, dtype=mx.float32)[:, None] * inv[None]
        _ROPE_CACHE[key] = (mx.cos(ang), mx.sin(ang))
        mx.eval(*_ROPE_CACHE[key])
    return _ROPE_CACHE[key]


def permute_qk(attn):
    """Reorder q / k head dims into the adjacent-pair RoPE layout."""
    d = attn.q_norm.weight.shape[0]
    perm = _pair_perm(d)
    for proj, heads in ((attn.q_proj, attn.n_heads), (attn.k_proj,
                                                      attn.n_kv_heads)):
        rows = [h * d + p for h in range(heads) for p in perm]
        _permute_rows(proj.linear, rows)
        proj.lora_b = proj.lora_b[:, mx.array(rows)]
    for norm in (attn.q_norm, attn.k_norm):
        norm.weight = norm.weight[mx.array(perm)]


def set_fusions(model, *, lora=True, norm_rope=True):
    """Fused int8 + LoRA linears (int8 base only) and / or fused q / k
    RMSNorm + RoPE (any base)."""
    for layer in model.model.layers:
        attn = layer.self_attn
        if norm_rope:
            assert attn.rope.traditional is False and attn.rope.scale == 1.0
            permute_qk(attn)
            attn.rope_base = attn.rope.base
            attn.__class__ = FusedNormRopeAttention
        if lora:
            for _, module in layer.named_modules():
                if isinstance(module, LoRALinear):
                    assert isinstance(module.linear, ttlora.Int8BaseLinear)
                    module.__class__ = FusedLoRALinear


def lm_logits(model, hidden):
    """Tied LM head on gathered hidden states."""
    return model.model.embed_tokens.as_linear(hidden)


def lora_state(model):
    """{name: array} of the LoRA parameters, in the stock (unpermuted) layout
    for any arm, so adapters of every arm are interchangeable."""
    from mlx.utils import tree_flatten  # pylint: disable=import-outside-toplevel
    out = dict(tree_flatten(model.trainable_parameters()))
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        if not isinstance(attn, FusedNormRopeAttention):
            continue
        d = attn.q_norm.weight.shape[0]
        perm = _pair_perm(d)
        inv = [0] * d
        for new, old in enumerate(perm):
            inv[old] = new
        for name, heads in (("q_proj", attn.n_heads), ("k_proj",
                                                       attn.n_kv_heads)):
            key = f"model.layers.{i}.self_attn.{name}.lora_b"
            rows = [h * d + p for h in range(heads) for p in inv]
            out[key] = out[key][:, mx.array(rows)]
    return out


def load_lora_state(model, arrays):
    """Inverse of ``lora_state``: load stock-layout LoRA arrays."""
    from mlx.utils import tree_unflatten  # pylint: disable=import-outside-toplevel
    arrays = dict(arrays)
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        if not isinstance(attn, FusedNormRopeAttention):
            continue
        d = attn.q_norm.weight.shape[0]
        perm = _pair_perm(d)
        for name, heads in (("q_proj", attn.n_heads), ("k_proj",
                                                       attn.n_kv_heads)):
            key = f"model.layers.{i}.self_attn.{name}.lora_b"
            rows = [h * d + p for h in range(heads) for p in perm]
            arrays[key] = arrays[key][:, mx.array(rows)]
    model.update(tree_unflatten(list(arrays.items())))
    mx.eval(model.trainable_parameters())


def count_params(model):
    """(trainable, LoRA-wrapped base linears)."""
    from mlx.utils import tree_flatten  # pylint: disable=import-outside-toplevel
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    bases = sum(1 for layer in model.model.layers
                for _, m in layer.named_modules() if isinstance(m, LoRALinear))
    return trainable, bases


__all__ = ["load_lora_model", "set_fusions", "lm_logits", "lora_state",
           "load_lora_state", "count_params", "nn"]
