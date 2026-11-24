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

Both skip dW (the base is frozen); the LoRA branch is untouched.
"""
import mlx.core as mx
from mlx import nn
from mlx.utils import tree_map_with_path

from tinytune.ops import int8_gemm

BLOCK_ROOTS = ("transformer_blocks", "single_transformer_blocks")


def quantize_weight(w):
    """Per-output-channel int8 codes and fp32 scales of a weight ``[N, K]``."""
    return int8_gemm.quantize_rows(w.astype(mx.bfloat16))


@mx.custom_function
def _int8_linear(x, w_q, s_w):
    codes, s_x = int8_gemm.quantize_rows(x)
    return int8_gemm.gemm(codes, w_q, s_x, s_w)


@_int8_linear.vjp
def _int8_linear_vjp(primals, cotangent, _):
    x, w_q, s_w = primals
    # dY @ (s_w * W_q) == (dY * s_w) @ W_q: fold the weight scale into dY.
    g, s_g = int8_gemm.quantize_rows(cotangent.astype(mx.bfloat16), s_w)
    ones = mx.ones((x.shape[1],), dtype=mx.float32)
    dx = int8_gemm.gemm(g, w_q, s_g, ones, transpose_b=False)
    return dx, mx.zeros_like(w_q), mx.zeros_like(s_w)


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
    """W8A8G8 frozen base linear; stores only the int8 weight."""

    def __init__(self, linear):
        super().__init__(linear)
        self.w_q, self.s_w = quantize_weight(linear.weight)
        mx.eval(self.w_q, self.s_w)
        self.freeze()

    def _matmul(self, x):
        return _int8_linear(x, self.w_q, self.s_w)


class Bf16BaseLinear(_FrozenBaseLinear):
    """bf16 frozen base linear on the same custom-vjp path (control arm)."""

    def __init__(self, linear):
        super().__init__(linear)
        self.weight = linear.weight.astype(mx.bfloat16)
        self.freeze()

    def _matmul(self, x):
        return _bf16_linear(x, self.weight)


KINDS = {"int8": Int8BaseLinear, "bf16c": Bf16BaseLinear}


def convert_base_linears(transformer, kind, select=lambda root, path: True):
    """Replace selected block linears by ``KINDS[kind]``; returns the count."""
    cls = KINDS[kind]
    count = 0

    def replace(root, path, module):
        nonlocal count
        if not isinstance(module, nn.Linear) or not select(root, path):
            return module
        n, k = module.weight.shape
        tile = int8_gemm.TILE
        assert n % tile["BN"] == 0 and k % tile["BK"] == 0, (
            f"{root}.{path} has shape {(n, k)}, not a tile multiple")
        count += 1
        return cls(module)

    for root in BLOCK_ROOTS:
        for block in getattr(transformer, root):
            leaves = block.leaf_modules()
            block.update_modules(
                tree_map_with_path(lambda p, m, r=root: replace(r, p, m),
                                   leaves,
                                   is_leaf=lambda m: isinstance(m, nn.Module)))
    mx.clear_cache()
    return count
