"""The single definition of the W8A8G8 training format.

W8A8G8 quantizes only the frozen base GEMMs of the diffusion transformer:
every ``Linear`` inside the double-stream (``transformer_blocks``) and
single-stream (``single_transformer_blocks``) blocks. Embedders, modulation
projections outside the blocks, the final norm/projection and the LoRA branch
stay in bf16.

For a base linear ``y = x @ W.T + b`` with ``x: [T, K]``, ``W: [N, K]``:

* Weight: symmetric int8, one fp32 scale per output channel (row of ``W``),
  quantized once from the bf16 weight.
* Activation: symmetric int8, one fp32 scale per token (row of ``x``),
  computed on the fly from the bf16 input.
* Forward: ``y = (x_q @ W_q.T)_int32 * s_x[:, None] * s_w[None, :] + b``.
* Backward (``dX`` only; the base weight is frozen): the GEMM contracts over
  the output channels, so the per-output-channel weight scale is folded into
  ``dY`` first, which is exact: ``dY @ (s_w * W_q) = (dY * s_w) @ W_q``.
  ``g = dY * s_w[None, :]`` is then quantized per token (int8, fp32 scale)
  and ``dX = (g_q @ W_q)_int32 * s_g[:, None]``.
* The LoRA branch sees the unquantized bf16 ``x`` and ``dY``.

Per row, with ``amax`` the fp32 max of ``|row|``: ``scale = amax / 127``
and ``code = clip(rint(v * (127 / amax)), -127, 127)``, i.e. the kernels
multiply by the fp32 reciprocal instead of dividing by ``scale``. ``rint`` is
round-half-to-even. A row with ``amax <= MIN_AMAX`` gets scale 0 and all-zero
codes. ``stochastic`` rounding is used only for ``g = dY * s_w`` (SR_DY,
issue #10): ``code = clip(floor(v * inv + u), -127, 127)`` with ``v * inv``
and the sum in fp32 and ``u`` a deterministic function of the element and a
seed, so the M5 kernel and the h200 emulation draw the same numbers:

* ``u = sr_uniform(seed, rows, cols)``: for row ``r`` (token, flattened) and
  column ``c`` (output channel, absolute even when grouped), in uint32
  arithmetic mod 2^32::

    h = c * 0x9E3779B1 + r * 0x85EBCA77 + seed
    h ^= h >> 15; h *= 0x2C1B3C6D; h ^= h >> 12; h *= 0x297A2D39; h ^= h >> 15
    u = float32(h >> 8) * 2^-24          # in [0, 1), 24 bits

* ``seed = sr_seed(train_seed, step, layer)``
  ``= train_seed * 0x9E3779B1 + step * 0x85EBCA77 + layer * 0xC2B2AE3D``,
  ``step`` the optimizer step from 0 and ``layer`` the index (0-99) of the
  base linear in ``model.transformer`` module order: 5 double-stream blocks,
  then 20 single-stream blocks, in definition order within a block. dY of a
  layer is quantized once per step, with or without checkpointing.

Inputs are bf16; ``dY * s_w`` is formed in fp32 before quantizing.
Accumulation is exact int32; the epilogue is
``float(acc) * (s_x[m] * s_w[n]) (+ bias)`` in fp32, cast to bf16.

Metal compiles with fast math, so ``127 / amax`` can differ from IEEE by an
ulp; a code can then differ from this reference by 1 when ``v * inv`` lies
within an ulp of a rounding boundary. Kernel tests allow that and nothing
more.

Grouped variant (candidate if per-token scales lose quality): ``group=G``
gives the left operand (``x`` forward, ``g = dY * s_w`` for dX) one scale
per row and per ``G`` consecutive columns of the contraction dimension; the
weight keeps per-output-channel scales. Each group's int32 partial sum is
multiplied by its fp32 scale and summed in fp32:
``y[m, n] = s_w[n] * sum_g s_x[m, g] * (x_q[m, g] @ W_q[n, g])``.
``group=None`` is the per-token format above.

The functions below are the numpy reference. The M5 kernels (MLX) and the
h200 emulation (PyTorch, ``torch._int_mm``) are tested against them.
"""
import dataclasses

import numpy as np

QMAX = 127
_U32 = np.uint32
# Rows at or below this amax are treated as all-zero (scale 0).
MIN_AMAX = 1e-30


@dataclasses.dataclass(frozen=True)
class QuantConfig:
    """Which operands of the base GEMMs are int8 and how dY is rounded."""
    weight: bool = True
    act: bool = True
    grad: bool = True
    grad_rounding: str = "nearest"  # "nearest" or "stochastic"

    def __post_init__(self):
        assert self.grad_rounding in ("nearest", "stochastic"), (
            f"unknown grad_rounding {self.grad_rounding}")


W8A8G8 = QuantConfig()
W8A8G8_SR = QuantConfig(grad_rounding="stochastic")


def sr_seed(train_seed, step, layer):
    """uint32 seed of one dY quantization (see the module docstring)."""
    with np.errstate(over="ignore"):
        return _U32(train_seed) * _U32(0x9E3779B1) + _U32(step) * _U32(
            0x85EBCA77) + _U32(layer) * _U32(0xC2B2AE3D)


def sr_uniform(seed, rows, cols):
    """fp32 ``[rows, cols]`` uniforms in [0, 1) for stochastic rounding."""
    r = np.arange(rows, dtype=_U32)[:, None]
    c = np.arange(cols, dtype=_U32)[None]
    with np.errstate(over="ignore"):
        h = c * _U32(0x9E3779B1) + r * _U32(0x85EBCA77) + _U32(seed)
        h ^= h >> _U32(15)
        h *= _U32(0x2C1B3C6D)
        h ^= h >> _U32(12)
        h *= _U32(0x297A2D39)
        h ^= h >> _U32(15)
    return (h >> _U32(8)).astype(np.float32) * np.float32(2.0**-24)


def quantize_rows(x, rounding="nearest", seed=None, group=None):
    """Symmetric int8 per-row (or per row and column group) quantization.

    Returns int8 codes shaped like ``x`` and fp32 scales ``[..., K / group]``
    (``[...]`` when ``group`` is None). ``stochastic`` rounding needs the
    uint32 ``seed``; rows are numbered over all leading axes.
    """
    x = np.asarray(x, dtype=np.float32)
    u = None
    if rounding == "stochastic":
        assert seed is not None, "stochastic rounding needs a seed"
        k = x.shape[-1]
        u = sr_uniform(seed, x.size // k, k).reshape(x.shape)
    else:
        assert rounding == "nearest", f"unknown rounding {rounding}"
    if group is not None:
        k = x.shape[-1]
        assert k % group == 0, f"row length {k} not a multiple of {group}"
        grouped = (*x.shape[:-1], k // group, group)
        q, s = _quantize_last_axis(x.reshape(grouped),
                                   None if u is None else u.reshape(grouped))
        return q.reshape(x.shape), s
    return _quantize_last_axis(x, u)


def _quantize_last_axis(x, u):
    """Codes and scales along the last axis; ``u`` None means nearest."""
    amax = np.abs(x).max(axis=-1)
    coded = amax > MIN_AMAX
    safe = np.where(coded, amax, 1).astype(np.float32)
    inv = np.where(coded, np.float32(QMAX) / safe, 0).astype(np.float32)
    scale = np.where(coded, safe / np.float32(QMAX), 0).astype(np.float32)
    y = x * inv[..., None]
    y = np.rint(y) if u is None else np.floor(y + u)
    return np.clip(y, -QMAX, QMAX).astype(np.int8), scale


def int8_matmul(a, b):
    """Exact int8 x int8 -> int32 matmul ``a @ b``."""
    return a.astype(np.int32) @ b.astype(np.int32)


def grouped_matmul(a_q, s_a, b_q, group):
    """``sum_g s_a[:, g] * (a_q[:, g] @ b_q[g])`` in fp32; ``b_q: [K, N]``."""
    out = np.zeros((a_q.shape[0], b_q.shape[1]), dtype=np.float32)
    for g in range(a_q.shape[1] // group):
        cols = slice(g * group, (g + 1) * group)
        part = int8_matmul(a_q[:, cols], b_q[cols]).astype(np.float32)
        out += part * s_a[:, g:g + 1]
    return out


def linear_forward(x, w_q, s_w, bias=None, group=None):
    """Forward of a quantized base linear; ``x: [T, K]``, ``w_q: [N, K]``."""
    if group is None:
        x_q, s_x = quantize_rows(x)
        y = int8_matmul(x_q, w_q.T).astype(
            np.float32) * (s_x[:, None] * s_w[None])
    else:
        x_q, s_x = quantize_rows(x, group=group)
        y = grouped_matmul(x_q, s_x, w_q.T, group) * s_w[None]
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y


def linear_backward_dx(dy,
                       w_q,
                       s_w,
                       *,
                       rounding="nearest",
                       seed=None,
                       group=None):
    """dX of a quantized base linear; ``dy: [T, N]``, ``w_q: [N, K]``."""
    g = np.asarray(dy, dtype=np.float32) * s_w[None]
    g_q, s_g = quantize_rows(g, rounding, seed, group)
    if group is not None:
        return grouped_matmul(g_q, s_g, w_q, group)
    return int8_matmul(g_q, w_q).astype(np.float32) * s_g[:, None]
