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
codes. ``stochastic`` rounding (``floor(v * inv + u)``, ``u ~ U[0, 1)``) is
used only for ``dY``, as the first fallback if nearest rounding loses
quality. Inputs are bf16; ``dY * s_w`` is formed in fp32 before quantizing.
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


def quantize_rows(x, rounding="nearest", rng=None, group=None):
    """Symmetric int8 per-row (or per row and column group) quantization.

    Returns int8 codes shaped like ``x`` and fp32 scales ``[..., K / group]``
    (``[...]`` when ``group`` is None).
    """
    x = np.asarray(x, dtype=np.float32)
    if group is not None:
        k = x.shape[-1]
        assert k % group == 0, f"row length {k} not a multiple of {group}"
        q, s = quantize_rows(x.reshape(*x.shape[:-1], k // group, group),
                             rounding, rng)
        return q.reshape(x.shape), s
    amax = np.abs(x).max(axis=-1)
    coded = amax > MIN_AMAX
    safe = np.where(coded, amax, 1).astype(np.float32)
    inv = np.where(coded, np.float32(QMAX) / safe, 0).astype(np.float32)
    scale = np.where(coded, safe / np.float32(QMAX), 0).astype(np.float32)
    y = x * inv[..., None]
    if rounding == "nearest":
        y = np.rint(y)
    else:
        assert rounding == "stochastic", f"unknown rounding {rounding}"
        y = np.floor(y + rng.random(y.shape, dtype=np.float32))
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
                       rng=None,
                       group=None):
    """dX of a quantized base linear; ``dy: [T, N]``, ``w_q: [N, K]``."""
    g = np.asarray(dy, dtype=np.float32) * s_w[None]
    g_q, s_g = quantize_rows(g, rounding, rng, group)
    if group is not None:
        return grouped_matmul(g_q, s_g, w_q, group)
    return int8_matmul(g_q, w_q).astype(np.float32) * s_g[:, None]
