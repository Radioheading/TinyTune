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


def quantize_rows(x, rounding="nearest", rng=None):
    """Symmetric int8 per-row quantization; returns (int8, fp32 scales)."""
    x = np.asarray(x, dtype=np.float32)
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


def linear_forward(x, w_q, s_w, bias=None):
    """Forward of a quantized base linear; ``x: [T, K]``, ``w_q: [N, K]``."""
    x_q, s_x = quantize_rows(x)
    y = int8_matmul(x_q, w_q.T).astype(np.float32) * (s_x[:, None] * s_w[None])
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y


def linear_backward_dx(dy, w_q, s_w, rounding="nearest", rng=None):
    """dX of a quantized base linear; ``dy: [T, N]``, ``w_q: [N, K]``."""
    g = np.asarray(dy, dtype=np.float32) * s_w[None]
    g_q, s_g = quantize_rows(g, rounding, rng)
    return int8_matmul(g_q, w_q).astype(np.float32) * s_g[:, None]
