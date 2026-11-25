"""PyTorch emulation of the W8A8G8 base GEMMs on CUDA.

The numerics are defined in ``tinytune/quant.py`` and reproduced here
operation for operation: per-row int8 codes from ``x * (127 / amax)`` in fp32,
exact int32 accumulation (``torch._int_mm``), fp32 epilogue. The only
difference from the numpy reference is the random stream of stochastic
rounding.
"""
import fnmatch

import torch
from torch import nn

from tinytune import quant

CONFIGS = {
    "w8a8g8": quant.W8A8G8,
    "w8a8g8_sr": quant.W8A8G8_SR,
    # Diagnostic: dY stays unquantized, to attribute a loss to dY rounding.
    "w8a8": quant.QuantConfig(grad=False),
    "w8a8g8_keep": quant.W8A8G8,
}
# Layers left in bf16 per arm (fnmatch patterns on the names of
# ``smoothquant.base_linears``). ``_keep``: the three layer types with the
# largest W8A8 error, whose inputs are MLP / attention outputs (E7 step 1,
# results/sq/sq_layers_can.json; #10 PI2 01:29).
KEEP_BF16 = {
    "w8a8g8_keep": ("transformer_blocks.*.ff.linear_out",
                    "transformer_blocks.*.ff_context.linear_out",
                    "single_transformer_blocks.*.attn.to_out"),
}
# Quantized inference bases and the arm whose forward each one runs;
# ``WEIGHT_ONLY`` marks the weight-only base (``WeightOnlyLinear``).
WEIGHT_ONLY = "weight_only"
BASES = {"w8a8": "w8a8g8", "w8a8_keep": "w8a8g8_keep", "w8": WEIGHT_ONLY}
# mlx ``nn.quantize`` defaults, which mflux ``--quantize 8`` uses.
W8_GROUP = 64
W8_BITS = 8


def quantize_rows(x, rounding="nearest"):
    """Symmetric int8 per-row quantization of a 2-D tensor.

    Returns (int8 codes, fp32 scales), as ``quant.quantize_rows``.
    """
    x = x.float()
    amax = x.abs().amax(dim=-1)
    coded = amax > quant.MIN_AMAX
    safe = torch.where(coded, amax, torch.ones_like(amax))
    # A tensor divisor: CUDA turns division by a Python scalar into
    # multiplication by its rounded reciprocal, which is not IEEE division.
    qmax = torch.full_like(amax, quant.QMAX)
    inv = torch.where(coded, qmax / safe, torch.zeros_like(amax))
    scale = torch.where(coded, safe / qmax, torch.zeros_like(amax))
    y = x * inv[:, None]
    if rounding == "nearest":
        y = torch.round(y)  # half to even, as np.rint
    else:
        assert rounding == "stochastic", f"unknown rounding {rounding}"
        y = torch.floor(y + torch.rand_like(y))
    return y.clamp(-quant.QMAX, quant.QMAX).to(torch.int8), scale


class _Int8LinearFn(torch.autograd.Function):
    """y = x W^T + b and dX with int8 GEMMs; W and b are frozen.

    With ``grad_rounding=None`` dY is not quantized and dX is the fp32
    ``(dY * s_w) @ W_q``: the same weight, no rounding of dY. With a
    SmoothQuant scale ``s`` (``W_q`` then codes ``W * s``) the activation is
    quantized as ``x / s`` and dX gets the column scale ``1 / s``.
    """

    @staticmethod
    def forward(ctx, x, w_q, s_w, s_in, bias, grad_rounding):  # pylint: disable=too-many-positional-arguments
        ctx.save_for_backward(w_q, s_w, s_in)
        ctx.grad_rounding = grad_rounding
        x2d = x.reshape(-1, x.shape[-1])
        x_q, s_x = quantize_rows(x2d if s_in is None else x2d.float() / s_in)
        y = torch._int_mm(x_q, w_q.t()).float() * (s_x[:, None] * s_w[None])  # pylint: disable=protected-access
        if bias is not None:
            y = y + bias.float()
        return y.to(x.dtype).reshape(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, dy):
        w_q, s_w, s_in = ctx.saved_tensors
        # Fold the per-output-channel weight scale into dY (exact), then
        # quantize per token.
        g = dy.reshape(-1, dy.shape[-1]).float() * s_w[None]
        if ctx.grad_rounding is None:
            dx = g @ w_q.float()
        else:
            g_q, s_g = quantize_rows(g, ctx.grad_rounding)
            dx = torch._int_mm(g_q, w_q).float() * s_g[:, None]  # pylint: disable=protected-access
        if s_in is not None:
            dx = dx / s_in
        return (dx.to(dy.dtype).reshape(*dy.shape[:-1],
                                        -1), None, None, None, None, None)


class Int8Linear(nn.Module):
    """Frozen base linear with W8A8G8 numerics, built from an ``nn.Linear``.

    Only the int8 weight and its scales are kept; the bf16 weight is dropped.
    ``in_scale`` is an optional SmoothQuant vector over input channels
    (``emulation/smoothquant.py``).
    """

    def __init__(self, linear, config, in_scale=None):
        super().__init__()
        assert config.weight and config.act, (
            f"only int8 weights and activations are emulated, got {config}")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.grad_rounding = config.grad_rounding if config.grad else None
        weight = linear.weight.detach()
        if in_scale is not None:
            in_scale = in_scale.float().to(weight.device)
            weight = weight.float() * in_scale[None]
        w_q, s_w = quantize_rows(weight)
        self.register_buffer("w_q", w_q)
        self.register_buffer("s_w", s_w)
        self.register_buffer("s_in", in_scale)
        self.bias = linear.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, x):
        assert self.s_w.dtype == torch.float32, (
            "weight scales were cast; Int8Linear must not be moved to "
            f"{self.s_w.dtype}")
        return _Int8LinearFn.apply(x, self.w_q, self.s_w, self.s_in, self.bias,
                                   self.grad_rounding)

    def extra_repr(self):
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"grad_rounding={self.grad_rounding}, "
                f"smooth={self.s_in is not None}")


def quantize_affine(w, group=W8_GROUP, bits=W8_BITS):
    """Dequantized weight of mlx's affine group quantization (``mx.quantize``).

    Each group of ``group`` consecutive input channels gets a scale and a
    bias stored in ``w``'s dtype, chosen so that the end of the range with the
    larger magnitude is hit exactly; codes are ``round((w - bias) / scale)``
    clipped to ``[0, 2^bits - 1]``. Returns ``scale * q + bias`` in ``w``'s
    dtype.
    """
    n_out, n_in = w.shape
    assert n_in % group == 0, (w.shape, group)
    n_bins = 2**bits - 1
    wg = w.float().reshape(n_out, n_in // group, group)
    w_max = wg.amax(dim=-1, keepdim=True)
    w_min = wg.amin(dim=-1, keepdim=True)
    mask = w_min.abs() > w_max.abs()
    scale = ((w_max - w_min) / n_bins).clamp_min(1e-7)
    scale = torch.where(mask, scale, -scale)
    edge = torch.where(mask, w_min, w_max)
    q0 = torch.round(edge / scale)
    scale = torch.where(q0 != 0, edge / q0, scale)
    bias = torch.where(q0 == 0, torch.zeros_like(edge), edge)
    scale, bias = scale.to(w.dtype).float(), bias.to(w.dtype).float()
    q = torch.round((wg - bias) / scale).clamp(0, n_bins)
    return (scale * q + bias).reshape(n_out, n_in).to(w.dtype)


class WeightOnlyLinear(nn.Module):
    """Frozen linear with an 8-bit weight and bf16 activations (inference).

    An approximation of mflux ``--quantize 8`` (mlx ``QuantizedLinear``,
    affine, group 64): the weight is quantized as ``quantize_affine`` and
    kept dequantized in its dtype; the matmul is the plain bf16 ``F.linear``.
    Differences from mflux: mlx dequantizes inside ``quantized_matmul`` with
    its own accumulation order; mflux also quantizes linears outside the
    transformer blocks (embedders, ``proj_out``, the text encoder), here only
    the base linears of the blocks are replaced; the rounding formula follows
    mlx's ``affine`` mode but was not compared bit for bit with Metal.
    """

    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("weight", quantize_affine(linear.weight.detach()))
        self.bias = linear.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.bias)

    def extra_repr(self):
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"group={W8_GROUP}, bits={W8_BITS}")


def patch_linears(module, config, scales=None, prefix="", keep=()):
    """Replace every ``nn.Linear`` under ``module`` except LoRA layers.

    ``config`` is a ``QuantConfig`` (``Int8Linear``) or ``WEIGHT_ONLY``
    (``WeightOnlyLinear``, no ``scales``).

    ``scales`` maps ``prefix + name`` (without peft's ``.base_layer``) to a
    SmoothQuant vector; every replaced layer must have one if it is given.
    Layers whose such name matches a pattern in ``keep`` stay as they are.
    Returns the number of replaced layers.
    """
    targets = []
    for name, m in module.named_modules():
        key = prefix + name.replace(".base_layer", "")
        if (type(m) is nn.Linear and "lora_" not in name and  # pylint: disable=unidiomatic-typecheck
                not any(fnmatch.fnmatchcase(key, p) for p in keep)):
            targets.append((name, key, m))
    for name, key, linear in targets:
        in_scale = None
        if scales is not None:
            in_scale = scales[key]
        parent_name, _, attr = name.rpartition(".")
        new = (WeightOnlyLinear(linear) if config == WEIGHT_ONLY else
               Int8Linear(linear, config, in_scale))
        setattr(module.get_submodule(parent_name), attr, new)
    return len(targets)


def patch_base_linears(transformer, config, scales=None, keep=()):
    """Quantize the base linears of the FLUX.2 transformer blocks.

    Covers ``transformer_blocks`` and ``single_transformer_blocks``; LoRA
    ``lora_A`` / ``lora_B`` stay bf16. Call after the LoRA adapter is added,
    so that peft wraps the original layers and LoRA sees the bf16 ``x`` and
    ``dY``. ``scales`` are optional SmoothQuant vectors keyed as in
    ``smoothquant.base_linears``; layers matching a pattern in ``keep``
    (``KEEP_BF16``) stay bf16. Returns the number of replaced layers.
    """
    count = sum(
        patch_linears(getattr(transformer, prefix), config, scales, prefix +
                      ".", keep)
        for prefix in ("transformer_blocks", "single_transformer_blocks"))
    assert count > 0, "no base linear found in the transformer blocks"
    return count


def patch_arm(transformer, arm, scales=None):
    """Quantize the base linears as the training arm ``arm`` (``CONFIGS``)."""
    return patch_base_linears(transformer, CONFIGS[arm], scales,
                              KEEP_BF16.get(arm, ()))


def patch_base(transformer, base):
    """Quantize the base linears for the inference base ``base`` (``BASES``)."""
    arm = BASES[base]
    if arm == WEIGHT_ONLY:
        return patch_base_linears(transformer, WEIGHT_ONLY)
    return patch_arm(transformer, arm)
