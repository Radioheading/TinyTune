"""Tests for the PyTorch W8A8G8 emulation against the numpy reference.

The emulation performs the same fp32 operations in the same order as
``tinytune/quant.py`` and accumulates exactly in int32, so with nearest
rounding the codes and the fp32 outputs must match bit for bit (tolerance 0).
Stochastic rounding uses a different random stream; it is checked for its
support (floor or floor + 1) and for unbiasedness.
"""
import copy
import os

import numpy as np
import pytest
import torch

from emulation import int8_linear
from tinytune import quant

MODEL = os.path.expanduser("~/inkling_dm/models/flux2/FLUX.2-klein-base-4B")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="torch._int_mm needs CUDA")


def _linear(k, n, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Linear(k, n, device="cuda")


def _err(a, b):
    """(max abs, max rel) error of ``a`` against reference ``b``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = np.abs(a - b).max()
    return diff, diff / np.abs(b).max()


def test_quantize_rows_matches_reference():
    """Codes and scales are identical to quant.quantize_rows."""
    x = torch.randn(96, 384, device="cuda") * torch.logspace(
        -3, 3, 96, device="cuda")[:, None]
    x[5] = 0
    q, s = int8_linear.quantize_rows(x)
    q_ref, s_ref = quant.quantize_rows(x.cpu().numpy())
    assert np.array_equal(q.cpu().numpy(), q_ref)
    assert np.array_equal(s.cpu().numpy(), s_ref)


@pytest.mark.parametrize("shape", [(64, 384, 256), (2, 160, 3072, 9216)])
def test_linear_matches_reference(shape):
    """Forward and dX equal the numpy reference exactly (fp32 in and out)."""
    *lead, k, n = shape
    linear = _linear(k, n)
    layer = int8_linear.Int8Linear(linear, quant.W8A8G8)
    x = torch.randn(*lead, k, device="cuda", requires_grad=True)
    dy = torch.randn(*lead, n, device="cuda")
    y = layer(x)
    y.backward(dy)

    w_q, s_w = quant.quantize_rows(linear.weight.detach().cpu().numpy())
    x2d = x.detach().reshape(-1, k).cpu().numpy()
    dy2d = dy.reshape(-1, n).cpu().numpy()
    y_ref = quant.linear_forward(x2d, w_q, s_w,
                                 linear.bias.detach().cpu().numpy())
    dx_ref = quant.linear_backward_dx(dy2d, w_q, s_w)
    y_err = _err(y.detach().reshape(-1, n).cpu().numpy(), y_ref)
    dx_err = _err(x.grad.reshape(-1, k).cpu().numpy(), dx_ref)
    print(f"{shape}: y max abs/rel {y_err}, dX max abs/rel {dx_err}")
    assert y_err[0] == 0 and dx_err[0] == 0


def test_unquantized_grad_dx():
    """With grad=False, dX is the fp32 (dY * s_w) @ W_q of the reference."""
    linear = _linear(384, 256)
    layer = int8_linear.Int8Linear(linear, int8_linear.CONFIGS["w8a8"])
    x = torch.randn(64, 384, device="cuda", requires_grad=True)
    dy = torch.randn(64, 256, device="cuda")
    layer(x).backward(dy)
    w_q, s_w = quant.quantize_rows(linear.weight.detach().cpu().numpy())
    dx_ref = (dy.cpu().numpy() * s_w[None]) @ w_q.astype(np.float32)
    # fp32 GEMM with a different summation order: K=256 terms, ~1e-6 rel.
    assert _err(x.grad.cpu().numpy(), dx_ref)[1] < 1e-5


def test_smoothquant_matches_reference():
    """With scale s, y and dX equal the reference on (x / s, W * s)."""
    linear = _linear(384, 256)
    s = torch.rand(384, device="cuda") * 4 + 0.25
    layer = int8_linear.Int8Linear(linear, quant.W8A8G8, in_scale=s)
    x = torch.randn(64, 384, device="cuda", requires_grad=True)
    dy = torch.randn(64, 256, device="cuda")
    y = layer(x)
    y.backward(dy)
    s_np = s.cpu().numpy()
    w_q, s_w = quant.quantize_rows(
        (linear.weight.detach().float() * s[None]).cpu().numpy())
    y_ref = quant.linear_forward((x.detach() / s).cpu().numpy(), w_q, s_w,
                                 linear.bias.detach().cpu().numpy())
    dx_ref = quant.linear_backward_dx(dy.cpu().numpy(), w_q, s_w) / s_np
    assert _err(y.detach().cpu().numpy(), y_ref)[0] == 0
    # The epilogue divides by s in fp32 in both, in the same order.
    assert _err(x.grad.cpu().numpy(), dx_ref)[0] == 0


def test_bf16_output_is_rounded_reference():
    """With bf16 input the output is the fp32 reference cast to bf16."""
    linear = _linear(512, 256)
    layer = int8_linear.Int8Linear(linear, quant.W8A8G8)
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    w_q, s_w = quant.quantize_rows(linear.weight.detach().cpu().numpy())
    y_ref = quant.linear_forward(x.float().cpu().numpy(), w_q, s_w,
                                 linear.bias.detach().cpu().numpy())
    y_ref = torch.from_numpy(y_ref).to(torch.bfloat16)
    assert torch.equal(layer(x).cpu(), y_ref)


def test_stochastic_rounding():
    """Codes are floor or floor + 1 of the scaled row and unbiased."""
    torch.manual_seed(0)
    x = torch.randn(32, 256, device="cuda")
    _, s = int8_linear.quantize_rows(x)
    scaled = x / s[:, None]
    draws = torch.stack([
        int8_linear.quantize_rows(x, "stochastic")[0].float()
        for _ in range(2000)
    ])
    lo = torch.floor(scaled * (1 - 1e-6))
    assert bool(((draws >= lo - 1e-6) & (draws <= lo + 1 + 1e-6)).all())
    assert (draws.mean(0) - scaled).abs().max() < 0.1


def _klein_block_inputs():
    """Inputs to the first double- and single-stream blocks of klein."""
    diffusers = pytest.importorskip("diffusers")
    if not os.path.isdir(MODEL):
        pytest.skip(f"{MODEL} not found")
    pipe = diffusers.Flux2KleinPipeline.from_pretrained(
        MODEL, dtype=torch.bfloat16).to("cuda")
    blocks = {
        "double": pipe.transformer.transformer_blocks[0],
        "single": pipe.transformer.single_transformer_blocks[0],
    }
    captured = {}

    def hook(name):

        def capture(_, args, kwargs):
            if name not in captured:
                captured[name] = (copy.copy(args), dict(kwargs))

        return capture

    handles = [
        b.register_forward_pre_hook(hook(k), with_kwargs=True)
        for k, b in blocks.items()
    ]
    pipe(prompt="a photo of a dog on the beach",
         height=512,
         width=512,
         num_inference_steps=1,
         output_type="latent",
         generator=torch.Generator("cuda").manual_seed(0))
    for h in handles:
        h.remove()
    return blocks, captured


def _run_block(block, args, kwargs, grad_seed=0):
    """Outputs and input gradients of a block for fixed random dY."""
    args = [
        a.detach().requires_grad_(a.is_floating_point())
        if torch.is_tensor(a) else a for a in args
    ]
    kwargs = {
        k:
            v.detach().requires_grad_(
                k in ("hidden_states",
                      "encoder_hidden_states")) if torch.is_tensor(v) else v
        for k, v in kwargs.items()
    }
    outs = block(*args, **kwargs)
    outs = outs if isinstance(outs, tuple) else (outs,)
    gen = torch.Generator("cuda").manual_seed(grad_seed)
    dys = [
        torch.randn(o.shape, device="cuda", generator=gen).to(o.dtype)
        for o in outs
    ]
    torch.autograd.backward(outs, dys)
    leaves = {f"arg{i}": a for i, a in enumerate(args)}
    leaves.update(kwargs)
    grads = {
        k: v.grad.float()
        for k, v in leaves.items()
        if torch.is_tensor(v) and v.requires_grad
    }
    return [o.detach().float() for o in outs], grads


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_klein_block_error():
    """Reports bf16 vs W8A8G8 relative error of real klein blocks.

    dY is Gaussian with a fixed seed. Bound 0.25: a broken layer gives a
    relative error near 1; quality is judged by training (issue #8), not
    here.
    """
    blocks, captured = _klein_block_inputs()
    for name, block in blocks.items():
        args, kwargs = captured[name]
        outs, grads = _run_block(block, args, kwargs)
        qblock = copy.deepcopy(block)
        int8_linear.patch_linears(qblock, quant.W8A8G8)
        q_outs, q_grads = _run_block(qblock, args, kwargs)
        out_err = [round(_rel(q, r), 4) for q, r in zip(q_outs, outs)]
        dx_err = {k: round(_rel(q_grads[k], g), 4) for k, g in grads.items()}
        print(f"klein {name} block: out rel err {out_err}, "
              f"dX rel err {dx_err}")
        assert max(out_err + list(dx_err.values())) < 0.25
