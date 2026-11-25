"""Tests for the PyTorch W8A8G8 emulation against the numpy reference.

The emulation performs the same fp32 operations in the same order as
``tinytune/quant.py`` and accumulates exactly in int32, so with nearest
rounding the codes and the fp32 outputs must match bit for bit (tolerance 0).
Stochastic rounding uses a different random stream; it is checked for its
support (floor or floor + 1) and for unbiasedness.
"""
import copy
import fnmatch
import json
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


def _toy_transformer():
    """Two double- and two single-stream blocks with klein's linear names."""
    nn = torch.nn

    def module(**children):
        m = nn.Module()
        for k, v in children.items():
            setattr(m, k, v)
        return m

    torch.manual_seed(0)
    lin = lambda: nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)  # pylint: disable=unnecessary-lambda-assignment
    double = lambda: module(  # pylint: disable=unnecessary-lambda-assignment
        attn=module(to_q=lin(), to_out=nn.ModuleList([lin()]), to_add_out=lin()
                   ),
        ff=module(linear_in=lin(), linear_out=lin()),
        ff_context=module(linear_in=lin(), linear_out=lin()))
    single = lambda: module(attn=module(to_qkv_mlp_proj=lin(), to_out=lin()))  # pylint: disable=unnecessary-lambda-assignment
    return module(transformer_blocks=nn.ModuleList([double(),
                                                    double()]),
                  single_transformer_blocks=nn.ModuleList([single(),
                                                           single()]))


def test_keep_arm():
    """Kept layers equal the bf16 layers bit for bit, the others naive."""
    base = _toy_transformer()
    keep, naive = copy.deepcopy(base), copy.deepcopy(base)
    assert int8_linear.patch_arm(keep, "w8a8g8_keep") == 12
    assert int8_linear.patch_arm(naive, "w8a8g8") == 18
    x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    n_kept = 0
    for name, m in base.named_modules():
        if type(m) is not torch.nn.Linear:  # pylint: disable=unidiomatic-typecheck
            continue
        kept = name.endswith(
            (".ff.linear_out",
             ".ff_context.linear_out")) or (name.startswith("single") and
                                            name.endswith(".attn.to_out"))
        n_kept += kept
        ref = m if kept else naive.get_submodule(name)
        got = keep.get_submodule(name)
        assert type(got) is type(ref), name  # pylint: disable=unidiomatic-typecheck
        outs = []
        for layer in (got, ref):
            xi = x.clone().requires_grad_()
            y = layer(xi)
            y.backward(dy)
            outs.append((y.detach(), xi.grad))
        assert torch.equal(outs[0][0], outs[1][0]), name
        assert torch.equal(outs[0][1], outs[1][1]), name
    assert n_kept == 6


def test_keep_patterns_on_klein_names():
    """On klein's 100 base linears the keep arm leaves 30 layers in bf16."""
    path = os.path.join(os.path.dirname(__file__), "..", "results", "sq",
                        "base_linears.json")
    with open(path, encoding="utf-8") as f:
        names = [layer["name"] for layer in json.load(f)["layers"]]
    kept = [
        n for n in names if any(
            fnmatch.fnmatchcase(n, p)
            for p in int8_linear.KEEP_BF16["w8a8g8_keep"])
    ]
    assert len(names) == 100 and len(kept) == 30
    assert {n.split(".", 2)[2] for n in kept
           } == {"ff.linear_out", "ff_context.linear_out", "attn.to_out"}
    assert not any(n.endswith("to_out.0") for n in kept)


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


def test_quantize_affine_error_and_edges():
    """8-bit affine group-64 weights: error within half a step, the larger
    magnitude end of each group exact, a grid on the codes reproduced."""
    w = torch.randn(48, 256, device="cuda", dtype=torch.bfloat16)
    w[3, 64:128] = 0  # all-zero group
    w[5, 7] = 40.0  # outlier
    dq = int8_linear.quantize_affine(w)
    assert dq.dtype == w.dtype and dq.shape == w.shape
    wg = w.float().reshape(48, 4, 64)
    dg = dq.float().reshape(48, 4, 64)
    step = (wg.amax(-1) - wg.amin(-1)) / 255
    # Half a step, the bf16 rounding of the scale times up to 255 codes
    # (<= step / 2), and the bf16 rounding of scale * q + bias.
    bound = step + wg.abs().amax(-1) * 2.0**-8
    assert bool(((wg - dg).abs().amax(-1) <= bound).all())
    assert not dg[3, 1].any()
    big = wg.abs().argmax(-1, keepdim=True)
    assert torch.equal(wg.gather(-1, big), dg.gather(-1, big))
    # Values on the code grid (step 1/8, both ends present) come back
    # unchanged.
    codes = torch.cat([torch.tensor([0, 255]), torch.randperm(254)[:62] + 1])
    grid = (codes.cuda() - 255).float() / 8
    exact = grid.repeat(2, 1).to(torch.bfloat16)
    assert torch.equal(int8_linear.quantize_affine(exact), exact)


def test_weight_only_base():
    """``w8`` replaces all 18 toy linears with bf16-activation layers whose
    output is ``F.linear`` with the dequantized weight."""
    base = _toy_transformer()
    w8 = copy.deepcopy(base)
    assert int8_linear.patch_base(w8, "w8") == 18
    x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    for name, m in base.named_modules():
        if type(m) is not torch.nn.Linear:  # pylint: disable=unidiomatic-typecheck
            continue
        got = w8.get_submodule(name)
        assert isinstance(got, int8_linear.WeightOnlyLinear), name
        ref = torch.nn.functional.linear(
            x, int8_linear.quantize_affine(m.weight.detach()), m.bias)
        assert torch.equal(got(x), ref), name
        diff = (got(x) - m(x)).float().norm() / m(x).float().norm()
        assert diff < 0.01, (name, diff)
