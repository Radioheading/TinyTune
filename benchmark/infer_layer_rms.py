"""Per-layer error of quantized inference bases on h200 (#18, PI4 09:1x).

Takes the transformer inputs of one denoising step of the bf16 klein-base
pipeline (no CFG, as ``infer_rms.py``) and, for every base linear of the
transformer blocks, gives RMS(y_q - y_bf16) / RMS(y_bf16):

* ``isolated``: the quantized layer on the layer's own bf16 input, so only
  that layer's rounding counts;
* ``cumulative``: the layer output inside the fully quantized transformer
  against the same layer in the bf16 transformer, so errors of earlier layers
  are included (where the two paths drift apart).

``tail`` gives the cumulative error and the bf16 RMS at the ``norm_out``
input (image tokens after the last block), the ``norm_out`` output and the
``proj_out`` output (= transformer output); neither module is quantized.

Layer names are diffusers names with the mflux name next to them. Only the
100 base linears of ``transformer_blocks`` / ``single_transformer_blocks`` are
quantized. Writes one JSON.

usage: python benchmark/infer_layer_rms.py --out OUT_JSON
"""
import argparse
import copy
import json
import os

import torch
from diffusers import Flux2KleinPipeline

from emulation import int8_linear
from examples.dreambooth import mflux_lora
from tinytune import quant


def parse_args():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",
                        default=os.path.expanduser(
                            "~/inkling_dm/models/flux2/FLUX.2-klein-base-4B"))
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--at", type=int, default=0, help="step to compare")
    parser.add_argument("--bases", default="w8a8,w8")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def rms_ratio(out, ref):
    """RMS(out - ref) / RMS(ref) in fp32."""
    out, ref = out.float(), ref.float()
    return ((out - ref).pow(2).mean() / ref.pow(2).mean()).sqrt().item()


def step_inputs(pipe, args):
    """Transformer kwargs of denoising step ``args.at`` (no CFG)."""
    calls = []

    def record(module, args_, kwargs, output):  # pylint: disable=unused-argument
        calls.append(kwargs if len(calls) == args.at else None)

    handle = pipe.transformer.register_forward_hook(record, with_kwargs=True)
    pipe(prompt=args.prompt,
         height=args.resolution,
         width=args.resolution,
         num_inference_steps=args.steps,
         guidance_scale=1.0,
         generator=torch.Generator("cuda").manual_seed(args.seed))
    handle.remove()
    return calls[args.at]


def base_linears(transformer):
    """{diffusers name: module} of the base linears ``patch_base`` replaces."""
    out = {}
    for prefix in ("transformer_blocks", "single_transformer_blocks"):
        for name, m in getattr(transformer, prefix).named_modules():
            if type(m) is torch.nn.Linear:  # pylint: disable=unidiomatic-typecheck
                out[f"{prefix}.{name}"] = m
    return out


def layer_io(transformer, kwargs, names, keep_input):
    """Run once; returns {name: (input or None, output)} of the layers."""
    io, handles = {}, []
    modules = dict(transformer.named_modules())
    for name in names:

        def hook(module, inputs, output, name=name):  # pylint: disable=unused-argument
            io[name] = (inputs[0].detach() if keep_input else None,
                        output.detach())

        handles.append(modules[name].register_forward_hook(hook))
    with torch.no_grad():
        transformer(**kwargs)
    for h in handles:
        h.remove()
    return io


def tail_io(transformer, kwargs):
    """The three tail points of one forward: ``norm_out`` input (image
    tokens after the last block), ``norm_out`` output, ``proj_out`` output."""
    io = {}

    def norm_hook(module, inputs, output):  # pylint: disable=unused-argument
        io["norm_out_in"] = inputs[0].detach()
        io["norm_out_out"] = output.detach()

    def proj_hook(module, inputs, output):  # pylint: disable=unused-argument
        io["proj_out_out"] = output.detach()

    handles = [
        transformer.norm_out.register_forward_hook(norm_hook),
        transformer.proj_out.register_forward_hook(proj_hook)
    ]
    with torch.no_grad():
        transformer(**kwargs)
    for h in handles:
        h.remove()
    return io


def rms(x):
    """RMS of a tensor in fp32."""
    return x.float().pow(2).mean().sqrt().item()


def quantized_layer(linear, base):
    """One base linear as the inference base ``base`` would replace it."""
    arm = int8_linear.BASES[base]
    if arm == int8_linear.WEIGHT_ONLY:
        return int8_linear.WeightOnlyLinear(linear)
    return int8_linear.Int8Linear(linear, int8_linear.CONFIGS[arm])


def main():
    args = parse_args()
    bases = args.bases.split(",")
    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    kwargs = step_inputs(pipe, args)
    bf16 = pipe.transformer
    linears = base_linears(bf16)
    ref = layer_io(bf16, kwargs, linears, keep_input=True)
    ref_tail = tail_io(bf16, kwargs)
    tail = {k: {"ref_rms": rms(v)} for k, v in ref_tail.items()}
    rows = {
        name: {
            "mflux": mflux_lora.to_mflux_path(name),
            "shape": list(m.weight.shape)
        } for name, m in linears.items()
    }
    with torch.no_grad():
        for name, linear in linears.items():
            x, y = ref[name]
            for base in bases:
                rows[name][f"{base}_isolated"] = rms_ratio(
                    quantized_layer(linear, base)(x), y)
    for base in bases:
        transformer = copy.deepcopy(bf16)
        assert int8_linear.patch_base(transformer, base) == len(linears)
        got = layer_io(transformer, kwargs, linears, keep_input=False)
        for name in linears:
            rows[name][f"{base}_cumulative"] = rms_ratio(
                got[name][1], ref[name][1])
        for k, v in tail_io(transformer, kwargs).items():
            tail[k][f"{base}_cumulative"] = rms_ratio(v, ref_tail[k])
        del transformer
        torch.cuda.empty_cache()
    result = {
        "args": vars(args),
        "quantized": "the 100 base linears of the transformer blocks only",
        "min_amax": quant.MIN_AMAX,
        "tail": tail,
        "layers": rows,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
