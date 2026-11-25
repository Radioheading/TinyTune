"""Dump one single-stream block's inputs, weights and intermediates (#18).

For a module-level comparison with mflux (PI4 09:5x / 10:0x): at step
``--at`` of the bf16 klein-base trajectory (no CFG, as ``infer_rms.py``) the
inputs of ``single_transformer_blocks.<i>`` are recorded, then the block is
run alone on them three times: bf16, with ``attn.to_qkv_mlp_proj`` W8A8
(``int8_linear`` forward), and with both of its linears W8A8. Per run the
input and output of ``to_qkv_mlp_proj``, of ``to_out`` and of the block are
saved. Writes ``block<i>.safetensors`` (tensors in their own dtypes),
``block<i>_weights.safetensors`` (the block's bf16 state dict) and
``block<i>.json`` (shapes, dtypes, scalar arguments, RMS errors).

usage: python benchmark/dump_single_block.py --blocks 17,19 --out DIR
"""
import argparse
import copy
import json
import os

import safetensors.torch
import torch
from diffusers import Flux2KleinPipeline

from benchmark import infer_layer_rms
from emulation import int8_linear

SUBMODULES = ("attn.to_qkv_mlp_proj", "attn.to_out")


def run_block(block, inputs):
    """Block output plus input / output of SUBMODULES, all detached."""
    got, handles = {}, []
    for name in SUBMODULES:

        def hook(module, args, output, name=name):  # pylint: disable=unused-argument
            got[f"{name}.in"] = args[0].detach()
            got[f"{name}.out"] = output.detach()

        handles.append(block.get_submodule(name).register_forward_hook(hook))
    args, kwargs = inputs
    with torch.no_grad():
        out = block(*args, **kwargs)
    for h in handles:
        h.remove()
    out = out if isinstance(out, tuple) else (out,)
    for i, t in enumerate(out):
        got[f"block.out{i}"] = t.detach()
    return got


def quantized(block, names):
    """Copy of the block with the linears ``names`` replaced by W8A8."""
    block = copy.deepcopy(block)
    for name in names:
        parent, _, attr = name.rpartition(".")
        setattr(
            block.get_submodule(parent), attr,
            int8_linear.Int8Linear(block.get_submodule(name),
                                   int8_linear.CONFIGS["w8a8g8"]))
    return block


def record_inputs(transformer, kwargs, index):
    """(args, kwargs) the transformer passes to single block ``index``."""
    seen = {}

    def hook(module, args, kw):  # pylint: disable=unused-argument
        seen["io"] = (args, kw)

    h = transformer.single_transformer_blocks[index].register_forward_pre_hook(
        hook, with_kwargs=True)
    with torch.no_grad():
        transformer(**kwargs)
    h.remove()
    return seen["io"]


def flatten_inputs(args, kwargs):
    """Tensors and plain values of the block call, keyed by argument name."""
    tensors, plain = {}, {}
    items = list(enumerate(args)) + list(kwargs.items())
    for key, v in items:
        key = f"input.{key}"
        if torch.is_tensor(v):
            tensors[key] = v
        elif isinstance(v, tuple) and all(torch.is_tensor(t) for t in v):
            for i, t in enumerate(v):
                tensors[f"{key}.{i}"] = t
        else:
            plain[key] = v
    return tensors, plain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",
                        default=os.path.expanduser(
                            "~/inkling_dm/models/flux2/FLUX.2-klein-base-4B"))
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--at", type=int, default=0)
    parser.add_argument("--blocks", default="17,19")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    kwargs = infer_layer_rms.step_inputs(pipe, args)
    transformer = pipe.transformer
    for index in map(int, args.blocks.split(",")):
        block = transformer.single_transformer_blocks[index]
        inputs = record_inputs(transformer, kwargs, index)
        tensors, plain = flatten_inputs(*inputs)
        runs = {
            "bf16": run_block(block, inputs),
            "int8_qkv_mlp": run_block(quantized(block, SUBMODULES[:1]), inputs),
            "int8_both": run_block(quantized(block, SUBMODULES), inputs),
        }
        for run, got in runs.items():
            for k, v in got.items():
                tensors[f"{run}.{k}"] = v
        tensors = {k: v.contiguous().cpu() for k, v in tensors.items()}
        stem = os.path.join(args.out, f"block{index}")
        safetensors.torch.save_file(tensors, stem + ".safetensors")
        safetensors.torch.save_file(
            {
                k: v.contiguous().cpu() for k, v in block.state_dict().items()
            }, stem + "_weights.safetensors")
        errors = {
            run: {
                k: infer_layer_rms.rms_ratio(v, runs["bf16"][k])
                for k, v in got.items()
            } for run, got in runs.items() if run != "bf16"
        }
        meta = {
            "args": vars(args),
            "block": f"single_transformer_blocks.{index}",
            "plain_inputs": {
                k: repr(v) for k, v in plain.items()
            },
            "tensors": {
                k: {
                    "dtype": str(v.dtype),
                    "shape": list(v.shape)
                } for k, v in tensors.items()
            },
            "rms_ratio_vs_bf16": errors,
        }
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        print(index, json.dumps(errors), flush=True)


if __name__ == "__main__":
    main()
