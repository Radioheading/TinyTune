"""Single-stream ``to_qkv_mlp_proj`` W8A8 on h200 (#18, K2d 04:4x request).

Same setup as ``infer_rms.py`` / ``infer_layer_rms.py`` (bf16 trajectory, no
CFG, inputs of steps ``--at``). Only the 20 single-stream
``attn.to_qkv_mlp_proj`` layers are quantized (W8A8, forward of
``int8_linear``), on all output columns or only on a column range: the qkv
columns ``[:3 * inner]`` or the mlp columns ``[3 * inner:]`` that feed
SwiGLU. Per-row activation and per-output-row weight scales make a column
subset of the int8 output exactly the int8 output of those columns.
Reports the transformer output RMS(out - bf16) / RMS(bf16) per variant and,
per layer at the first step, the isolated error on the qkv and mlp columns.
Writes one JSON.

usage: python benchmark/infer_single_mlp.py --out OUT_JSON
"""
import argparse
import copy
import json
import os

import torch
from diffusers import Flux2KleinPipeline
from torch import nn

from benchmark import infer_layer_rms
from emulation import int8_linear


class ColumnInt8(nn.Module):
    """bf16 linear whose output columns ``cols`` come from the W8A8 forward."""

    def __init__(self, linear, cols):
        super().__init__()
        self.linear = linear
        self.int8 = int8_linear.Int8Linear(linear,
                                           int8_linear.CONFIGS["w8a8g8"])
        self.cols = cols

    def forward(self, x):
        y = self.linear(x)
        y[..., self.cols] = self.int8(x)[..., self.cols]
        return y


def patch(transformer, cols):
    """Replace the 20 single-stream to_qkv_mlp_proj; returns the count."""
    count = 0
    for block in transformer.single_transformer_blocks:
        block.attn.to_qkv_mlp_proj = ColumnInt8(block.attn.to_qkv_mlp_proj,
                                                cols)
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",
                        default=os.path.expanduser(
                            "~/inkling_dm/models/flux2/FLUX.2-klein-base-4B"))
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--at", default="0,14")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    at = [int(s) for s in args.at.split(",")]

    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    bf16 = pipe.transformer
    inputs = {}
    for step in at:
        args.at = step
        kwargs = infer_layer_rms.step_inputs(pipe, args)
        with torch.no_grad():
            inputs[step] = (kwargs, bf16(**kwargs)[0])
    inner = bf16.single_transformer_blocks[0].attn.inner_dim
    variants = {
        "all_columns": slice(None),
        "qkv_columns": slice(None, 3 * inner),
        "mlp_columns": slice(3 * inner, None),
    }
    result = {"args": vars(args), "qkv_end": 3 * inner, "output": {}}
    for name, cols in variants.items():
        transformer = copy.deepcopy(bf16)
        row = {"layers": patch(transformer, cols)}
        with torch.no_grad():
            for step, (kwargs, ref) in inputs.items():
                row[f"step{step}"] = infer_layer_rms.rms_ratio(
                    transformer(**kwargs)[0], ref)
        result["output"][name] = row
        print(name, row, flush=True)
        del transformer
        torch.cuda.empty_cache()

    # Isolated per-layer error on the column ranges, first step.
    names = [
        f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj"
        for i in range(len(bf16.single_transformer_blocks))
    ]
    io = infer_layer_rms.layer_io(bf16, inputs[at[0]][0], names, True)
    layers = {}
    with torch.no_grad():
        for name in names:
            x, y = io[name]
            q = int8_linear.Int8Linear(bf16.get_submodule(name),
                                       int8_linear.CONFIGS["w8a8g8"])(x)
            layers[name] = {
                k: infer_layer_rms.rms_ratio(q[..., c], y[..., c])
                for k, c in variants.items()
            }
    result["isolated_step0"] = layers
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
