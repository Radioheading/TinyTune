"""Dump the timestep embedding and modulation vectors of h200 steps (#18).

For K3d's (a) on M5 (PI4 10:4x): at each step in ``--at`` of the bf16
klein-base trajectory (no CFG, as ``infer_rms.py``) records the timestep the
pipeline passes, the scheduler sigma, the input and output of
``time_guidance_embed`` (temb), the three modulation outputs and the
``norm_out.linear`` output (diffusers splits it as scale, shift). Writes
``temb.safetensors`` (keys ``step<k>.<name>``) and ``temb.json`` (scalars,
shapes, dtypes, first values).

usage: python benchmark/dump_temb.py --out DIR [--at 0,14]
"""
import argparse
import json
import os

import safetensors.torch
import torch
from diffusers import Flux2KleinPipeline

MODULES = ("time_guidance_embed", "double_stream_modulation_img",
           "double_stream_modulation_txt", "single_stream_modulation",
           "norm_out.linear")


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
    transformer = pipe.transformer
    step = {"i": -1}
    tensors, scalars = {}, {}

    def on_call(module, args_, kwargs):  # pylint: disable=unused-argument
        step["i"] += 1
        if step["i"] in at:
            t = kwargs["timestep"]
            i = step["i"]
            tensors[f"step{i}.timestep_arg"] = t.detach().float()
            scalars[f"step{i}"] = {
                "timestep_arg": t.flatten()[0].item(),
                "timestep_arg_dtype": str(t.dtype),
            }

    def make_hook(name):

        def hook(module, inputs, output):  # pylint: disable=unused-argument
            if step["i"] not in at:
                return
            i = step["i"]
            k = f"step{i}.{name}"
            if name == "time_guidance_embed":
                tensors[k + ".in_timestep"] = inputs[0].detach()
            out = output[0] if isinstance(output, tuple) else output
            tensors[k + ".out"] = out.detach()

        return hook

    handles = [
        transformer.register_forward_pre_hook(on_call, with_kwargs=True)
    ] + [
        transformer.get_submodule(n).register_forward_hook(make_hook(n))
        for n in MODULES
    ]
    pipe(prompt=args.prompt,
         height=args.resolution,
         width=args.resolution,
         num_inference_steps=args.steps,
         guidance_scale=1.0,
         generator=torch.Generator("cuda").manual_seed(args.seed))
    for h in handles:
        h.remove()
    sigmas = pipe.scheduler.sigmas
    for k in at:
        scalars[f"step{k}"]["scheduler_sigma"] = float(sigmas[k])
    tensors = {k: v.contiguous().cpu() for k, v in tensors.items()}
    os.makedirs(args.out, exist_ok=True)
    safetensors.torch.save_file(tensors,
                                os.path.join(args.out, "temb.safetensors"))
    meta = {
        "args": vars(args),
        "scalars": scalars,
        "note": ("timestep_arg is what the pipeline passes (timestep / 1000);"
                 " the transformer casts it to the hidden dtype (bf16) and "
                 "multiplies by 1000 before time_guidance_embed. "
                 "norm_out.linear.out splits as (scale, shift)."),
        "tensors": {
            k: {
                "dtype": str(v.dtype),
                "shape": list(v.shape),
                "first4": [float(x) for x in v.flatten()[:4]],
                "rms": float(v.float().pow(2).mean().sqrt()),
            } for k, v in tensors.items()
        },
    }
    with open(os.path.join(args.out, "temb.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(scalars))


if __name__ == "__main__":
    main()
