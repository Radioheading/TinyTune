"""Single-step transformer error of quantized inference bases on h200 (#18).

Runs the bf16 klein-base pipeline once without CFG and records the
transformer inputs and output at the given denoising steps. Each base of
``int8_linear.BASES`` then runs the transformer on the same inputs (the bf16
trajectory), and the error is RMS(out - bf16) / RMS(bf16), the measure of
K2c's ``07_K2_infer_diag`` on M5. No LoRA. ``--bases`` may include
``bf16``, a control that only recomputes the reference. Writes one JSON.

usage: python benchmark/infer_rms.py --out OUT_JSON [--bases w8a8,w8]
"""
import argparse
import copy
import json
import os

import torch
from diffusers import Flux2KleinPipeline

from emulation import int8_linear


def parse_args():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",
                        default=os.path.expanduser(
                            "~/inkling_dm/models/flux2/FLUX.2-klein-base-4B"))
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--at", default="0,14", help="steps to compare")
    parser.add_argument("--bases", default=",".join(int8_linear.BASES))
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def rms_ratio(out, ref):
    """RMS(out - ref) / RMS(ref) in fp32."""
    out, ref = out.float(), ref.float()
    return ((out - ref).pow(2).mean() / ref.pow(2).mean()).sqrt().item()


def main():
    args = parse_args()
    at = [int(s) for s in args.at.split(",")]
    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    calls = []

    def record(module, args_, kwargs, output):  # pylint: disable=unused-argument
        if len(calls) in at:
            calls.append((kwargs, output[0].detach().clone()))
        else:
            calls.append(None)

    handle = pipe.transformer.register_forward_hook(record, with_kwargs=True)
    # guidance_scale 1 turns CFG off: one transformer call per step.
    pipe(prompt=args.prompt,
         height=args.resolution,
         width=args.resolution,
         num_inference_steps=args.steps,
         guidance_scale=1.0,
         generator=torch.Generator("cuda").manual_seed(args.seed))
    handle.remove()
    assert len(calls) == args.steps, len(calls)
    recorded = {step: calls[step] for step in at}

    result = {"args": vars(args), "rms_ratio": {}}
    bf16 = pipe.transformer
    for base in args.bases.split(","):
        transformer = copy.deepcopy(bf16)
        # "bf16" is the control: recomputing the reference must give 0.
        count = 0 if base == "bf16" else int8_linear.patch_base(
            transformer, base)
        row = {"layers": count}
        with torch.no_grad():
            for step, (kwargs, ref) in recorded.items():
                out = transformer(**kwargs)[0]
                row[f"step{step}"] = rms_ratio(out, ref)
        result["rms_ratio"][base] = row
        print(base, row, flush=True)
        del transformer
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
