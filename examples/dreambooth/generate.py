"""Generate images from FLUX.2-klein-base-4B with an optional DreamBooth LoRA.

Writes ``p{prompt:02d}_s{seed}.png`` for every prompt and seed, and
``grid.jpg`` (one row per seed, one column per prompt) to ``--out``. The base
transformer runs in bf16 or with W8A8 base linears (the forward numerics of
``emulation/int8_linear.py``; the LoRA branch stays bf16).
"""
import argparse
import os

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from emulation import int8_linear
from tinytune import quant


def parse_args():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",
                        default=os.path.expanduser(
                            "~/inkling_dm/models/flux2/FLUX.2-klein-base-4B"))
    parser.add_argument("--lora", help="pytorch_lora_weights.safetensors")
    parser.add_argument("--base", choices=["bf16", "w8a8"], default="bf16")
    parser.add_argument("--prompts",
                        required=True,
                        help="text file, one prompt per line")
    parser.add_argument("--seeds", default="0,1", help="comma separated")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def load_pipeline(model, lora, base):
    """The klein pipeline on CUDA with LoRA loaded and the base quantized."""
    pipe = Flux2KleinPipeline.from_pretrained(model,
                                              dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if lora:
        pipe.load_lora_weights(lora)
    if base == "w8a8":
        # Inference has no backward, so only the W8A8 part of W8A8G8 acts.
        int8_linear.patch_base_linears(pipe.transformer, quant.W8A8G8)
    return pipe


def save_grid(images, rows, path):
    """Tile equally sized images row-major into one picture."""
    cols = len(images) // rows
    w, h = images[0].size
    grid = Image.new("RGB", (w * cols, h * rows))
    for i, im in enumerate(images):
        grid.paste(im, ((i % cols) * w, (i // cols) * h))
    grid.save(path, quality=90)


def main():
    args = parse_args()
    with open(args.prompts, encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(args.out, exist_ok=True)
    pipe = load_pipeline(args.model, args.lora, args.base)
    images = []
    for seed in seeds:
        for i, prompt in enumerate(prompts):
            image = pipe(
                prompt=prompt,
                height=args.resolution,
                width=args.resolution,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=torch.Generator("cuda").manual_seed(seed),
            ).images[0]
            image.save(os.path.join(args.out, f"p{i:02d}_s{seed}.png"))
            images.append(image)
    save_grid(images, len(seeds), os.path.join(args.out, "grid.jpg"))


if __name__ == "__main__":
    main()
