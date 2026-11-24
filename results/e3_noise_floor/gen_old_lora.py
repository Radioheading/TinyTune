"""E3 noise-floor image generation for the old DM2 dog LoRAs (one-off, lives outside the repo because it imports the
old STE fake-quant fq.py). Usage: gen.py --lora DIR|none --infer none|w8a8 --out DIR [--seeds 0,1,2,3]."""
import argparse
import os
import sys

import torch

HOME = os.path.expanduser('~/inkling_dm')
sys.path.insert(0, f'{HOME}/code/DM2/ft')
sys.path.insert(0, f'{HOME}/tinytune_h2')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lora', required=True)
    ap.add_argument('--infer', default='none')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', default='0,1,2,3')
    ap.add_argument('--steps', type=int, default=28)
    ap.add_argument('--guidance', type=float, default=4.0)
    a = ap.parse_args()
    from diffusers import Flux2KleinPipeline  # pylint: disable=import-outside-toplevel
    from fq import apply_fq  # pylint: disable=import-outside-toplevel
    from examples.dreambooth.prompts import subject_prompts  # pylint: disable=import-outside-toplevel
    os.makedirs(a.out, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(',')]
    pipe = Flux2KleinPipeline.from_pretrained(f'{HOME}/models/flux2/FLUX.2-klein-base-4B',
                                              torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    if a.lora != 'none':
        pipe.load_lora_weights(f'{a.lora}/pytorch_lora_weights.safetensors')
    os.environ['FQ_CALIB'] = '0'
    apply_fq(pipe.transformer, a.infer)
    pipe.transformer.eval()
    for i, p in enumerate(subject_prompts('dog')):
        todo = [s for s in seeds if not os.path.exists(f'{a.out}/p{i:02d}_s{s}.png')]
        if not todo:
            continue
        gens = [torch.Generator('cuda').manual_seed(s) for s in todo]
        ims = pipe(prompt=p, height=512, width=512, num_inference_steps=a.steps, guidance_scale=a.guidance,
                   num_images_per_prompt=len(todo), generator=gens).images
        for s, im in zip(todo, ims):
            im.save(f'{a.out}/p{i:02d}_s{s}.png')


if __name__ == '__main__':
    main()
