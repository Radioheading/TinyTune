"""E6a (#8): denoising loss of trained LoRAs on a fixed batch.

Every LoRA is evaluated with the same base forward (bf16 by default, or a
quantized base of ``int8_linear.BASES``)
on the same (image, timestep, noise) triples, so differences between arms
measure the LoRA itself and not the forward quantization it was trained with.
The loss is the trainer's: flow matching on BN-normalized, patchified VAE
latents (``mode()``), target ``noise - x0``, weighting 1, instance prompt
``a photo of sks <class>``. Images are the subject's training images,
center-cropped to the resolution; timesteps are a fixed uniform grid of the
trainer's sampling (``sigmas[int(u * 1000)]``, ``u = (i + 0.5) / n``).

  python benchmark/heldout_loss.py --subjects dog:dog can:can \
      --arms none w8a8g8 --seeds 0 1 2 --out e6a.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torchvision.transforms.functional as TF
from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
from PIL import Image, ImageOps

from emulation import int8_linear

ROOT = os.path.expanduser("~/inkling_dm")


def load_latents(pipe, image_dir, resolution):
    """Normalized, patchified latents of the center-cropped images."""
    pixels = []
    for name in sorted(os.listdir(image_dir)):
        image = ImageOps.exif_transpose(
            Image.open(os.path.join(image_dir, name))).convert("RGB")
        scale = resolution / min(image.size)
        image = TF.resize(
            image, [round(image.height * scale),
                    round(image.width * scale)],
            interpolation=TF.InterpolationMode.BILINEAR)
        image = TF.center_crop(image, [resolution, resolution])
        pixels.append(TF.normalize(TF.to_tensor(image), [0.5], [0.5]))
    vae = pipe.vae
    with torch.no_grad():
        latents = vae.encode(torch.stack(pixels).to(
            "cuda", vae.dtype)).latent_dist.mode()
    latents = Flux2KleinPipeline._patchify_latents(latents)  # pylint: disable=protected-access
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(
        vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    return (latents - mean) / std


def sigma_grid(model, n):
    """Trainer timesteps and sigmas at u = (i + 0.5) / n."""
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(
        model, subfolder="scheduler")
    idx = ((np.arange(n) + 0.5) / n *
           sched.config.num_train_timesteps).astype(int)
    return sched.timesteps[idx].float(), sched.sigmas[idx].float()


@torch.no_grad()
def losses(transformer, x0, noise, text, schedule):
    """Per-sample loss, shape [image, timestep, noise draw]."""
    prompt_embeds, text_ids = text
    timesteps, sigmas = schedule
    n_img, n_draw = x0.shape[0], noise.shape[1]
    ids = Flux2KleinPipeline._prepare_latent_ids(x0[:1]).to("cuda")  # pylint: disable=protected-access
    out = torch.empty(n_img, len(sigmas), n_draw)
    for i in range(n_img):
        for j, (t, s) in enumerate(zip(timesteps, sigmas)):
            x = x0[i:i + 1].expand(n_draw, -1, -1, -1)
            eps = noise[i, :, j]
            noisy = (1 - s) * x + s * eps
            pred = transformer(
                hidden_states=Flux2KleinPipeline._pack_latents(noisy),  # pylint: disable=protected-access
                timestep=(t / 1000).expand(n_draw).to("cuda"),
                guidance=None,
                encoder_hidden_states=prompt_embeds.expand(n_draw, -1, -1),
                txt_ids=text_ids.expand(n_draw, -1, -1),
                img_ids=ids.expand(n_draw, -1, -1),
                return_dict=False)[0]
            pred = Flux2KleinPipeline._unpack_latents_with_ids(  # pylint: disable=protected-access
                pred, ids.expand(n_draw, -1, -1))
            err = (pred.float() - (eps - x).float())**2
            out[i, j] = err.reshape(n_draw, -1).mean(1).cpu()
    return out


def evaluate_subject(args, subject, class_name):
    """Loss arrays of the base and every LoRA run of one subject."""
    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    runs = {"base": None}
    for arm in args.arms:
        for seed in args.seeds:
            path = os.path.join(args.runs_root, subject, f"{arm}_s{seed}",
                                "pytorch_lora_weights.safetensors")
            assert os.path.exists(path), f"missing {path}"
            runs[f"{arm}_s{seed}"] = path
            pipe.load_lora_weights(path, adapter_name=f"{arm}_s{seed}")
    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=f"a photo of sks {class_name}",
        max_sequence_length=512,
        text_encoder_out_layers=(10, 20, 30))
    x0 = load_latents(pipe, os.path.join(args.data_root, subject),
                      args.resolution)
    timesteps, sigmas = sigma_grid(args.model, args.n_sigma)
    gen = torch.Generator("cuda").manual_seed(args.noise_seed)
    # [image, draw, timestep, C, H, W]; shared by every run of the subject.
    noise = torch.randn((x0.shape[0], args.n_draw, args.n_sigma) + x0.shape[1:],
                        generator=gen,
                        device="cuda",
                        dtype=x0.dtype)
    if args.forward != "bf16":
        int8_linear.patch_arm(pipe.transformer, int8_linear.BASES[args.forward])
    result = {}
    for name in runs:
        if name == "base":
            pipe.transformer.disable_lora()
        else:
            pipe.transformer.enable_lora()
            pipe.transformer.set_adapters([name])
        result[name] = losses(pipe.transformer, x0, noise,
                              (prompt_embeds, text_ids), (timesteps, sigmas))
    del pipe
    torch.cuda.empty_cache()
    return result, sigmas


def summarize(result, arms, seeds):
    """Mean loss per run and paired differences to the none arm."""
    summary = {name: float(v.mean()) for name, v in result.items()}
    diffs = {}
    for arm in arms:
        if arm == "none":
            continue
        for seed in seeds:
            d = result[f"{arm}_s{seed}"] - result[f"none_s{seed}"]
            # Standard error over images (draws and timesteps are paired).
            per_image = d.mean(dim=(1, 2))
            diffs[f"{arm}_s{seed}"] = {
                "mean": float(d.mean()),
                "se_images": float(per_image.std() / len(per_image)**0.5),
            }
    return summary, diffs


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects",
                        nargs="+",
                        required=True,
                        help="subject:class")
    parser.add_argument("--arms",
                        nargs="+",
                        default=["none", "w8a8g8", "w8a8g8_sr"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--forward",
                        choices=["bf16", *int8_linear.BASES],
                        default="bf16")
    parser.add_argument("--n_sigma", type=int, default=16)
    parser.add_argument("--n_draw", type=int, default=2)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--model",
                        default=f"{ROOT}/models/flux2/FLUX.2-klein-base-4B")
    parser.add_argument("--runs_root", default=f"{ROOT}/out/tinytune/gate1")
    parser.add_argument("--data_root",
                        default=f"{ROOT}/data/dreambooth/dataset")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = {"config": vars(args), "subjects": {}}
    for item in args.subjects:
        subject, class_name = item.split(":")
        result, sigmas = evaluate_subject(args, subject, class_name)
        summary, diffs = summarize(result, args.arms, args.seeds)
        report["subjects"][subject] = {
            "mean_loss": summary,
            "diff_to_none": diffs,
            "sigmas": sigmas.tolist(),
            "loss_by_sigma": {
                k: v.mean(dim=(0, 2)).tolist() for k, v in result.items()
            },
            "loss_by_image": {
                k: v.mean(dim=(1, 2)).tolist() for k, v in result.items()
            },
        }
        print(subject, json.dumps(diffs), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
