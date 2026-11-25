"""E7 step 1 (#10): per-layer W8A8 forward error with SmoothQuant.

Calibrates per-channel max |x| of every base linear on the frozen bf16
klein (the subject's training images x uniform timesteps x fixed noise),
then on a disjoint evaluation batch reports, per layer and alpha, the
relative error ||y_q - y|| / ||y|| of the W8A8 GEMM (no bias) against the
fp32 product of the same bf16 operands. Each layer sees clean bf16 inputs, so
errors do not compound across layers.

  python benchmark/smoothquant_layers.py --out sq_layers.json \
      --calib_out calib_can.pt
"""
import argparse
import collections
import json
import os

import numpy as np
import torch
from diffusers import Flux2KleinPipeline

from benchmark.heldout_loss import load_latents, sigma_grid
from emulation import int8_linear, smoothquant

ROOT = os.path.expanduser("~/inkling_dm")


def denoise(pipe, batch):
    """One transformer forward on (x0, eps, t, sigma, text)."""
    x0, eps, t, sigma, (prompt_embeds, text_ids) = batch
    ids = Flux2KleinPipeline._prepare_latent_ids(x0).to("cuda")  # pylint: disable=protected-access
    noisy = (1 - sigma) * x0 + sigma * eps
    pipe.transformer(
        hidden_states=Flux2KleinPipeline._pack_latents(noisy),  # pylint: disable=protected-access
        timestep=(t / 1000).reshape(1).to("cuda"),
        guidance=None,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=ids,
        return_dict=False)


def batches(pipe,
            args,
            subject,
            class_name,
            *,
            n_sigma,
            noise_seed,
            offset,
            n_images=None):
    """(x0, eps, t, sigma, text) for images x a timestep grid."""
    text = pipe.encode_prompt(prompt=f"a photo of sks {class_name}",
                              max_sequence_length=512,
                              text_encoder_out_layers=(10, 20, 30))
    x0 = load_latents(pipe, os.path.join(args.data_root, subject),
                      args.resolution)[:n_images]
    timesteps, sigmas = sigma_grid(args.model, n_sigma)
    if offset:
        # Shift the grid by half a cell so evaluation timesteps differ.
        timesteps, sigmas = sigma_grid(args.model, 2 * n_sigma)
        timesteps, sigmas = timesteps[::2], sigmas[::2]
    gen = torch.Generator("cuda").manual_seed(noise_seed)
    for i in range(x0.shape[0]):
        for t, s in zip(timesteps, sigmas):
            eps = torch.randn(x0[i:i + 1].shape,
                              generator=gen,
                              device="cuda",
                              dtype=x0.dtype)
            yield x0[i:i + 1], eps, t, s.to("cuda", x0.dtype), text


class ErrorMeter:
    """Accumulates ||y_q - y||^2 and ||y||^2 per (layer, alpha)."""

    def __init__(self, linears, quantized):
        self.quantized = quantized  # {alpha: {name: (s, w_q, s_w)}}
        self.err = collections.defaultdict(float)
        self.ref = collections.defaultdict(float)
        self.handles = [
            m.register_forward_pre_hook(self._hook(name, m))
            for name, m in linears.items()
        ]

    def _hook(self, name, linear):

        def measure(_, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            y = x.float() @ linear.weight.detach().float().T
            self.ref[name] += float(y.square().sum())
            for alpha, layers in self.quantized.items():
                s, w_q, s_w = layers[name]
                x_q, s_x = int8_linear.quantize_rows(x.float() / s)
                y_q = torch._int_mm(x_q, w_q.t()).float() * (  # pylint: disable=protected-access
                    s_x[:, None] * s_w[None])
                self.err[name, alpha] += float((y_q - y).square().sum())

        return measure

    def remove(self):
        for h in self.handles:
            h.remove()


def layer_kind(name):
    """Layer type without the block index, e.g. 'single/attn.to_out'."""
    prefix, _, rest = name.partition(".")
    block = "double" if prefix == "transformer_blocks" else "single"
    layer = rest.partition(".")[2]
    return f"{block}/{layer}"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", default="can:can")
    parser.add_argument("--eval", nargs="+", default=["can:can", "dog:dog"])
    parser.add_argument("--eval_images", type=int, nargs="+", default=[6, 2])
    parser.add_argument("--alphas",
                        type=float,
                        nargs="+",
                        default=[0, 0.5, 0.7, 0.85])
    parser.add_argument("--n_sigma", type=int, default=8)
    parser.add_argument("--eval_sigma", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--model",
                        default=f"{ROOT}/models/flux2/FLUX.2-klein-base-4B")
    parser.add_argument("--data_root",
                        default=f"{ROOT}/data/dreambooth/dataset")
    parser.add_argument("--calib_out", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    linears = smoothquant.base_linears(pipe.transformer)
    subject, class_name = args.calib.split(":")
    recorder = smoothquant.InputAbsMax(linears)
    n_calib = 0
    with torch.no_grad():
        for batch in batches(pipe,
                             args,
                             subject,
                             class_name,
                             n_sigma=args.n_sigma,
                             noise_seed=0,
                             offset=False):
            denoise(pipe, batch)
            n_calib += 1
    recorder.remove()
    amax_x = dict(recorder.amax)
    torch.save({
        "amax_x": amax_x,
        "samples": n_calib,
        "calib": args.calib
    }, args.calib_out)

    quantized, s_range = {}, {}
    for alpha in args.alphas:
        scales = smoothquant.smooth_scales(linears, amax_x, alpha)
        quantized[alpha] = {}
        for name, m in linears.items():
            s = scales[name]
            w_q, s_w = int8_linear.quantize_rows(m.weight.detach().float() *
                                                 s[None])
            quantized[alpha][name] = (s, w_q, s_w)
        s_range[alpha] = {
            n: [float(s.min()), float(s.max())] for n, s in scales.items()
        }

    meter = ErrorMeter(linears, quantized)
    n_eval = 0
    with torch.no_grad():
        for item, n_images in zip(args.eval, args.eval_images):
            subject, class_name = item.split(":")
            for batch in batches(pipe,
                                 args,
                                 subject,
                                 class_name,
                                 n_sigma=args.eval_sigma,
                                 noise_seed=1,
                                 offset=True,
                                 n_images=n_images):
                denoise(pipe, batch)
                n_eval += 1
    meter.remove()

    rel = {
        alpha: {
            n: (meter.err[n, alpha] / meter.ref[n])**0.5 for n in linears
        } for alpha in args.alphas
    }
    summary = {}
    for alpha in args.alphas:
        errs = np.array(list(rel[alpha].values()))
        worst = sorted(rel[alpha].items(), key=lambda kv: -kv[1])[:10]
        by_kind = collections.defaultdict(list)
        for n, e in rel[alpha].items():
            by_kind[layer_kind(n)].append(e)
        summary[str(alpha)] = {
            "median": float(np.median(errs)),
            "mean": float(errs.mean()),
            "max": float(errs.max()),
            "worst10": worst,
            "median_by_kind": {
                k: float(np.median(v)) for k, v in sorted(by_kind.items())
            },
            "s_min": float(min(v[0] for v in s_range[alpha].values())),
            "s_max": float(max(v[1] for v in s_range[alpha].values())),
        }
        print(alpha,
              json.dumps({
                  k: summary[str(alpha)][k] for k in ("median", "mean", "max")
              }),
              flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "calib_samples": n_calib,
                "eval_samples": n_eval,
                "summary": summary,
                "rel_err": {
                    str(a): rel[a] for a in args.alphas
                },
                "s_range": {
                    str(a): s_range[a] for a in args.alphas
                },
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
