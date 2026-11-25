"""Next forward tier (b), #10 PI2 01:29: per-layer W8A8 error with a bf16
low-rank branch (SVDQuant style), with and without SmoothQuant.

For every base linear with SmoothQuant vector ``s`` (``alpha = 0``: s = 1),
``W s = L1 L2 + R`` with ``L1 L2`` the rank-r truncated SVD; the layer
computes ``x (L2 / s)^T L1^T`` with bf16 factors (fp32 accumulation) plus
the W8A8 GEMM of ``x / s`` and ``R``. Rank 0 is the plain (SmoothQuant) W8A8
of E7. Variants ``w`` / ``a`` quantize only the weight / only the activation
(fp32 for the other operand), to split the rank-0 error into its two sources.

Method as E7 step 1 (``benchmark/smoothquant_layers.py``): calibration from
its saved per-channel max |x| (can), evaluation on the disjoint batch (can 6
images + dog 2 images x 4 shifted timesteps, noise seed 1); each layer sees
clean bf16 inputs; error ``||y_q - y|| / ||y||`` against the fp32 product of
the bf16 operands, no bias.

  python benchmark/lowrank_layers.py --calib results/sq/calib_can.pt \
      --out lowrank_layers.json
"""
import argparse
import collections
import json
import os

import numpy as np
import torch
from diffusers import Flux2KleinPipeline

from benchmark.smoothquant_layers import batches, denoise, layer_kind
from emulation import int8_linear, smoothquant

ROOT = os.path.expanduser("~/inkling_dm")
# Layer types with the largest W8A8 error (E7 step 1); int8_linear.KEEP_BF16.
WORST_KINDS = ("double/ff.linear_out", "double/ff_context.linear_out",
               "single/attn.to_out")


class Variant(collections.namedtuple("Variant", "alpha rank mode")):
    """alpha: SmoothQuant; rank: bf16 branch; mode: 'wa', 'w' or 'a'."""

    @property
    def name(self):
        return f"a{self.alpha}_r{self.rank}_{self.mode}"


def default_variants(ranks):
    """W / A split at rank 0, then every rank with and without SQ 0.5."""
    variants = [Variant(a, 0, m) for a in (0.0, 0.5) for m in ("wa", "w", "a")]
    return variants + [Variant(a, r, "wa") for a in (0.0, 0.5) for r in ranks]


def decompose(weight, s, ranks):
    """{rank: (int8 R codes, R scales, L1 bf16, L2 / s bf16)} of ``W s``."""
    ws = weight.float() * s[None]
    parts = {}
    if 0 in ranks:
        parts[0] = (*int8_linear.quantize_rows(ws), None, None)
    low = [r for r in ranks if r > 0]
    if low:
        u, sv, vh = torch.linalg.svd(ws, full_matrices=False)
        for r in low:
            l1, l2 = u[:, :r] * sv[:r], vh[:r]
            parts[r] = (*int8_linear.quantize_rows(ws - l1 @ l2), l1.bfloat16(),
                        (l2 / s[None]).bfloat16())
    return parts


class LowRankMeter:
    """Accumulates ||y_q - y||^2 and ||y||^2 per (layer, variant)."""

    def __init__(self, linears, scales, variants):
        self.variants = variants
        self.scales = scales  # {alpha: {name: s}}
        self.parts = {}  # {alpha: {name: {rank: decompose(...)}}}
        for alpha in {v.alpha for v in variants}:
            ranks = sorted({v.rank for v in variants if v.alpha == alpha})
            self.parts[alpha] = {
                n: decompose(m.weight.detach(), scales[alpha][n], ranks)
                for n, m in linears.items()
            }
        self.err = collections.defaultdict(float)
        self.ref = collections.defaultdict(float)
        self.handles = [
            m.register_forward_pre_hook(self._hook(n, m))
            for n, m in linears.items()
        ]

    def _output(self, v, name, linear, x):
        """Layer output of variant ``v`` in fp32."""
        s = self.scales[v.alpha][name]
        w_q, s_w, l1, l2 = self.parts[v.alpha][name][v.rank]
        xs = x.float() / s
        if v.mode == "w":
            return (xs @ w_q.float().t()) * s_w[None]
        if v.mode == "a":
            x_q, s_x = int8_linear.quantize_rows(xs)
            ws = linear.weight.detach().float() * s[None]
            return (x_q.float() * s_x[:, None]) @ ws.t()
        x_q, s_x = int8_linear.quantize_rows(xs)
        y = torch._int_mm(x_q, w_q.t()).float() * (s_x[:, None] * s_w[None])  # pylint: disable=protected-access
        if l1 is not None:
            y = y + (x.float() @ l2.float().t()) @ l1.float().t()
        return y

    def _hook(self, name, linear):

        def measure(_, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            y = x.float() @ linear.weight.detach().float().t()
            self.ref[name] += float(y.square().sum())
            for v in self.variants:
                y_q = self._output(v, name, linear, x)
                self.err[name, v.name] += float((y_q - y).square().sum())

        return measure

    def remove(self):
        for h in self.handles:
            h.remove()


def summarize(rel):
    """Medians over all layers, the worst kinds together and per kind."""
    by_kind = collections.defaultdict(list)
    for n, e in rel.items():
        by_kind[layer_kind(n)].append(e)
    worst = [e for k in WORST_KINDS for e in by_kind[k]]
    return {
        "median_all": float(np.median(list(rel.values()))),
        "median_worst_kinds": float(np.median(worst)),
        "max_worst_kinds": float(np.max(worst)),
        "median_by_kind": {
            k: float(np.median(v)) for k, v in sorted(by_kind.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib",
                        required=True,
                        help="calib_*.pt of benchmark/smoothquant_layers.py")
    parser.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--eval", nargs="+", default=["can:can", "dog:dog"])
    parser.add_argument("--eval_images", type=int, nargs="+", default=[6, 2])
    parser.add_argument("--eval_sigma", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--model",
                        default=f"{ROOT}/models/flux2/FLUX.2-klein-base-4B")
    parser.add_argument("--data_root",
                        default=f"{ROOT}/data/dreambooth/dataset")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    linears = smoothquant.base_linears(pipe.transformer)
    amax_x = {n: v.cuda() for n, v in torch.load(args.calib)["amax_x"].items()}
    variants = default_variants(args.ranks)
    scales = {
        a: smoothquant.smooth_scales(linears, amax_x, a)
        for a in {v.alpha for v in variants}
    }
    meter = LowRankMeter(linears, scales, variants)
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
        v.name: {
            n: (meter.err[n, v.name] / meter.ref[n])**0.5 for n in linears
        } for v in variants
    }
    summary = {name: summarize(r) for name, r in rel.items()}
    for name, s in summary.items():
        print(name,
              round(s["median_all"], 5),
              round(s["median_worst_kinds"], 5),
              flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "eval_samples": n_eval,
                "summary": summary,
                "rel_err": rel,
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
