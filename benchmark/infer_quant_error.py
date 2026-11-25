"""One-step error of int8 inference variants against mflux bf16 (#18).

Every variant is O of ``bench_infer.py`` (all fusions, bf16 attention) with
a different choice of int8 block linears:
  O           every block linear int8 (W8A8, per-token activations),
  only:<t>    only the linears of type ``t`` int8 (sensitivity per type),
  keep30      ``lora.KEEP_BF16`` (30 linears) left bf16,
  sq<a>:<c>   SmoothQuant with alpha ``a``; calibration ``c`` is ``can``
              (#10, DreamBooth training images) or ``infer`` (this run),
  keep30+sq…  both.
The reference is A (stock mflux bf16). For the steps in ``--steps`` the
latents are A's own trajectory (not compiled, same scheduler as mflux), and
each variant is run on the same latents: RMS(out - A) / RMS(A) of the
conditional prediction (no CFG) and of the CFG prediction
``uncond + g * (cond - uncond)``.

The ``infer`` calibration records per-input-channel max |x| of every block
linear on A's trajectories (all steps, cond and uncond) of
``--calib-prompts`` with seed ``--calib-seed``, which differ from the
evaluated prompt and seed.

Example: python benchmark/infer_quant_error.py --out quant_error.json
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2.latent_creator.flux2_latent_creator import (
    Flux2LatentCreator,)
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mlx import nn
from mlx.utils import tree_map_with_path

from tinytune import lora
from tinytune import smooth

LINEAR_TYPES = [
    (lora.BLOCK_ROOTS[0], path) for path, _ in lora.DOUBLE_LINEARS
] + [(lora.BLOCK_ROOTS[1], path) for path, _ in lora.SINGLE_LINEARS]


class _AmaxRecorder(nn.Module):
    """Stock linear that keeps the running per-channel max |x| of its input."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.amax = None

    def __call__(self, x):
        amax = mx.max(mx.abs(x.reshape(-1, x.shape[-1]).astype(mx.float32)),
                      axis=0)
        self.amax = amax if self.amax is None else mx.maximum(self.amax, amax)
        return self.linear(x)


class Model:
    """mflux bf16 klein with block linears swapped per variant."""

    def __init__(self, size, steps, guidance):
        self.flux = Flux2Klein(model_config=ModelConfig.flux2_klein_base_4b())
        self.transformer = self.flux.transformer
        self.blocks = [(root, i, b)
                       for root in lora.BLOCK_ROOTS
                       for i, b in enumerate(getattr(self.transformer, root))]
        self.stock = [b.leaf_modules() for _, _, b in self.blocks]
        self.size, self.steps, self.guidance = size, steps, guidance
        self.table = lora.base_linear_table(
            len(self.transformer.transformer_blocks),
            len(self.transformer.single_transformer_blocks))
        mx.eval(self.flux.parameters())

    def config(self):
        """mflux generation config of this run."""
        return Config(model_config=self.flux.model_config,
                      num_inference_steps=self.steps,
                      height=self.size,
                      width=self.size,
                      guidance=self.guidance)

    def set_stock(self, ours):
        """Stock linears; O's fusions and bf16 attention if ``ours``."""
        for (_, _, block), tree in zip(self.blocks, self.stock):
            block.update_modules(tree)
        mx.clear_cache()
        lora.set_fused_single_attention(self.transformer,
                                        "unpack" if ours else None)
        lora.set_fused_double_blocks(self.transformer, ours)
        lora.set_fused_norm_mod(self.transformer, ours)
        lora.set_bf16_attention(self.transformer, ours)

    def predict(self, text, latents, latent_ids, timestep):
        """(cond, cfg) noise predictions, not compiled."""
        pe, ti, npe, nti = text

        def call(embeds, ids):
            return self.transformer(hidden_states=latents,
                                    encoder_hidden_states=embeds,
                                    timestep=timestep,
                                    img_ids=latent_ids,
                                    txt_ids=ids,
                                    guidance=None)

        cond, uncond = call(pe, ti), call(npe, nti)
        return cond, uncond + self.guidance * (cond - uncond)

    def encode(self, prompt):
        """Prompt and negative prompt embeddings as mflux encodes them."""
        return self.flux._encode_prompt_pair(  # pylint: disable=protected-access
            prompt=prompt,
            negative_prompt=" ",
            guidance=self.guidance)

    def trajectory(self, prompt, seed, also_eval=None):
        """Text and A's latents before every step: [(latents, ids, t)].

        ``also_eval`` (a callable returning arrays) is evaluated with the
        latents every step, so recorded statistics do not hold activations.
        """
        config = self.config()
        text = self.encode(prompt)
        latents, latent_ids, _, _ = (Flux2LatentCreator.prepare_packed_latents(
            seed=seed, height=self.size, width=self.size, batch_size=1))
        points = []
        for t in config.time_steps:
            timestep = config.scheduler.timesteps[t]
            points.append((latents, latent_ids, timestep))
            _, noise = self.predict(text, latents, latent_ids, timestep)
            latents = config.scheduler.step(noise=noise,
                                            timestep=t,
                                            latents=latents,
                                            sigmas=config.scheduler.sigmas)
            mx.eval(latents, *(also_eval() if also_eval else []))
        return text, points

    def calibrate(self, prompts, seed):
        """{diffusers name: max |x_j|} over A's trajectories of ``prompts``."""
        recorders = {}

        def wrap(root, i, path, module):
            if not isinstance(module, nn.Linear):
                return module
            key = (root, i, path)
            if key not in self.table:
                return module
            recorders[self.table[key][1]] = _AmaxRecorder(module)
            return recorders[self.table[key][1]]

        self.set_stock(False)
        for root, i, block in self.blocks:
            block.update_modules(
                tree_map_with_path(lambda p, m, r=root, i=i: wrap(r, i, p, m),
                                   block.leaf_modules(),
                                   is_leaf=lambda m: isinstance(m, nn.Module)))
        assert len(recorders) == len(self.table), len(recorders)
        for prompt in prompts:
            self.trajectory(prompt, seed,
                            lambda: [r.amax for r in recorders.values()])
        self.set_stock(False)
        return {n: np.array(r.amax) for n, r in recorders.items()}


def variants(calibrations, alphas):
    """{name: ``convert_base_linears`` keywords or None for O}."""
    table = {"O": {}}
    for root, path in LINEAR_TYPES:
        table[
            f"only:{'double' if root == lora.BLOCK_ROOTS[0] else 'single'}.{path}"] = {
                "select": lambda r, p, want=(root, path): (r, p) == want
            }
    table["keep30"] = {"keep": lora.KEEP_BF16}
    for calib in calibrations:
        for alpha in alphas:
            table[f"sq{alpha}:{calib}"] = {"smooth": (calib, alpha)}
            table[f"keep30+sq{alpha}:{calib}"] = {
                "smooth": (calib, alpha),
                "keep": lora.KEEP_BF16
            }
    return table


def rms_ratio(out, ref):
    """RMS(out - ref) / RMS(ref) in fp32."""
    out, ref = (np.array(a.astype(mx.float32)) for a in (out, ref))
    return float(np.sqrt(((out - ref)**2).mean() / (ref**2).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-steps", type=int, nargs="+", default=[0, 14])
    parser.add_argument("--calib-prompts",
                        type=Path,
                        default=Path("benchmark/infer_prompts.txt"),
                        help="one prompt per line; --prompt is skipped")
    parser.add_argument("--calib-count", type=int, default=3)
    parser.add_argument("--calib-seed", type=int, default=1)
    parser.add_argument("--can-calib",
                        default="results/sq/calib_can.safetensors")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.8])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model = Model(args.size, args.steps, args.guidance)
    prompts = [
        line.strip()
        for line in args.calib_prompts.read_text(encoding="utf-8").splitlines()
        if line.strip() and line.strip() != args.prompt
    ][:args.calib_count]
    amax_x = {
        "infer": model.calibrate(prompts, args.calib_seed),
        "can": smooth.load_calibration(args.can_calib),
    }
    amax_w = lora.base_linear_weight_amax(model.transformer)

    model.set_stock(False)
    text, points = model.trajectory(args.prompt, args.seed)
    points = [points[s] for s in args.eval_steps]
    refs = [model.predict(text, *p) for p in points]
    mx.eval(refs)

    results = {}
    for name, kwargs in variants(list(amax_x), args.alphas).items():
        model.set_stock(True)
        kwargs = dict(kwargs)
        if "smooth" in kwargs:
            calib, alpha = kwargs["smooth"]
            kwargs["smooth"] = smooth.smooth_scales_from_amax(
                amax_w, amax_x[calib], alpha)
        count = lora.convert_base_linears(model.transformer, "int8", **kwargs)
        row = {"int8_linears": count}
        for step, point, (ref_cond, ref_cfg) in zip(args.eval_steps, points,
                                                    refs):
            cond, cfg = model.predict(text, *point)
            row[f"cond@{step}"] = rms_ratio(cond, ref_cond)
            row[f"cfg@{step}"] = rms_ratio(cfg, ref_cfg)
        results[name] = row
        print(f"{name:24s} {row}", flush=True)
    model.set_stock(True)
    results["fusions_only"] = {
        f"{kind}@{step}": rms_ratio(out, ref)
        for step, point, refs_step in zip(args.eval_steps, points, refs)
        for kind, out, ref in zip((
            "cond", "cfg"), model.predict(text, *point), refs_step)
    }
    print(f"fusions_only {results['fusions_only']}", flush=True)
    args.out.write_text(json.dumps(
        {
            "args": {
                k: str(v) for k, v in vars(args).items()
            },
            "calib_prompts": prompts,
            "results": results,
        },
        indent=1),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
