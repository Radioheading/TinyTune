"""Steady-state text-to-image time of klein-base-4B in mflux, three arms (#18).

Arms share one process:
  A: mflux bf16 as shipped,
  Q: mflux 8-bit (``Flux2Klein(quantize=8)``, a second model instance),
  O: A's model with every block linear as ``tinytune.lora.Int8BaseLinear``
     (int8 forward GEMM), every elementwise fusion (single-stream projection
     read in place, double-block norm + RoPE and SwiGLU, LayerNorm +
     modulation, gated residual) and bf16 attention. No LoRA.
  P: O with the linears matching ``--p-keep`` left bf16 and SmoothQuant
     (``--p-smooth-calib``, ``--p-smooth-alpha``) on the int8 ones; the
     default keeps the last single block, whose error reaches ``norm_out``
     unmixed (#18, ``benchmark/infer_quant_error.py``).
A, O and P swap the blocks' leaf-module trees and attention classes in place.

Each phase of ``--pattern`` (e.g. ``AQOOQA``) first generates untimed for
``--heat`` seconds (at least one image, of ``--heat-steps`` steps when
given), then times ``--images`` images: wall clock of
``generate_image`` (prompt encoding, which mflux caches after the first
call, 28 denoising steps with CFG, VAE decode), the end of every denoising
step (an in-loop callback evaluates the latents, as mflux does right after),
the decode after the loop and the VAE decode in it. ``--fresh-prompts``
gives every timed image a new prompt so its encoding is timed too. Wall
stamps go to the JSON so a gpustat recording can be cut per phase.

``--gallery`` saves every prompt x seed for each arm
(``benchmark/score_infer_clip.py`` scores them); ``--gallery-first`` /
``--gallery-count`` take a slice of the prompt file (prompt numbers stay
those of the whole file) and ``--arm-dirs`` writes
``<arm dir>/p{idx:02d}_s{seed}.png`` with the arm names of
``benchmark/infer_quality.py`` (``ARM_DIRS``). ``--check`` instead runs
one CFG denoising step from the same latents for each arm and reports
O - A and Q - A (max abs, max abs / max |A|, RMS / RMS of A), then saves
one image per arm with the same prompt and seed.

``--reference IMAGE`` switches every arm to klein-base-4B edit mode
(``Flux2KleinEdit``: the reference is VAE-encoded at its own size, at most
1024^2 and cut to multiples of 16, and its tokens are concatenated to the
image tokens at every step; klein-base has no reference KV cache). The
scheduler is always passed explicitly (``--scheduler``).

``--model distilled`` loads the 4-step distilled FLUX.2-klein-4B instead of
klein-base-4B (same architecture; run it with ``--steps 4 --guidance 1``,
where mflux skips CFG). ``--dump-latents DIR`` saves, for every VAE decode,
the unpacked latent (``latent_<n>.npy``, the decoder input) and the decoded
image (``image_<n>.npy``) in fp32: the reference of
``benchmark/coreml_vae.py``. The saving lands inside the timed decode, so do
not time with it.

``--handoff DIR`` hands the VAE decode of every timed image to another
process (``benchmark/coreml_vae.py serve``): the unpacked latent goes to
``DIR/latent_<n>.npy`` (written whole by a rename) and the image becomes
zeros, so the next image starts while the other process decodes; with
``--handoff-wait`` the decode waits for ``DIR/done_<n>`` instead (serial
decode elsewhere). Phases record ``wall_start`` / ``wall_end`` (epoch
seconds) to match that process's stamps.

Example: python benchmark/bench_infer.py --pattern AQOOQA --out infer.json
"""
import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2.latent_creator.flux2_latent_creator import (
    Flux2LatentCreator,)
from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

from tinytune import lora
from tinytune import smooth

# mflux configs of ``--model``.
MODELS = {
    "base": ModelConfig.flux2_klein_base_4b,
    "distilled": ModelConfig.flux2_klein_4b,
}

# Directory names of the arms in ``benchmark/infer_quality.py`` (#18).
ARM_DIRS = {"A": "bf16", "Q": "w8", "O": "w8a8", "P": "w8a8_p"}


class _StepClock:
    """mflux in-loop callback: wall time at the end of every step; also
    times the VAE decode (``time_vae``) and, given ``dump_dir``, saves its
    input latent and output image, or, once ``handoff_dir`` is set, hands
    the decode to another process."""

    def __init__(self, dump_dir=None, handoff_wait=False):
        self.stamps = []
        self.vae_s = None
        self.dump_dir = dump_dir
        self.dumped = 0
        self.handoff_dir = None
        self.handoff_wait = handoff_wait
        self.handed = 0

    def time_vae(self, model):
        """Wrap ``model.vae.decode_packed_latents`` to record its seconds."""
        decode = model.vae.decode_packed_latents

        def timed(*args, **kwargs):
            start = time.perf_counter()
            if self.handoff_dir:
                out = self._handoff(model.vae.unpack_packed_latents(args[0]))
            else:
                out = decode(*args, **kwargs)
            mx.eval(out)
            self.vae_s = time.perf_counter() - start
            if self.dump_dir:
                self._dump(model.vae.unpack_packed_latents(args[0]), out)
            return out

        model.vae.decode_packed_latents = timed

    def _handoff(self, latent):
        """Write the latent for the decoding process; zeros as the image."""
        latent = np.array(latent.astype(mx.float32))
        tmp = self.handoff_dir / f".latent_{self.handed}.npy"
        np.save(tmp, latent)
        os.replace(tmp, self.handoff_dir / f"latent_{self.handed}.npy")
        done = self.handoff_dir / f"done_{self.handed}"
        while self.handoff_wait and not done.exists():
            time.sleep(0.001)
        self.handed += 1
        batch, _, height, width = latent.shape
        return mx.zeros((batch, 3, 8 * height, 8 * width), dtype=mx.bfloat16)

    def _dump(self, latent, image):
        for name, array in (("latent", latent), ("image", image)):
            np.save(self.dump_dir / f"{name}_{self.dumped}.npy",
                    np.array(array.astype(mx.float32)))
        self.dumped += 1

    def call_before_loop(self, *, latents, **_):
        mx.eval(latents)
        self.stamps = [time.perf_counter()]

    def call_in_loop(self, *, latents, **_):
        mx.eval(latents)
        self.stamps.append(time.perf_counter())


def _stamp():
    return time.strftime("%H:%M:%S") + f"{time.time() % 1:.3f}"[1:]


def _block_trees(transformer, p_kwargs):
    """Stock, int8 (O) and, given ``p_kwargs``, P leaf-module trees of every
    block; P's ``convert_base_linears`` keywords are ``p_kwargs``."""
    blocks = list(transformer.transformer_blocks) + list(
        transformer.single_transformer_blocks)
    stock = [b.leaf_modules() for b in blocks]
    trees = {"A": stock}
    counts = {}
    for arm, kwargs in (("O", {}), ("P", p_kwargs)):
        if kwargs is None:
            continue
        counts[arm] = lora.convert_base_linears(transformer, "int8", **kwargs)
        trees[arm] = [b.leaf_modules() for b in blocks]
        for block, tree in zip(blocks, stock):
            block.update_modules(tree)
    return blocks, trees, counts


def p_arm_kwargs(transformer, args):
    """``convert_base_linears`` keywords of arm P."""
    kwargs = {"keep": tuple(args.p_keep)}
    if args.p_smooth_calib:
        kwargs["smooth"] = smooth.smooth_scales_from_amax(
            lora.base_linear_weight_amax(transformer),
            smooth.load_calibration(args.p_smooth_calib), args.p_smooth_alpha)
    return kwargs


class Arms:
    """The two model instances and the A / O switch."""

    def __init__(self, need_q, args):
        config = MODELS[args.model]()
        cls = Flux2KleinEdit if args.reference else Flux2Klein
        self.bf16 = cls(model_config=config)
        self.q8 = cls(model_config=config, quantize=8) if need_q else None
        transformer = self.bf16.transformer
        p_kwargs = (p_arm_kwargs(transformer, args)
                    if "P" in args.pattern else None)
        self.blocks, self.trees, self.converted = _block_trees(
            transformer, p_kwargs)
        if args.dump_latents:
            args.dump_latents.mkdir(parents=True, exist_ok=True)
        self.clock = _StepClock(args.dump_latents, args.handoff_wait)
        for model in (self.bf16, self.q8):
            if model is not None:
                model.callbacks.register(self.clock)
                self.clock.time_vae(model)
        mx.eval(self.bf16.parameters())
        mx.clear_cache()

    def model(self, arm):
        """The model for ``arm`` with A / O switched in place."""
        if arm == "Q":
            return self.q8
        transformer = self.bf16.transformer
        ours = arm in "OP"
        for block, tree in zip(self.blocks, self.trees[arm]):
            block.update_modules(tree)
        lora.set_fused_single_attention(transformer, "unpack" if ours else None)
        lora.set_fused_double_blocks(transformer, ours)
        lora.set_fused_norm_mod(transformer, ours)
        lora.set_bf16_attention(transformer, ours)
        return self.bf16


def _generate(model, args, seed, prompt=None):
    """One image; edit mode when ``--reference`` is set."""
    extra = {"image_paths": [args.reference]} if args.reference else {}
    return model.generate_image(seed=seed,
                                prompt=prompt or args.prompt,
                                num_inference_steps=args.steps,
                                height=args.size,
                                width=args.size,
                                guidance=args.guidance,
                                scheduler=args.scheduler,
                                **extra)


def _timed_image(model, clock, args, seed, prompt=None):
    """Seconds of one image: total, before the loop (prompt encoding unless
    cached), per denoising step, after the loop and its VAE decode."""
    mx.synchronize()
    start = time.perf_counter()
    _generate(model, args, seed, prompt)
    mx.synchronize()
    end = time.perf_counter()
    stamps = clock.stamps
    steps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert len(steps) == args.steps, (len(steps), args.steps)
    return {
        "total_s": end - start,
        "before_loop_s": stamps[0] - start,
        "step_s": steps,
        "after_loop_s": end - stamps[-1],
        "vae_decode_s": clock.vae_s,
        "prompt": prompt or args.prompt,
    }


def _fresh_prompt(args, phase, image):
    """With ``--fresh-prompts`` a prompt no earlier image used, so mflux's
    prompt cache misses and the encoding is timed; else None (``--prompt``)."""
    return (f"{args.prompt}, picture {phase}.{image}"
            if args.fresh_prompts else None)


def run_pattern(arms, args):
    """Heat, then time ``--images`` images, for every phase."""
    heat_args = argparse.Namespace(**vars(args))
    heat_args.steps = args.heat_steps or args.steps
    phases = []
    for arm in args.pattern:
        model = arms.model(arm)
        heat_end = time.perf_counter() + args.heat
        heat_images = 0
        while time.perf_counter() < heat_end:
            _generate(model, heat_args, args.seed)
            heat_images += 1
        mx.reset_peak_memory()
        arms.clock.handoff_dir = args.handoff
        start = _stamp()
        wall_start = time.time()
        images = [
            _timed_image(model, arms.clock, args, args.seed + i,
                         _fresh_prompt(args, len(phases), i))
            for i in range(args.images)
        ]
        wall_end = time.time()
        arms.clock.handoff_dir = None
        totals = [im["total_s"] for im in images]
        steps = [s for im in images for s in im["step_s"]]
        phase = {
            "arm":
                arm,
            "start":
                start,
            "end":
                _stamp(),
            "wall_start":
                wall_start,
            "wall_end":
                wall_end,
            "heat_images":
                heat_images,
            "median_total_s":
                statistics.median(totals),
            "median_step_s":
                statistics.median(steps),
            "median_after_loop_s":
                statistics.median(im["after_loop_s"] for im in images),
            "median_before_loop_s":
                statistics.median(im["before_loop_s"] for im in images),
            "peak_gb":
                mx.get_peak_memory() / 1e9,
            "images":
                images,
        }
        print(
            f"PHASE {arm} image {phase['median_total_s']:.3f} s, step "
            f"{phase['median_step_s'] * 1e3:.1f} ms, decode "
            f"{phase['median_after_loop_s']:.3f} s, peak "
            f"{phase['peak_gb']:.1f} GB",
            flush=True)
        phases.append(phase)
    return phases


def _one_step(model, args, latents, latent_ids):
    """CFG noise prediction of the first denoising step, fp32 numpy."""
    config = Config(model_config=model.model_config,
                    num_inference_steps=args.steps,
                    height=args.size,
                    width=args.size,
                    guidance=args.guidance)
    pe, ti, npe, nti = model._encode_prompt_pair(  # pylint: disable=protected-access
        prompt=args.prompt,
        negative_prompt=" ",
        guidance=args.guidance)
    noise = model._predict(model.transformer)(  # pylint: disable=protected-access
        latents=latents,
        latent_ids=latent_ids,
        prompt_embeds=pe,
        text_ids=ti,
        negative_prompt_embeds=npe,
        negative_text_ids=nti,
        guidance=args.guidance,
        timestep=config.scheduler.timesteps[args.check_step])
    return np.array(noise.astype(mx.float32))


def check(arms, args, out_dir):
    """One-step errors against A, and one image per arm."""
    latents, latent_ids, _, _ = Flux2LatentCreator.prepare_packed_latents(
        seed=args.seed, height=args.size, width=args.size, batch_size=1)
    preds = {
        arm: _one_step(arms.model(arm), args, latents, latent_ids)
        for arm in args.pattern
    }
    ref = preds["A"]
    errors = {}
    for arm, pred in preds.items():
        diff = pred - ref
        errors[arm] = {
            "max_abs":
                float(np.abs(diff).max()),
            "max_abs_over_max_ref":
                float(np.abs(diff).max() / np.abs(ref).max()),
            "rms_over_rms_ref":
                float(np.sqrt((diff**2).mean() / (ref**2).mean())),
            "finite":
                bool(np.isfinite(pred).all()),
        }
        print(f"CHECK {arm} - A: {errors[arm]}", flush=True)
    images = {}
    for arm in args.pattern:
        image = _generate(arms.model(arm), args, args.seed)
        path = out_dir / f"check_{arm}_{args.size}_s{args.seed}.png"
        image.image.save(path)
        images[arm] = np.asarray(image.image, dtype=np.float32)
    pixels = {
        arm: {
            "mean_abs_0_255":
                float(np.abs(im - images["A"]).mean()),
            "psnr_db":
                float(10 * np.log10(255.0**2 / max(
                    ((im - images["A"])**2).mean(), 1e-12))),
        } for arm, im in images.items()
    }
    print(f"PIXELS vs A: {pixels}", flush=True)
    return {"step_errors": errors, "pixels_vs_a": pixels}


def gallery(arms, args, out_dir):
    """Every prompt of ``--gallery`` x ``--gallery-seeds`` for each arm."""
    prompts = [
        line.strip()
        for line in Path(args.gallery).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    first = args.gallery_first
    count = args.gallery_count or len(prompts) - first
    assert 0 <= first and first + count <= len(prompts), (first, count)
    index = []
    for arm in args.pattern:
        model = arms.model(arm)
        for i in range(first, first + count):
            prompt = prompts[i]
            for seed in args.gallery_seeds:
                image = _generate(model, args, seed, prompt)
                name = (f"{ARM_DIRS[arm]}/p{i:02d}_s{seed}.png"
                        if args.arm_dirs else f"{arm}_p{i:02d}_s{seed}.png")
                (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
                image.image.save(out_dir / name)
                index.append({
                    "arm": arm,
                    "prompt": prompt,
                    "seed": seed,
                    "file": name
                })
        print(f"GALLERY {arm} done", flush=True)
    return {"gallery": index}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="base")
    parser.add_argument("--pattern", default="AQOOQA")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--heat", type=float, default=60.0)
    parser.add_argument("--heat-steps",
                        type=int,
                        default=0,
                        help="steps of the heat images (0: --steps)")
    parser.add_argument("--fresh-prompts",
                        action="store_true",
                        help="a new prompt per timed image (times encoding)")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-step", type=int, default=0)
    parser.add_argument("--gallery",
                        help="Prompt file (one per line): save images of "
                        "every arm instead of timing.")
    parser.add_argument("--gallery-seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--gallery-first", type=int, default=0)
    parser.add_argument("--gallery-count",
                        type=int,
                        help="prompts from --gallery-first (default: rest)")
    parser.add_argument("--gallery-dir",
                        type=Path,
                        help="image directory (default: <--out dir>/gallery)")
    parser.add_argument("--arm-dirs",
                        action="store_true",
                        help="one directory per arm, named as ARM_DIRS")
    parser.add_argument("--p-keep",
                        nargs="+",
                        default=["single_transformer_blocks.19.attn.*"],
                        help="fnmatch patterns of linears P leaves bf16")
    parser.add_argument("--p-smooth-calib",
                        help="SmoothQuant calibration of P (safetensors)")
    parser.add_argument("--p-smooth-alpha", type=float, default=0.5)
    parser.add_argument("--reference", help="edit mode: the reference image")
    parser.add_argument("--scheduler", default="flow_match_euler_discrete")
    parser.add_argument("--dump-latents",
                        type=Path,
                        help="save every decode's latent and image (npy)")
    parser.add_argument("--handoff",
                        type=Path,
                        help="hand timed VAE decodes to coreml_vae.py serve")
    parser.add_argument("--handoff-wait",
                        action="store_true",
                        help="wait for each handed-off decode")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert not (args.check and args.reference), "--check is text-to-image"
    assert set(args.pattern) <= set("AQOP"), args.pattern
    assert not args.check or "A" in args.pattern, "--check compares with A"
    arms = Arms("Q" in args.pattern, args)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True,
                            text=True,
                            check=True).stdout.strip()
    result = {
        "model": args.model,
        "pattern": args.pattern,
        "size": args.size,
        "steps": args.steps,
        "guidance": args.guidance,
        "prompt": args.prompt,
        "reference": args.reference,
        "scheduler": args.scheduler,
        "handoff": str(args.handoff) if args.handoff else None,
        "handoff_wait": args.handoff_wait,
        "converted_linears": arms.converted,
        "p_keep": args.p_keep,
        "p_smooth_calib": args.p_smooth_calib,
        "p_smooth_alpha": args.p_smooth_alpha,
        "mlx": mx.__version__,
        "commit": commit,
    }
    if args.check:
        result.update(check(arms, args, args.out.parent))
    elif args.gallery:
        result.update(
            gallery(arms, args, args.gallery_dir or
                    args.out.parent / "gallery"))
    else:
        result["heat_s"] = args.heat
        result["heat_steps"] = args.heat_steps or args.steps
        result["phases"] = run_pattern(arms, args)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
