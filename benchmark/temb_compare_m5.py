"""Timestep embedding and modulation vectors of mflux against h200 (#18 (a)).

For each step in ``--at`` of the 28-step 512^2 klein-base schedule, runs one
mflux transformer call per timestep convention and records the value that
enters ``time_guidance_embed``, its output (temb), the outputs of the three
modulation linears and of ``norm_out.linear`` (split as scale, shift), then
compares each with the tensor ``dump_temb.py`` recorded on h200 (diffusers,
same step): RMS(m5 - h200) / RMS(h200) and the max abs difference.
Conventions:
  linear      ``Config(...).scheduler`` with mflux's default scheduler
              (``LinearScheduler``, timesteps are step indices); what
              ``infer_layer_rms_m5.py``, ``infer_quant_error.py`` and
              ``bench_infer.py --check-step`` pass.
  flow_match  ``scheduler="flow_match_euler_discrete"``, the default of
              ``Flux2Klein.generate_image`` (sigma * 1000).
  h200        h200's pipeline argument (``timestep / 1000`` in bf16); the
              transformer casts it to bf16 and multiplies by 1000 as diffusers.
temb does not depend on latents or prompt; both are the h200 run's.

Example: python benchmark/temb_compare_m5.py \
    --h200 temb.safetensors --out results/infer/temb_m5.json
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

DIM = 3072
SCHEDULERS = {"linear": None, "flow_match": "flow_match_euler_discrete"}
# h200 name -> (attribute path of the mflux linear, names of its DIM chunks).
MOD_SPLIT = ("shift", "scale", "gate")
DOUBLE_SPLIT = tuple(f"{p}.{s}" for p in ("msa", "mlp") for s in MOD_SPLIT)
LINEARS = {
    "double_stream_modulation_img":
        ("double_stream_modulation_img", DOUBLE_SPLIT),
    "double_stream_modulation_txt":
        ("double_stream_modulation_txt", DOUBLE_SPLIT),
    "single_stream_modulation": ("single_stream_modulation", MOD_SPLIT),
    "norm_out.linear": ("norm_out", ("scale", "shift")),
}


class _Recorder(nn.Module):
    """Wraps a module and keeps its last arguments and output."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.args = self.out = None

    def __call__(self, *args):
        self.out = self.inner(*args)
        self.args = args
        return self.out


def to_np(a):
    """float64 numpy copy, flattened."""
    return np.asarray(a.astype(mx.float32), dtype=np.float64).reshape(-1)


def compare(m5, h200):
    """Error of an M5 vector against the h200 one."""
    diff = m5 - h200
    return {
        "rms_rel": float(np.sqrt(np.mean(diff**2) / np.mean(h200**2))),
        "max_abs": float(np.max(np.abs(diff))),
        "rms_h200": float(np.sqrt(np.mean(h200**2))),
        "rms_m5": float(np.sqrt(np.mean(m5**2))),
    }


def compare_split(m5, h200, names):
    """``compare`` on the whole vector and on each DIM-wide chunk."""
    out = {"all": compare(m5, h200)}
    for i, name in enumerate(names):
        out[name] = compare(m5[i * DIM:(i + 1) * DIM],
                            h200[i * DIM:(i + 1) * DIM])
    return out


class Probe:
    """bf16 klein-base with recorders on temb, modulations and norm_out."""

    def __init__(self, args):
        self.flux = Flux2Klein(model_config=ModelConfig.flux2_klein_base_4b())
        self.args = args
        tr = self.flux.transformer
        tr.time_guidance_embed = _Recorder(tr.time_guidance_embed)
        for owner, _ in LINEARS.values():
            module = getattr(tr, owner)
            module.linear = _Recorder(module.linear)
        pe, ti, _, _ = self.flux._encode_prompt_pair(  # pylint: disable=protected-access
            prompt=args.prompt,
            negative_prompt=None,
            guidance=1.0)
        latents, ids, _, _ = Flux2LatentCreator.prepare_packed_latents(
            seed=args.seed, height=args.size, width=args.size, batch_size=1)
        self.inputs = {
            "hidden_states": latents,
            "encoder_hidden_states": pe,
            "img_ids": ids,
            "txt_ids": ti,
            "guidance": None,
        }
        mx.eval(self.flux.parameters())

    def scheduler_timestep(self, scheduler, step):
        """The timestep mflux passes at ``step`` with ``scheduler``."""
        kwargs = {} if scheduler is None else {"scheduler": scheduler}
        config = Config(model_config=self.flux.model_config,
                        num_inference_steps=self.args.steps,
                        height=self.args.size,
                        width=self.args.size,
                        guidance=1.0,
                        **kwargs)
        return config.scheduler.timesteps[step]

    def run(self, timestep):
        """{h200 name: float64 vector} of one transformer call."""
        tr = self.flux.transformer
        mx.eval(tr(timestep=timestep, **self.inputs))
        rec = tr.time_guidance_embed
        out = {
            "time_guidance_embed.in_timestep": to_np(rec.args[0]),
            "time_guidance_embed.out": to_np(rec.out),
        }
        for name, (owner, _) in LINEARS.items():
            out[name + ".out"] = to_np(getattr(tr, owner).linear.out)
        out["temb_dtype"] = str(rec.out.dtype)
        out["in_timestep_dtype"] = str(rec.args[0].dtype)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h200", type=Path, required=True)
    parser.add_argument("--at", default="0,14")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    h200 = {k: to_np(v) for k, v in mx.load(str(args.h200)).items()}
    probe = Probe(args)

    steps = {}
    for step in (int(s) for s in args.at.split(",")):
        h = {
            k.split(".", 1)[1]: v
            for k, v in h200.items()
            if k.startswith(f"step{step}.")
        }
        passed = {
            name: probe.scheduler_timestep(sched, step)
            for name, sched in SCHEDULERS.items()
        }
        passed["h200"] = mx.array(h["timestep_arg"].astype(np.float32)).astype(
            mx.bfloat16)
        runs = {}
        for name, timestep in passed.items():
            m5 = probe.run(timestep)
            run = {
                "timestep_passed":
                    float(to_np(timestep)[0]),
                "in_timestep":
                    float(m5["time_guidance_embed.in_timestep"][0]),
                "in_timestep_dtype":
                    m5["in_timestep_dtype"],
                "temb_dtype":
                    m5["temb_dtype"],
                "temb":
                    compare(m5["time_guidance_embed.out"],
                            h["time_guidance_embed.out"]),
            }
            for lin, (_, split) in LINEARS.items():
                run[lin] = compare_split(m5[lin + ".out"], h[lin + ".out"],
                                         split)
            scale = m5["norm_out.linear.out"][:DIM]
            run["norm_out.rms_1_plus_scale"] = float(
                np.sqrt(np.mean((1 + scale)**2)))
            runs[name] = run
            print(f"step {step} {name}: t {run['timestep_passed']:g} -> "
                  f"{run['in_timestep']:g}; temb rms_rel "
                  f"{run['temb']['rms_rel']:.4f}; single_mod "
                  f"{run['single_stream_modulation']['all']['rms_rel']:.4f};"
                  f" norm_out scale "
                  f"{run['norm_out.linear']['scale']['rms_rel']:.4f} shift "
                  f"{run['norm_out.linear']['shift']['rms_rel']:.4f}")
        h_scale = h["norm_out.linear.out"][:DIM]
        steps[f"step{step}"] = {
            "h200_in_timestep":
                float(h["time_guidance_embed.in_timestep"][0]),
            "h200_timestep_arg":
                float(h["timestep_arg"][0]),
            "h200_norm_out_rms_1_plus_scale":
                float(np.sqrt(np.mean((1 + h_scale)**2))),
            "runs":
                runs,
        }
    result = {"args": {k: str(v) for k, v in vars(args).items()}}
    result["steps"] = steps
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
