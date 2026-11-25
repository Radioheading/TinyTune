"""FLUX.2-klein VAE decoder as a Core ML model on the Neural Engine (#18).

Runs in a Core ML environment (coremltools, torch, diffusers; no MLX).
The model is ``post_quant_conv`` + decoder of diffusers'
``AutoencoderKLFlux2``: input the latent that mflux's
``Flux2VAE.unpack_packed_latents`` returns ([1, 32, size/8, size/8]),
output the image in [-1, 1] ([1, 3, size, size]), so it replaces mflux's
``VAEUtil.decode`` one to one.

* ``convert``: trace the fp32 decoder and convert it to an fp16 ML program.
* ``plan``: the preferred device of every operation for ``--units`` and the
  share of the estimated cost each device takes (does it run on the ANE?).
* ``time``: decode the latents of ``--latents`` (``*.npy`` saved by
  ``benchmark/bench_infer.py --dump-latents``) ``--reps`` times each, and
  compare every image with the MLX decode saved next to it (PSNR and max
  difference on the 0-255 scale).
* ``serve``: the decoder of ``benchmark/bench_infer.py --handoff DIR``:
  load and warm the model, create ``DIR/READY``, then decode
  ``DIR/latent_<n>.npy`` for n = 0 .. ``--count`` - 1 in order, creating
  ``DIR/done_<n>`` after each; epoch stamps of every arrival (first seen),
  start and end go to ``--out``.

Example:
  python benchmark/coreml_vae.py convert --vae SNAPSHOT/vae --out vae.mlpackage
  python benchmark/coreml_vae.py time --model vae.mlpackage --latents DIR \\
      --out coreml_vae.json
"""
import argparse
import collections
import json
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch import ops as torch_ops
from coremltools.converters.mil.frontend.torch.torch_op_registry import (
    register_torch_op,)
from coremltools.models.compute_device import MLCPUComputeDevice
from coremltools.models.compute_device import MLGPUComputeDevice
from coremltools.models.compute_device import MLNeuralEngineComputeDevice
from coremltools.models.compute_plan import MLComputePlan
from diffusers.models.autoencoders.autoencoder_kl_flux2 import (
    AutoencoderKLFlux2,)

UNITS = {
    "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
    "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
    "ALL": ct.ComputeUnit.ALL,
}


def _scalar_cast(dtype, dtype_name, alias):
    """``aten::Int`` / ``Bool``: coremltools 9 folds a constant
    length-1 tensor with ``dtype(array)``, which numpy 2 rejects (the
    mid-block attention's shapes hit it); fold it with ``.item()``."""

    def cast(context, node):
        x = torch_ops._get_inputs(context, node, expected=1)[0]  # pylint: disable=protected-access
        if x.can_be_folded_to_const() and np.ndim(x.val) > 0:
            value = dtype(np.asarray(x.val).item())
            context.add(mb.const(val=value, name=node.name), node.name)
        else:
            torch_ops._cast(context, node, dtype, dtype_name)  # pylint: disable=protected-access

    cast.__name__ = alias  # the registry also keys the function name
    return cast


for _args in ((int, "int32", "int"), (bool, "bool", "bool")):
    register_torch_op(_scalar_cast(*_args), override=True)


class _Decoder(torch.nn.Module):
    """post_quant_conv + decoder: mflux's ``Flux2VAE.decode`` (legacy)."""

    def __init__(self, vae):
        super().__init__()
        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

    def forward(self, latent):
        return self.decoder(self.post_quant_conv(latent))


def convert(args):
    """Trace the fp32 decoder and save an fp16 ML program."""
    vae = AutoencoderKLFlux2.from_pretrained(args.vae,
                                             torch_dtype=torch.float32)
    decoder = _Decoder(vae).eval()
    latent = torch.randn(1, vae.config.latent_channels, args.size // 8,
                         args.size // 8)
    start = time.perf_counter()
    with torch.no_grad():
        traced = torch.jit.trace(decoder, latent)
    model = ct.convert(
        traced,
        inputs=[ct.TensorType(name="latent", shape=latent.shape)],
        outputs=[ct.TensorType(name="image")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15)
    model.save(args.out)
    print(f"CONVERT {args.out} in {time.perf_counter() - start:.1f} s",
          flush=True)


def _device_name(device):
    for cls, name in ((MLNeuralEngineComputeDevice, "ane"),
                      (MLGPUComputeDevice, "gpu"), (MLCPUComputeDevice, "cpu")):
        if isinstance(device, cls):
            return name
    return type(device).__name__


def plan(args):
    """Operations and estimated cost per preferred device."""
    # Only a loaded model has a compiled (.mlmodelc) path.
    compiled = ct.models.MLModel(
        args.model, compute_units=UNITS[args.units]).get_compiled_model_path()
    compute_plan = MLComputePlan.load_from_path(compiled,
                                                compute_units=UNITS[args.units])
    ops = collections.Counter()
    cost = collections.Counter()
    by_type = collections.defaultdict(collections.Counter)
    for op in compute_plan.model_structure.program.functions[
            "main"].block.operations:
        usage = compute_plan.get_compute_device_usage_for_mlprogram_operation(
            op)
        if usage is None:
            continue
        device = _device_name(usage.preferred_compute_device)
        weight = compute_plan.get_estimated_cost_for_mlprogram_operation(op)
        ops[device] += 1
        cost[device] += weight.weight if weight else 0.0
        by_type[device][op.operator_name] += 1
    result = {
        "units": args.units,
        "ops": dict(ops),
        "cost_share": dict(cost),
        "op_types": {
            d: dict(c) for d, c in by_type.items()
        },
    }
    print(
        f"PLAN {args.units} ops {dict(ops)} cost "
        f"{ {d: round(c, 3) for d, c in cost.items()} }",
        flush=True)
    return result


def _to_uint8(image):
    """[1, 3, H, W] in [-1, 1] -> H x W x 3 on 0-255 (as mflux saves)."""
    return np.clip((image[0].transpose(1, 2, 0) + 1) * 127.5, 0, 255)


def time_decode(args):
    """Seconds per decode and the error against the MLX decode."""
    model = ct.models.MLModel(args.model, compute_units=UNITS[args.units])
    rows = []
    for path in sorted(Path(args.latents).glob("latent_*.npy")):
        latent = np.load(path).astype(np.float32)
        seconds = []
        for _ in range(args.reps):
            start = time.perf_counter()
            image = model.predict({"latent": latent})["image"]
            seconds.append(time.perf_counter() - start)
        ref = np.load(path.with_name(path.name.replace("latent_", "image_")))
        diff = _to_uint8(image) - _to_uint8(ref.astype(np.float32))
        rows.append({
            "latent": path.name,
            "decode_s": seconds,
            "psnr_db": float(10 * np.log10(255.0**2 / (diff**2).mean())),
            "max_abs_0_255": float(np.abs(diff).max()),
            "mean_abs_0_255": float(np.abs(diff).mean()),
        })
        print(
            f"TIME {path.name} first {seconds[0]:.3f} s, median "
            f"{np.median(seconds[1:] or seconds):.3f} s, psnr "
            f"{rows[-1]['psnr_db']:.1f} dB",
            flush=True)
    return {"units": args.units, "images": rows}


def serve(args):
    """Decode the latents handed off by bench_infer, in order."""
    model = ct.models.MLModel(args.model, compute_units=UNITS[args.units])
    shape = model.get_spec().description.input[0].type.multiArrayType.shape
    for _ in range(2):
        model.predict({"latent": np.zeros(shape, dtype=np.float32)})
    handoff = Path(args.dir)
    (handoff / "READY").touch()
    rows = []
    for n in range(args.count):
        path = handoff / f"latent_{n}.npy"
        while not path.exists():
            time.sleep(0.001)
        arrive = time.time()
        latent = np.load(path)
        start = time.time()
        model.predict({"latent": latent})
        end = time.time()
        (handoff / f"done_{n}").touch()
        rows.append({"arrive": arrive, "start": start, "end": end})
        print(f"SERVE {n} decode {end - start:.3f} s", flush=True)
    return {"units": args.units, "images": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    conv = sub.add_parser("convert")
    conv.add_argument("--vae", required=True, help="diffusers vae directory")
    conv.add_argument("--size", type=int, default=1024)
    conv.add_argument("--out", required=True)
    for name in ("plan", "time", "serve"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--model", required=True)
        cmd.add_argument("--units", choices=sorted(UNITS), default="CPU_AND_NE")
        cmd.add_argument("--out", type=Path)
    sub.choices["time"].add_argument("--latents", required=True)
    sub.choices["time"].add_argument("--reps", type=int, default=5)
    sub.choices["serve"].add_argument("--dir", required=True)
    sub.choices["serve"].add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    if args.cmd == "convert":
        convert(args)
        return
    result = {"plan": plan, "time": time_decode, "serve": serve}[args.cmd](args)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
