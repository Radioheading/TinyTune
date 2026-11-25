"""Check the denoising yield points on the real klein model (#1, demo v3).

Renders the same image four ways, a fresh ``Flux2Klein`` for each:

* ``none``         -- stock mflux (compiled predict), the reference;
* ``block``        -- uncompiled, every block evaluated, never paused;
* ``block_paused`` -- the same with the flag raised ``--pauses`` times;
* ``step_paused``  -- compiled, the flag raised ``--pauses`` times.

A pause only delays the work, so ``block_paused`` must equal ``block`` and
``step_paused`` must equal ``none`` bit for bit. ``block`` against ``none``
shows what dropping ``mx.compile`` changes (fused kernels round differently);
its max |difference| of the 8-bit image is reported, not asserted. Prints one
JSON line and saves the four images as ``--out/<name>.npy``.
"""
import argparse
import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

from tinytune.sched.denoise import DenoiseYield
from tinytune.sched.gate import YieldGate


def pause_now_and_then(gate, count, hold_s, stop):
    """Raise the flag ``count`` times, each held ``hold_s`` after the ack."""
    done = 0
    while done < count and not stop.is_set():
        time.sleep(0.3)
        gate.raise_flag()
        if gate.wait_ack(30.0) is None:
            gate.clear_flag()
            continue
        time.sleep(hold_s)
        gate.clear_flag()
        done += 1


def render(args, mode, pauses):
    """One image in ``mode``; (uint8 array, pauses taken, seconds)."""
    model = Flux2Klein(model_config=ModelConfig.flux2_klein_base_4b(),
                       quantize=args.quantize,
                       lora_paths=[args.lora] if args.lora else None,
                       lora_scales=[1.0] if args.lora else None,
                       bake_lora=False)
    with tempfile.TemporaryDirectory() as gate_dir:
        gate = YieldGate(gate_dir)
        yielder = DenoiseYield(model, gate, mode)
        stop = threading.Event()
        pauser = threading.Thread(target=pause_now_and_then,
                                  args=(gate, pauses, 0.2, stop))
        started = time.time()
        if pauses:
            pauser.start()
        image = model.generate_image(seed=args.seed,
                                     prompt=args.prompt,
                                     num_inference_steps=args.steps,
                                     height=args.size,
                                     width=args.size,
                                     guidance=args.guidance)
        seconds = time.time() - started
        stop.set()
        gate.clear_flag()
        if pauses:
            pauser.join()
    return np.asarray(image.image), len(yielder.pauses), seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--quantize", type=int, choices=(4, 8), default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pauses", type=int, default=3)
    ap.add_argument("--lora", default="")
    ap.add_argument("--prompt",
                    default="sks dog, a corgi on green grass in warm "
                    "sunlight, full body, photorealistic")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    images, record = {}, {"size": args.size, "steps": args.steps}
    for name, mode, pauses in (("none", "none", 0), ("block", "block", 0),
                               ("block_paused", "block", args.pauses),
                               ("step_paused", "step", args.pauses)):
        images[name], taken, seconds = render(args, mode, pauses)
        record[name] = {"pauses": taken, "s": round(seconds, 2)}
        np.save(args.out / f"{name}.npy", images[name])
    record["block_paused_equal_block"] = bool(
        np.array_equal(images["block_paused"], images["block"]))
    record["step_paused_equal_none"] = bool(
        np.array_equal(images["step_paused"], images["none"]))
    diff = np.abs(images["block"].astype(int) - images["none"].astype(int))
    record["block_vs_none_max_abs"] = int(diff.max())
    record["block_vs_none_mean_abs"] = round(float(diff.mean()), 4)
    print(json.dumps(record))
    assert record["block_paused"]["pauses"] >= 1, "no pause was taken"
    assert record["step_paused"]["pauses"] >= 1, "no pause was taken"
    assert record["block_paused_equal_block"], "a block pause changed the image"
    assert record["step_paused_equal_none"], "a step pause changed the image"


if __name__ == "__main__":
    main()
