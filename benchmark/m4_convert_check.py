"""Converter check of one M4 LoRA against a reference LoRA (#16, PI4 09:2x).

(a) Converts the mflux checkpoint zip again and compares every tensor and
    the adapter metadata with the existing diffusers file, bit for bit.
(b) Per layer, dW = scale * B @ A from the mflux adapter (mflux layout,
    scale from the run config) against lora_B @ lora_A * scaling read from
    the peft modules after ``load_lora_weights`` into the klein transformer;
    max |difference| over the layers, with the mflux factors cast to the
    dtype the pipeline holds them in, and relative to the fp32 dW.
(c) Layer count, rank, scale and layer-name set against the reference.
(d) Per-layer Frobenius norm of dW for both LoRAs (description only).
Writes one JSON.

usage: python benchmark/m4_convert_check.py --run DIR --ref DIR --out JSON
"""
import argparse
import json
import os
import tempfile

import torch
from diffusers import Flux2KleinPipeline

from examples.dreambooth import mflux_lora

ZIP = "0000500_checkpoint.zip"
LORA = "pytorch_lora_weights.safetensors"


def mflux_delta(run, dtype=torch.float32):
    """({diffusers name: fp32 dW}, {mflux path: (rank, scale)}) of a zip.

    The factors are first cast to ``dtype`` (bf16: as diffusers holds them
    in a bf16 pipeline), then multiplied in fp32.
    """
    tensors, config = mflux_lora.read_checkpoint(os.path.join(run, ZIP))
    targets = mflux_lora.expand_targets(config)
    factors = {}
    for key, t in tensors.items():
        path, factor = mflux_lora.split_key(key)
        factors.setdefault(path, {})[factor] = t
    delta = {}
    for path, f in factors.items():
        _, scale = targets[path]
        delta[mflux_lora.to_diffusers_path(path)] = (
            scale * f["lora_B"].cuda().to(dtype).float()
            @ f["lora_A"].cuda().to(dtype).float())
    return delta, targets


def reconvert_equal(run, model):
    """(a): the re-converted file equals the existing one bit for bit."""
    old, old_meta = mflux_lora.load_diffusers(os.path.join(run, LORA))
    with tempfile.TemporaryDirectory() as tmp:
        mflux_lora.convert(os.path.join(run, ZIP), tmp, model)
        new, new_meta = mflux_lora.load_diffusers(os.path.join(tmp, LORA))
    same = (set(old) == set(new) and
            all(t.dtype == new[k].dtype and torch.equal(t, new[k])
                for k, t in old.items()))
    return {
        "tensors": len(old),
        "tensors_equal": same,
        "metadata_equal": old_meta == new_meta,
        "dtype": sorted({str(t.dtype) for t in old.values()}),
    }


def diffusers_delta(pipe, run):
    """({name: fp32 dW}, factor dtype) from the peft modules after
    load_lora_weights."""
    pipe.load_lora_weights(os.path.join(run, LORA), adapter_name="check")
    delta, dtypes = {}, set()
    for name, m in pipe.transformer.named_modules():
        if hasattr(m, "lora_A") and "check" in m.lora_A:
            dtypes.add(m.lora_A["check"].weight.dtype)
            delta[name] = (m.scaling["check"] *
                           m.lora_B["check"].weight.float()
                           @ m.lora_A["check"].weight.float())
    pipe.delete_adapters("check")
    assert len(dtypes) == 1, dtypes
    return delta, dtypes.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--model",
                        default=os.path.expanduser(
                            "~/inkling_dm/models/flux2/FLUX.2-klein-base-4B"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = {"run": args.run, "ref": args.ref}
    result["a_reconvert"] = reconvert_equal(args.run, args.model)

    pipe = Flux2KleinPipeline.from_pretrained(args.model,
                                              dtype=torch.bfloat16).to("cuda")
    summary, norms = {}, {}
    for key, run in (("run", args.run), ("ref", args.ref)):
        mflux, targets = mflux_delta(run)
        loaded, loaded_dtype = diffusers_delta(pipe, run)
        mflux_cast, _ = mflux_delta(run, loaded_dtype)
        diff = {
            n: (mflux_cast[n] - loaded[n]).abs().max().item()
            for n in mflux
            if n in loaded
        }
        diff_fp32 = {
            n: (d - loaded[n]).abs().max().item() / d.abs().max().item()
            for n, d in mflux.items()
            if n in loaded
        }
        summary[key] = {
            "layers": len(mflux),
            "layers_loaded": len(loaded),
            "names": sorted(mflux),
            "rank_scale": sorted({str(v) for v in targets.values()}),
            "loaded_dtype": str(loaded_dtype),
            "max_abs_diff": max(diff.values()),
            "max_rel_diff_vs_fp32": max(diff_fp32.values()),
        }
        norms[key] = {n: d.norm().item() for n, d in mflux.items()}
    run, ref = summary["run"], summary["ref"]
    result["b_delta_w"] = {
        k: {
            "loaded_dtype": v["loaded_dtype"],
            "max_abs_diff": v["max_abs_diff"],
            "max_rel_diff_vs_fp32": v["max_rel_diff_vs_fp32"],
            "layers": v["layers"],
            "layers_loaded": v["layers_loaded"]
        } for k, v in summary.items()
    }
    result["c_same_as_ref"] = {
        "layers": [run["layers"], ref["layers"]],
        "rank_scale": [run["rank_scale"], ref["rank_scale"]],
        "names_equal": run["names"] == ref["names"],
    }
    result["d_norms"] = {
        n: [norms["run"][n], norms["ref"][n]] for n in sorted(norms["run"])
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "d_norms"}))


if __name__ == "__main__":
    main()
