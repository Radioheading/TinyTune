"""Convert an mflux FLUX.2-klein LoRA checkpoint to a diffusers LoRA file.

mflux (read at 0.24.0) saves the trained adapter in ``NNNNNNN_checkpoint.zip``
as ``NNNNNNN_adapter.safetensors``. Its keys are
``transformer.<path>.lora_{A,B}.weight``, already transposed to the PEFT
layout (A is (r, in), B is (out, r)). The adapter file has no alpha; the run
config ``NNNNNNN_config.json`` in the same zip gives each target a rank and an
optional alpha, and the update is scaled by alpha / rank (1 without alpha).
mflux module paths are diffusers' except the double-stream ``attn.to_out``,
which diffusers calls ``attn.to_out.0``. mflux loads ``to_qkv_mlp_proj``
unchanged from the diffusers weights, so its rows need no reordering.

The output must hold exactly one named layer set, by default the TinyTune
recipe (#1, the defaults of diffusers' train_dreambooth_lora_flux2_klein.py,
60 layers); any other set is an error. ``mflux100`` is the set of mflux's
README config that the M5 M4 runs used (#16): the recipe plus the
double-stream ``add_{q,k,v}_proj``, ``to_add_out``, ``ff.*`` and
``ff_context.*``. Tensors are copied bit for bit and alpha goes into the
adapter metadata, so ``load_lora_weights`` applies the same scale.

usage: python -m examples.dreambooth.mflux_lora CHECKPOINT_ZIP OUT_DIR
       [--layers recipe|mflux100]
"""
import argparse
import json
import os
import re
import struct
import zipfile

from diffusers import Flux2KleinPipeline
from safetensors import safe_open
import safetensors.torch

LAYER_SETS = {
    "recipe":
        re.compile(r"transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0)"
                   r"|single_transformer_blocks\.\d+\.attn\."
                   r"(to_qkv_mlp_proj|to_out)"),
    "mflux100":
        re.compile(r"transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0"
                   r"|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
                   r"|ff\.linear_(in|out)|ff_context\.linear_(in|out))"
                   r"|single_transformer_blocks\.\d+\.attn\."
                   r"(to_qkv_mlp_proj|to_out)"),
}
DOUBLE_TO_OUT = re.compile(r"(transformer_blocks\.\d+\.attn\.to_out)(\.0)?")
FACTORS = ("lora_A", "lora_B")


def base_shapes(model):
    """{module: (out, in)} of every linear in the base transformer."""
    path = os.path.join(model, "transformer",
                        "diffusion_pytorch_model.safetensors")
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return {
        k.removesuffix(".weight"): tuple(v["shape"])
        for k, v in header.items()
        if k.endswith(".weight") and len(v["shape"]) == 2
    }


def layer_set(shapes, layers="recipe"):
    """The diffusers modules a named layer set puts a LoRA on."""
    return {m for m in shapes if LAYER_SETS[layers].fullmatch(m)}


def to_diffusers_path(path):
    """mflux module path -> diffusers module path."""
    m = DOUBLE_TO_OUT.fullmatch(path)
    return m.group(1) + ".0" if m else path


def to_mflux_path(path):
    """diffusers module path -> mflux module path."""
    m = DOUBLE_TO_OUT.fullmatch(path)
    return m.group(1) if m else path


def split_key(key):
    """'transformer.<path>.lora_A.weight' -> ('<path>', 'lora_A')."""
    m = re.fullmatch(r"transformer\.(.+)\.(lora_[AB])\.weight", key)
    assert m, f"unexpected adapter key {key}"
    return m.group(1), m.group(2)


def expand_targets(config):
    """{mflux path: (rank, scale)} from the run config's lora_layers."""
    out = {}
    for t in config["lora_layers"]["targets"]:
        blocks = t.get("blocks")
        if blocks is None:
            paths = [t["module_path"]]
        else:
            idx = blocks.get("indices")
            if idx is None:
                idx = range(blocks["start"], blocks["end"])
            paths = [t["module_path"].format(block=b) for b in idx]
        alpha = t.get("alpha")
        scale = 1.0 if alpha is None else alpha / t["rank"]
        for p in paths:
            assert p not in out, f"{p} targeted twice"
            out[p] = (t["rank"], scale)
    return out


def read_checkpoint(path):
    """(adapter tensors, run config) from an mflux checkpoint zip."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        adapters = [n for n in names if n.endswith("_adapter.safetensors")]
        configs = [n for n in names if n.endswith("_config.json")]
        assert len(adapters) == 1 and len(configs) == 1, names
        tensors = safetensors.torch.load(z.read(adapters[0]))
        config = json.loads(z.read(configs[0]))
    return tensors, config


def check_layer_set(have, want, what):
    """Fail with the difference unless two module sets are equal."""
    extra, missing = sorted(have - want), sorted(want - have)
    assert not extra and not missing, (
        f"{what}: {len(have)} layers, want {len(want)}; "
        f"extra {extra}, missing {missing}")


def to_diffusers(tensors, targets, shapes, layers="recipe"):
    """mflux adapter -> (diffusers state dict without prefix, metadata)."""
    modules = {}
    for key, t in tensors.items():
        path, factor = split_key(key)
        modules.setdefault(path, {})[factor] = t
    assert set(modules) == set(targets), (
        "adapter and config disagree: "
        f"{sorted(set(modules) ^ set(targets))}")
    check_layer_set({to_diffusers_path(p) for p in modules},
                    layer_set(shapes, layers), f"mflux adapter vs {layers}")
    assert len(set(targets.values())) == 1, (
        f"rank / scale differ between layers: {set(targets.values())}")
    rank, scale = next(iter(targets.values()))

    state = {}
    for path, factors in modules.items():
        name = to_diffusers_path(path)
        out_dim, in_dim = shapes[name]
        assert set(factors) == set(FACTORS), f"{path}: {sorted(factors)}"
        a, b = factors["lora_A"], factors["lora_B"]
        assert a.shape == (rank, in_dim), f"{name} A {tuple(a.shape)}"
        assert b.shape == (out_dim, rank), f"{name} B {tuple(b.shape)}"
        state[f"{name}.lora_A.weight"] = a
        state[f"{name}.lora_B.weight"] = b
    metadata = {
        "r": rank,
        "lora_alpha": scale * rank,
        "target_modules": sorted(to_diffusers_path(p) for p in modules),
    }
    return state, metadata


def to_mflux(state, metadata):
    """diffusers state dict + metadata -> (mflux adapter, lora_layers)."""
    tensors, paths = {}, set()
    for key, t in state.items():
        m = re.fullmatch(r"(.+)\.(lora_[AB])\.weight", key)
        assert m, f"unexpected diffusers key {key}"
        path = to_mflux_path(m.group(1))
        paths.add(path)
        tensors[f"transformer.{path}.{m.group(2)}.weight"] = t
    targets = [{
        "module_path": p,
        "rank": metadata["r"],
        "alpha": metadata["lora_alpha"]
    } for p in sorted(paths)]
    return tensors, {"targets": targets}


def load_diffusers(path):
    """(state dict without 'transformer.' prefix, metadata) of a LoRA file."""
    state = {}
    with safe_open(path, "pt") as f:
        for key in f.keys():
            assert key.startswith("transformer."), key
            state[key.removeprefix("transformer.")] = f.get_tensor(key)
        raw = json.loads(f.metadata()["lora_adapter_metadata"])
    metadata = {
        k.removeprefix("transformer."): v
        for k, v in raw.items()
        if k.startswith("transformer.")
    }
    return state, metadata


def save_diffusers(state, metadata, out_dir):
    """Write out_dir/pytorch_lora_weights.safetensors."""
    Flux2KleinPipeline.save_lora_weights(
        out_dir,
        transformer_lora_layers=state,
        transformer_lora_adapter_metadata=dict(metadata))


def convert(checkpoint, out_dir, model, layers="recipe"):
    """mflux checkpoint zip -> diffusers LoRA in out_dir; returns metadata."""
    tensors, config = read_checkpoint(checkpoint)
    state, metadata = to_diffusers(tensors, expand_targets(config),
                                   base_shapes(model), layers)
    save_diffusers(state, metadata, out_dir)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("out_dir")
    parser.add_argument("--model",
                        default=os.path.expanduser(
                            "~/inkling_dm/models/flux2/FLUX.2-klein-base-4B"))
    parser.add_argument("--layers",
                        choices=sorted(LAYER_SETS),
                        default="recipe")
    args = parser.parse_args()
    meta = convert(args.checkpoint, args.out_dir, args.model, args.layers)
    layers, rank, alpha = (len(meta["target_modules"]), meta["r"],
                           meta["lora_alpha"])
    print(f"{layers} layers, r {rank}, alpha {alpha}")


if __name__ == "__main__":
    main()
