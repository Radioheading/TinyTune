"""Tests for ``examples.dreambooth.mflux_lora``.

An h200 LoRA (diffusers layout, 60 recipe layers) is turned into an mflux
checkpoint zip and converted back. The tensors must come back bit for bit,
and the klein transformer must give the same output with either file loaded.
A second zip stores B / 2 with alpha = 2 r: halving bf16 is exact, so the
output is again bit-identical only if alpha reaches the PEFT scale.
"""
import json
import os
import zipfile

import pytest
import safetensors.torch
import torch

from examples.dreambooth import mflux_lora

MODEL = os.path.expanduser("~/inkling_dm/models/flux2/FLUX.2-klein-base-4B")
LORA = os.path.expanduser("~/inkling_dm/out/tinytune/gate1/dog/none_s0/"
                          "pytorch_lora_weights.safetensors")
WEIGHTS = "pytorch_lora_weights.safetensors"

pytestmark = pytest.mark.skipif(
    not (os.path.exists(LORA) and os.path.isdir(MODEL)),
    reason="needs the h200 dog LoRA and the klein base model")


def _write_zip(path, tensors, lora_layers):
    """An mflux-style checkpoint zip holding adapter and config."""
    buf = safetensors.torch.save(tensors)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("0000500_adapter.safetensors", buf)
        z.writestr("0000500_config.json",
                   json.dumps({"lora_layers": lora_layers}))
    return path


@pytest.fixture(name="h200")
def fixture_h200():
    return mflux_lora.load_diffusers(LORA)


@pytest.fixture(name="mflux")
def fixture_mflux(h200):
    return mflux_lora.to_mflux(*h200)


def _convert(tmp_path, tensors, lora_layers, name="out", layers="recipe"):
    zip_path = _write_zip(tmp_path / f"{name}.zip", tensors, lora_layers)
    mflux_lora.convert(zip_path, tmp_path / name, MODEL, layers)
    return tmp_path / name / WEIGHTS


def test_round_trip_bitwise(tmp_path, h200, mflux):
    state, metadata = h200
    assert len(state) == 120
    out_state, out_meta = mflux_lora.load_diffusers(_convert(tmp_path, *mflux))
    assert out_state.keys() == state.keys()
    for k, t in state.items():
        assert out_state[k].dtype == t.dtype, k
        assert torch.equal(out_state[k].view(torch.int16),
                           t.view(torch.int16)), k
    assert (out_meta["r"], out_meta["lora_alpha"]) == (metadata["r"],
                                                       metadata["lora_alpha"])
    assert set(out_meta["target_modules"]) == mflux_lora.layer_set(
        mflux_lora.base_shapes(MODEL))


def test_mflux_layout(mflux):
    tensors, lora_layers = mflux
    a = tensors["transformer.single_transformer_blocks.0.attn."
                "to_qkv_mlp_proj.lora_A.weight"]
    b = tensors["transformer.transformer_blocks.0.attn.to_out.lora_B.weight"]
    assert a.shape == (16, 3072) and b.shape == (3072, 16)
    assert len(lora_layers["targets"]) == 60


def test_extra_layer_fails(tmp_path, mflux):
    tensors, lora_layers = mflux
    extra = "transformer_blocks.0.attn.add_q_proj"
    tensors = dict(tensors)
    tensors[f"transformer.{extra}.lora_A.weight"] = torch.zeros(16, 3072)
    tensors[f"transformer.{extra}.lora_B.weight"] = torch.zeros(3072, 16)
    lora_layers = {
        "targets":
            lora_layers["targets"] + [{
                "module_path": extra,
                "rank": 16,
                "alpha": 16
            }]
    }
    with pytest.raises(AssertionError, match="extra.*add_q_proj"):
        _convert(tmp_path, tensors, lora_layers)


def test_missing_layer_fails(tmp_path, mflux):
    tensors, lora_layers = mflux
    gone = "single_transformer_blocks.7.attn.to_out"
    tensors = {
        k: v
        for k, v in tensors.items()
        if not k.startswith(f"transformer.{gone}.")
    }
    lora_layers = {
        "targets": [
            t for t in lora_layers["targets"] if t["module_path"] != gone
        ]
    }
    with pytest.raises(AssertionError, match="missing.*blocks.7.attn.to_out"):
        _convert(tmp_path, tensors, lora_layers)


def test_adapter_config_disagree_fails(tmp_path, mflux):
    tensors, lora_layers = mflux
    lora_layers = {"targets": lora_layers["targets"][1:]}
    with pytest.raises(AssertionError, match="adapter and config disagree"):
        _convert(tmp_path, tensors, lora_layers)


def test_untransposed_factor_fails(tmp_path, mflux):
    tensors, lora_layers = mflux
    key = "transformer.transformer_blocks.2.attn.to_v.lora_A.weight"
    tensors = dict(tensors)
    tensors[key] = tensors[key].T.contiguous()
    with pytest.raises(AssertionError, match="to_v A"):
        _convert(tmp_path, tensors, lora_layers)


def _with_mflux100_extras(tensors, lora_layers):
    """The recipe adapter plus zero factors on the 40 extra mflux100 layers."""
    shapes = mflux_lora.base_shapes(MODEL)
    extras = mflux_lora.layer_set(shapes,
                                  "mflux100") - mflux_lora.layer_set(shapes)
    tensors, targets = dict(tensors), list(lora_layers["targets"])
    for name in extras:
        out_dim, in_dim = shapes[name]
        tensors[f"transformer.{name}.lora_A.weight"] = torch.zeros(16, in_dim)
        tensors[f"transformer.{name}.lora_B.weight"] = torch.zeros(out_dim, 16)
        targets.append({"module_path": name, "rank": 16, "alpha": 16})
    return tensors, {"targets": targets}


def test_mflux100_layer_set(tmp_path, mflux):
    shapes = mflux_lora.base_shapes(MODEL)
    assert len(mflux_lora.layer_set(shapes)) == 60
    assert len(mflux_lora.layer_set(shapes, "mflux100")) == 100
    full = _with_mflux100_extras(*mflux)
    out_state, _ = mflux_lora.load_diffusers(
        _convert(tmp_path, *full, "m100", layers="mflux100"))
    assert len(out_state) == 200
    with pytest.raises(AssertionError, match="vs recipe: 100 layers"):
        _convert(tmp_path, *full, "as_recipe")
    with pytest.raises(AssertionError, match="vs mflux100: 60 layers"):
        _convert(tmp_path, *mflux, "short", layers="mflux100")


def _forward(transformer, lora_dir, name, inputs):
    """Transformer output with one LoRA file loaded as the only adapter."""
    transformer.load_lora_adapter(str(lora_dir),
                                  weight_name=WEIGHTS,
                                  adapter_name=name)
    with torch.no_grad():
        out = transformer(**inputs, return_dict=False)[0]
    transformer.delete_adapters(name)
    return out


def _inputs(seed=0, side=16, n_txt=32):
    """A small klein input: side^2 image tokens, n_txt text tokens."""
    g = torch.Generator("cuda").manual_seed(seed)
    kw = {"device": "cuda", "dtype": torch.bfloat16, "generator": g}
    hh, ww = torch.meshgrid(torch.arange(side),
                            torch.arange(side),
                            indexing="ij")
    zeros = torch.zeros(side * side, dtype=torch.long)
    img_ids = torch.stack([zeros, hh.flatten(), ww.flatten(), zeros], -1)
    txt_ids = torch.zeros(n_txt, 4, dtype=torch.long)
    txt_ids[:, 3] = torch.arange(n_txt)
    return {
        "hidden_states": torch.randn(1, side * side, 128, **kw),
        "encoder_hidden_states": torch.randn(1, n_txt, 7680, **kw),
        "timestep": torch.tensor([0.6], device="cuda", dtype=torch.bfloat16),
        "img_ids": img_ids[None].cuda(),
        "txt_ids": txt_ids[None].cuda(),
        "guidance": None,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_forward_matches(tmp_path, mflux):
    from diffusers import Flux2Transformer2DModel  # pylint: disable=import-outside-toplevel
    tensors, lora_layers = mflux
    plain = _convert(tmp_path, tensors, lora_layers, "plain").parent
    halved = {
        k: v / 2 if k.endswith("lora_B.weight") else v
        for k, v in tensors.items()
    }
    doubled_alpha = {
        "targets": [
            dict(t, alpha=2 * t["rank"]) for t in lora_layers["targets"]
        ]
    }
    scaled = _convert(tmp_path, halved, doubled_alpha, "scaled").parent

    transformer = Flux2Transformer2DModel.from_pretrained(
        MODEL, subfolder="transformer", torch_dtype=torch.bfloat16).cuda()
    inputs = _inputs()
    with torch.no_grad():
        base = transformer(**inputs, return_dict=False)[0]
    ref = _forward(transformer, os.path.dirname(LORA), "h200", inputs)
    assert not torch.equal(ref, base), "LoRA had no effect"
    assert torch.equal(_forward(transformer, plain, "plain", inputs), ref)
    assert torch.equal(_forward(transformer, scaled, "scaled", inputs), ref)
