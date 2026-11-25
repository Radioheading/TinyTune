"""SmoothQuant scales: numpy (M5) against the h200 emulation definition.

Both compute in fp32; ``pow`` may differ by an ulp between numpy and torch,
so s must agree to relative 1e-6 (the #2 acceptance), not bitwise.
"""
import json
import pathlib

import numpy as np
import torch
from torch import nn

from emulation import smoothquant as emu
from tinytune import smooth

NAMES = ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_k",
         "transformer_blocks.0.attn.to_v", "transformer_blocks.0.ff.linear_out",
         "single_transformer_blocks.0.attn.to_out")


def _layers():
    rng = np.random.default_rng(0)
    weights, amax = {}, {}
    for i, name in enumerate(NAMES):
        k = 256 if i < 3 else 128
        w = (rng.standard_normal((64, k)) * 0.05).astype(np.float32)
        w[:, 5] *= 40.0  # an outlier input channel
        weights[name] = w
        amax[name] = rng.uniform(0.01, 30.0, k).astype(np.float32)
    for name in NAMES[1:3]:  # shared input: same recorded amax
        amax[name] = amax[NAMES[0]]
    return weights, amax


def test_scales_match_emulation():
    """Relative difference < 1e-6 for alpha 0, 0.5, 0.7; q/k/v share s."""
    weights, amax = _layers()
    linears = {}
    for name, w in weights.items():
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
        lin.weight.data = torch.from_numpy(w)
        linears[name] = lin
    amax_t = {n: torch.from_numpy(a) for n, a in amax.items()}
    for alpha in (0, 0.5, 0.7):
        ours = smooth.smooth_scales(weights, amax, alpha)
        ref = emu.smooth_scales(linears, amax_t, alpha)
        for name in NAMES:
            r = ref[name].numpy()
            assert np.max(np.abs(ours[name] - r) / r) < 1e-6, (name, alpha)
        assert ours[NAMES[0]] is ours[NAMES[1]] is ours[NAMES[2]]
        assert ours[NAMES[3]].min() >= smooth.S_MIN
        assert ours[NAMES[3]].max() <= smooth.S_MAX


def test_load_calibration_has_every_base_linear():
    """QX's calibration covers the 100 base linears with [in_features]."""
    root = pathlib.Path(__file__).parents[1] / "results/sq"
    with open(root / "base_linears.json", encoding="utf-8") as f:
        layers = json.load(f)["layers"]
    calib = smooth.load_calibration(str(root / "calib_can.safetensors"))
    assert sorted(calib) == sorted(l["name"] for l in layers)
    for layer in layers:
        amax = calib[layer["name"]]
        assert amax.dtype == np.float32
        assert amax.shape == (layer["in_features"],)
        assert np.all(amax > 0)
