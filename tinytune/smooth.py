"""SmoothQuant scales for the W8A8G8 base linears (E7, issue #10).

Same definition as the h200 emulation (``emulation/smoothquant.py``): per
base linear one vector over input channels,
``s_j = max|X_j|^alpha / max|W_j|^(1 - alpha)`` in fp32, clipped to
[1e-2, 1e2]. The weight is quantized as ``W * s`` (per output channel), the
activation as ``x / s`` (per token), and dX gets ``1 / s`` per column in the
GEMM epilogue. Linears that read the same input share one ``s``, with
``max|W_j|`` over their concatenated weights. ``alpha = 0`` means no
smoothing (``s = 1``).

Names are the diffusers / emulation module names
(``transformer_blocks.0.attn.to_q``), as stored in the h200 calibration file.
"""
import mlx.core as mx
import numpy as np

S_MIN, S_MAX = 1e-2, 1e2
# Linears of a FLUX.2 double-stream block that read the same input.
SHARED_INPUTS = (("attn.to_q", "attn.to_k", "attn.to_v"),
                 ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"))


def input_groups(names):
    """Partition linear names into groups that share an input."""
    groups = []
    for name in names:
        for members in SHARED_INPUTS:
            if name.endswith("." + members[0]):
                block = name[:-len(members[0])]
                groups.append([block + m for m in members])
    grouped = {n for g in groups for n in g}
    return groups + [[n] for n in names if n not in grouped]


def smooth_scales(weights, amax_x, alpha):
    """{name: fp32 s [K]} from ``weights`` {name: [N, K]} and input amax."""
    return smooth_scales_from_amax(
        {
            n: np.abs(np.asarray(w, dtype=np.float32)).max(0)
            for n, w in weights.items()
        }, amax_x, alpha)


def smooth_scales_from_amax(amax_w, amax_x, alpha):
    """``smooth_scales`` from per-input-channel ``max|W_j|`` {name: [K]}."""
    scales = {}
    for group in input_groups(list(amax_w)):
        k = amax_w[group[0]].shape[0]
        if alpha == 0:
            s = np.ones(k, dtype=np.float32)
        else:
            w_max = np.max([amax_w[n] for n in group], axis=0)
            x_max = np.asarray(amax_x[group[0]], dtype=np.float32)
            s = np.clip(
                np.power(x_max, np.float32(alpha)) /
                np.power(w_max, np.float32(1 - alpha)), S_MIN,
                S_MAX).astype(np.float32)
        for n in group:
            scales[n] = s
    return scales


def load_calibration(path):
    """{name: fp32 max|X_j|} from an h200 ``calib_*.safetensors`` (#10)."""
    return {n: np.array(a, dtype=np.float32) for n, a in mx.load(path).items()}
