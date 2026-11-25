"""SmoothQuant scales for the W8A8G8 base linears (E7, #10).

Per base linear, one smoothing vector over input channels,
``s_j = max|X_j|^alpha / max|W_j|^(1 - alpha)`` clipped to [1e-2, 1e2];
the weight is quantized as ``W * s`` and the activation as ``x / s``.
Linears that read the same input share one ``s`` (``max|W_j|`` over the
concatenated weights), so one quantized ``x`` can feed all of them.
``alpha = 0`` is taken to mean no smoothing (``s = 1``), the naive format.
"""
import collections

import torch
from torch import nn

S_MIN, S_MAX = 1e-2, 1e2
# Linears of a FLUX.2 double-stream block that read the same input.
SHARED_INPUTS = (("attn.to_q", "attn.to_k", "attn.to_v"),
                 ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"))


def base_linears(transformer):
    """{name: nn.Linear} of the transformer blocks, LoRA layers excluded."""
    found = {}
    for prefix in ("transformer_blocks", "single_transformer_blocks"):
        for name, m in getattr(transformer, prefix).named_modules():
            if type(m) is nn.Linear and "lora_" not in name:  # pylint: disable=unidiomatic-typecheck
                found[f"{prefix}.{name}".replace(".base_layer", "")] = m
    return found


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


class InputAbsMax:
    """Records the running per-channel max |x| of each linear's input."""

    def __init__(self, linears):
        self.amax = collections.defaultdict(lambda: None)
        self.handles = [
            m.register_forward_pre_hook(self._hook(name))
            for name, m in linears.items()
        ]

    def _hook(self, name):

        def record(_, args):
            x = args[0].detach()
            cur = x.abs().reshape(-1, x.shape[-1]).amax(0).float()
            prev = self.amax[name]
            self.amax[name] = cur if prev is None else torch.maximum(prev, cur)

        return record

    def remove(self):
        for h in self.handles:
            h.remove()


def smooth_scales(linears, amax_x, alpha):
    """{name: s} for every linear; shared inputs get one s."""
    scales = {}
    for group in input_groups(list(linears)):
        if alpha == 0:
            s = torch.ones_like(amax_x[group[0]])
        else:
            w_max = torch.stack([
                linears[n].weight.detach().abs().amax(0).float() for n in group
            ]).amax(0)
            s = (amax_x[group[0]].pow(alpha) / w_max.pow(1 - alpha)).clamp(
                S_MIN, S_MAX)
        for n in group:
            scales[n] = s
    return scales
