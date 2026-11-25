"""LoRA + optimizer state on disk for the kill/restart and full-release arms.

Baseline B releases every GPU allocation at a step boundary: the frozen base
via ``WeightStash``, the LoRA weights and AdamW moments through this module.
Baseline A kills the trainer at the request and reloads the newest checkpoint
on restart. Both paths use the same flat safetensors file.
"""
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from tinytune.sched.memory import drop_weights

LORA = "lora."
OPT = "opt."


def save_state(path, transformer, optimizer):
    """Write the LoRA parameters and optimizer state to one safetensors file."""
    arrays = {}
    for key, value in tree_flatten(transformer.trainable_parameters()):
        arrays[LORA + key] = value
    for key, value in tree_flatten(optimizer.state):
        arrays[OPT + key] = value
    tmp = Path(str(path) + ".tmp.safetensors")
    mx.save_safetensors(str(tmp), arrays)
    tmp.replace(path)


def load_state(path, transformer, optimizer):
    """Restore what ``save_state`` wrote and evaluate it."""
    arrays = mx.load(str(path))
    transformer.update(
        tree_unflatten([(key[len(LORA):], value)
                        for key, value in arrays.items()
                        if key.startswith(LORA)]))
    optimizer.state = tree_unflatten([(key[len(OPT):], value)
                                      for key, value in arrays.items()
                                      if key.startswith(OPT)])
    mx.eval(transformer.trainable_parameters(), optimizer.state)


def drop_trainable(transformer, optimizer):
    """Drop the LoRA weights and the optimizer state from memory."""
    keys = [key for key, _ in tree_flatten(transformer.trainable_parameters())]
    drop_weights(transformer, keys)
    optimizer.state = {}
