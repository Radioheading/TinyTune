"""Release and restore the frozen weights of a yielded training job.

Under a 24 GB budget the LLM server needs ~19.5 GiB while it answers, so a
yielded training job must give its base weights back. The frozen weights are
written once to a safetensors file; releasing replaces them with empty arrays
so MLX frees their buffers, restoring reads the file back (from the page cache
when it is still warm).
"""
import ctypes
import os
import time

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
_RUSAGE_INFO_V2 = 2
# struct rusage_info_v2: a 16-byte uuid, then uint64 fields; the 8th is
# ri_phys_footprint.
_PHYS_FOOTPRINT_OFFSET = 16 + 7 * 8


def phys_footprint(pid=None):
    """Physical footprint of a process in bytes (what jetsam counts)."""
    buf = ctypes.create_string_buffer(512)
    rc = _LIBPROC.proc_pid_rusage(pid or os.getpid(), _RUSAGE_INFO_V2, buf)
    # A process that exits between the pid's discovery and this call fails the
    # query; the caller samples a tree, where that is a process just gone.
    if rc != 0:
        return 0
    raw = buf.raw[_PHYS_FOOTPRINT_OFFSET:_PHYS_FOOTPRINT_OFFSET + 8]
    return int.from_bytes(raw, "little")


def wait_released(footprint, before, *, min_drop, timeout=0.5, poll=0.02):
    """Wait until ``footprint()`` is ``min_drop`` bytes below ``before`` and has
    stopped falling, or ``timeout`` s; returns the seconds waited.

    A release request returns before the process's physical footprint falls
    (about 0.25 s on M5 Max, #6), so a trainer resumed at once would hold its
    memory while the other process still does. The settle takes 0.08-0.33 s
    measured, so waiting longer than 0.5 s only delays the trainer.
    """
    start = time.monotonic()
    last = footprint()
    while time.monotonic() - start < timeout:
        time.sleep(poll)
        now = footprint()
        if before - now >= min_drop and last - now < 64 << 20:
            break
        last = now
    return time.monotonic() - start


def frozen_parameters(module):
    """Flat {name: array} of the parameters that are not trainable."""
    trainable = {k for k, _ in tree_flatten(module.trainable_parameters())}
    return {
        k: v for k, v in tree_flatten(module.parameters()) if k not in trainable
    }


def nbytes(arrays):
    """Total bytes of a flat {name: array} dict."""
    return sum(v.nbytes for v in arrays.values())


def drop_weights(module, keys):
    """Replace the named parameters with empty arrays and free their memory."""
    empty = mx.zeros((0,), dtype=mx.bfloat16)
    module.update(tree_unflatten([(k, empty) for k in keys]))
    mx.clear_cache()


class WeightStash:
    """Frozen weights of one module, kept on disk so they can leave memory."""

    def __init__(self, module, path):
        self.module = module
        self.path = path
        weights = frozen_parameters(module)
        self.keys = list(weights)
        self.nbytes = nbytes(weights)
        mx.save_safetensors(path, weights)

    def release(self):
        """Drop the frozen weights from memory; `restore` brings them back."""
        drop_weights(self.module, self.keys)

    def restore(self):
        """Load the frozen weights back from disk."""
        weights = mx.load(self.path)
        assert set(weights) == set(self.keys), f"{self.path} does not match"
        self.module.update(tree_unflatten(list(weights.items())))
        mx.eval(self.module.parameters())
