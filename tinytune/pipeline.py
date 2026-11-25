"""Overlap building a training step's graph with the GPU running the last one.

mflux's trainer (0.24.0, ``TrainingTrainer.train`` with checkpointing off)
ends every step with ``mx.eval(parameters, optimizer state)``, so the GPU
drains before the next step's graph exists. Building that graph (Python
forward plus MLX's backward) takes ~10 ms per step at 512^2 (#3 K4f 13:0x),
all of it GPU idle time. Its loss also draws the timestep with
``int(mx.random.randint(...))``, a sync that would wait for the GPU queue.

``pipeline_mflux_trainer`` swaps the ``mx`` that mflux's trainer module sees
for one where ``eval`` is ``mx.async_eval`` and a scalar ``randint`` runs on
the CPU stream. The step graph and every value stay the same: the CPU draw
of a keyed ``randint`` equals the GPU one (checked for the 20 first steps and
5000 seeds, #3), and the trainer still reads the loss before each update,
which now waits only for that step's forward.
"""
import mlx.core as mx
from mflux.models.common.training import trainer as mflux_trainer


class _CpuScalarRandom:
    """``mx.random`` with scalar ``randint`` on the CPU stream."""

    def __getattr__(self, name):
        return getattr(mx.random, name)

    @staticmethod
    def randint(low, high, shape=(), dtype=mx.int32, key=None):
        """A scalar draw goes to the CPU stream so ``int()`` skips the GPU."""
        stream = mx.cpu if len(shape) == 0 else None
        return mx.random.randint(low,
                                 high,
                                 shape=shape,
                                 dtype=dtype,
                                 key=key,
                                 stream=stream)


class _PipelinedMx:
    """``mlx.core`` as mflux's trainer module sees it when pipelined."""
    random = _CpuScalarRandom()
    eval = staticmethod(mx.async_eval)

    def __getattr__(self, name):
        return getattr(mx, name)


def pipeline_mflux_trainer(enabled):
    """Pipeline (or restore) mflux's training step loop."""
    mflux_trainer.mx = _PipelinedMx() if enabled else mx
