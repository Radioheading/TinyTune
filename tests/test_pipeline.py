"""Tests for tinytune.pipeline (the pipelined mflux step loop)."""
import random

import mlx.core as mx
from mflux.models.common.training import trainer as mflux_trainer

from tinytune import pipeline


def test_scalar_randint_on_cpu_matches_gpu():
    """The CPU draw of mflux's timestep equals the GPU one, seed by seed."""
    rng = random.Random(0)
    pipeline.pipeline_mflux_trainer(True)
    try:
        for _ in range(200):
            key = mx.random.key(rng.randint(0, 2**32 - 1))
            cpu = mflux_trainer.mx.random.randint(low=0,
                                                  high=290,
                                                  shape=[],
                                                  key=key)
            gpu = mx.random.randint(low=0, high=290, shape=[], key=key)
            assert int(cpu) == int(gpu)
    finally:
        pipeline.pipeline_mflux_trainer(False)


def test_switch():
    """Enabled, the trainer's eval is async; disabled, the module is mx."""
    pipeline.pipeline_mflux_trainer(True)
    assert mflux_trainer.mx.eval is mx.async_eval
    assert mflux_trainer.mx.float32 == mx.float32
    shaped = mflux_trainer.mx.random.randint(0, 9, shape=[3])
    assert shaped.shape == (3,)
    pipeline.pipeline_mflux_trainer(False)
    assert mflux_trainer.mx is mx
