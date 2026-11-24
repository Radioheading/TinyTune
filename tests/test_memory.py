"""WeightStash keeps trainable parameters and restores outputs bit-exactly."""
import mlx.core as mx
from mlx import nn

from tinytune.sched.memory import WeightStash, frozen_parameters


def _model():
    model = nn.Sequential(nn.Linear(64, 128), nn.Linear(128, 32))
    model.freeze()
    model.layers[1].unfreeze(keys=["bias"])
    return model


def test_release_restore_roundtrip(tmp_path):
    mx.random.seed(0)
    model = _model()
    x = mx.random.normal((4, 64))
    before = model(x)
    trainable = model.layers[1].bias
    stash = WeightStash(model, str(tmp_path / "w.safetensors"))
    assert set(stash.keys) == set(frozen_parameters(model))
    assert "layers.1.bias" not in stash.keys

    stash.release()
    assert all(v.size == 0 for v in frozen_parameters(model).values())
    assert model.layers[1].bias is trainable

    stash.restore()
    assert mx.array_equal(model(x), before)
