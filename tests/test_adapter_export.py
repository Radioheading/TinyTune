"""The preview adapter of an int8 + fused trainer is a plain mflux LoRA file.

``Trainer(adapter_every=N)`` writes it with mflux's own ``save_lora_adapter``,
which finds each train LoRA through ``TrainingUtil.get_train_lora``. After the
int8 conversion and the fusions the layer is a ``FusedLoRAInt8Linear`` (a
``LoRALinear`` subclass) that still holds ``lora_A`` / ``lora_B``, so the file
must load into a stock bf16 transformer with the tensors bit for bit equal.
"""
from types import SimpleNamespace

import mlx.core as mx
from mlx import nn
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.flux2.training_adapter.flux2_base_training_adapter import (
    Flux2BaseTrainingAdapter)
from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping

from tinytune import lora

DIM = 256  # one int8 GEMM tile in each direction


class _Block(nn.Module):

    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(DIM, DIM, bias=False)


class _Transformer(nn.Module):

    def __init__(self):
        super().__init__()
        self.transformer_blocks = [_Block()]


def _with_train_lora(transformer):
    layer = LoRALinear.from_linear(transformer.transformer_blocks[0].attn.to_q,
                                   r=16)
    layer._mflux_lora_role = "train"  # pylint: disable=protected-access
    transformer.transformer_blocks[0].attn.to_q = layer
    return layer


def test_int8_fused_adapter_loads_into_stock_mflux(tmp_path):
    """Saved from the fused int8 layer, loaded into bf16: same A and B."""
    mx.random.seed(0)
    trained = _Transformer()
    layer = _with_train_lora(trained)
    layer.lora_B = mx.random.normal(layer.lora_B.shape).astype(mx.bfloat16)
    layer.linear = lora.Int8BaseLinear(layer.linear)
    layer.__class__ = lora.FusedLoRAInt8Linear

    targets = [
        SimpleNamespace(module_path="transformer_blocks.{block}.attn.to_q",
                        blocks=SimpleNamespace(get_blocks=lambda: [0]))
    ]
    adapter = SimpleNamespace(
        _flux2=SimpleNamespace(transformer=trained),
        _append_train_lora_weights=(
            Flux2BaseTrainingAdapter._append_train_lora_weights))  # pylint: disable=protected-access
    path = tmp_path / "adapter.safetensors"
    Flux2BaseTrainingAdapter.save_lora_adapter(
        adapter,
        path=path,
        training_spec=SimpleNamespace(
            lora_layers=SimpleNamespace(targets=targets), model="test"))

    stock = _Transformer()
    LoRALoader.load_and_apply_lora(lora_mapping=Flux2LoRAMapping.get_mapping(),
                                   transformer=stock,
                                   lora_paths=[str(path)],
                                   lora_scales=[1.0],
                                   role="train",
                                   bake_lora=False)
    loaded = stock.transformer_blocks[0].attn.to_q
    assert isinstance(loaded, LoRALinear), type(loaded)
    assert mx.array_equal(loaded.lora_A, layer.lora_A).item()
    assert mx.array_equal(loaded.lora_B, layer.lora_B).item()
