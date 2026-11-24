"""Memory a yielded klein LoRA job can give back, and the cost to restore.

Builds the stock mflux klein-base training setup from a mflux-train config
and measures (#6, P2): the size of each component (transformer base / LoRA /
text encoder / VAE), the process footprint after dropping the encoders (only
needed to encode the dataset) and after releasing the transformer base
weights, the restore time, and whether the LoRA gradient after a restore is
bit-identical.

Usage: python benchmark/bench_offload.py CONFIG --stash-dir DIR --out OUT.json
"""
import argparse
import json
import os
import random
import time

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.training.dataset.batch import DataItem
from mflux.models.common.training.lora.target_injector import inject_lora_targets
from mflux.models.common.training.runner import TrainingRunner
from mflux.models.common.training.state.training_spec import TrainingSpec
from mflux.models.common.training.trainer import TrainingTrainer
from mflux.models.flux2.training_adapter.flux2_training_adapter import Flux2TrainingAdapter

from tinytune.sched.memory import WeightStash, drop_weights, frozen_parameters, nbytes, phys_footprint

GB = 1e9


def memory_state():
    """MLX active / cache and process footprint, in GB."""
    return {
        "active_gb": mx.get_active_memory() / GB,
        "cache_gb": mx.get_cache_memory() / GB,
        "footprint_gb": phys_footprint() / GB,
    }


def build(config):
    """Stock mflux klein-base LoRA setup with one encoded training item."""
    spec = TrainingSpec.resolve(config_path=config, resume_path=None)
    mx.random.seed(spec.seed)
    adapter = Flux2TrainingAdapter(model_config=ModelConfig.from_name(
        spec.model),
                                   quantize=spec.quantize,
                                   model_path=spec.model_path)
    inject_lora_targets(adapter.transformer(), spec.lora_layers.targets)
    data = spec.data[0]
    # pylint: disable-next=protected-access
    width, height = TrainingRunner._resolve_data_dimensions(
        training_spec=spec, image_path=data.image)
    latents, cond = adapter.encode_data(data_id=0,
                                        image_path=data.image,
                                        prompt=data.prompt,
                                        width=width,
                                        height=height,
                                        input_image_path=data.input_image)
    item = DataItem(data_id=0,
                    prompt=data.prompt,
                    image_path=data.image,
                    clean_latents=latents,
                    cond=cond,
                    width=width,
                    height=height)
    base_config = adapter.create_config(spec, width=width, height=height)
    adapter.freeze_base()
    TrainingTrainer._unfreeze_lora_layers(adapter.transformer())  # pylint: disable=protected-access
    adapter.transformer().gradient_checkpointing = bool(
        spec.gradient_checkpointing)
    return spec, adapter, item, base_config


def lora_grad(spec, adapter, item, base_config):
    """Evaluated LoRA gradient of one fixed draw: (seconds, flat grads)."""

    def loss_fn(_):
        return TrainingTrainer._single_example_loss(  # pylint: disable=protected-access
            adapter, spec, base_config, item, random.Random(0))

    transformer = adapter.transformer()
    start = time.perf_counter()
    _, grads = nn.value_and_grad(transformer, loss_fn)(None)
    mx.eval(grads)
    return time.perf_counter() - start, dict(tree_flatten(grads))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--stash-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    spec, adapter, item, base_config = build(args.config)
    model = adapter.model()
    sizes = {
        "transformer_frozen_gb":
            nbytes(frozen_parameters(model.transformer)) / GB,
        "transformer_lora_gb":
            nbytes(dict(tree_flatten(model.transformer.trainable_parameters())))
            / GB,
        "text_encoder_gb":
            nbytes(dict(tree_flatten(model.text_encoder.parameters()))) / GB,
        "vae_gb":
            nbytes(dict(tree_flatten(model.vae.parameters()))) / GB,
    }
    result = {
        "config": args.config,
        "quantize": spec.quantize,
        "sizes": sizes,
        "states": {}
    }
    lora_grad(spec, adapter, item, base_config)
    mx.clear_cache()
    result["states"]["setup"] = memory_state()

    for encoder in (model.text_encoder, model.vae):
        drop_weights(encoder, list(frozen_parameters(encoder)))
    result["states"]["encoders_dropped"] = memory_state()

    step_s, reference = lora_grad(spec, adapter, item, base_config)
    mx.clear_cache()
    result["step_s_before"] = step_s
    stash = WeightStash(model.transformer,
                        os.path.join(args.stash_dir, "transformer.safetensors"))
    result["stash_gb"] = stash.nbytes / GB

    restores, releases = [], []
    for _ in range(args.reps):
        start = time.perf_counter()
        stash.release()
        releases.append(time.perf_counter() - start)
        result["states"]["transformer_released"] = memory_state()
        start = time.perf_counter()
        stash.restore()
        restores.append(time.perf_counter() - start)
    result["release_s"] = releases
    result["restore_s"] = restores
    result["states"]["restored"] = memory_state()

    step_s, grads = lora_grad(spec, adapter, item, base_config)
    result["step_s_after"] = step_s
    result["grad_max_abs_diff"] = max(
        mx.max(
            mx.abs(grads[k].astype(mx.float32) -
                   reference[k].astype(mx.float32))).item() for k in reference)
    print(json.dumps(result, indent=1))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
