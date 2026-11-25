"""Steady-state step time of klein LoRA training with three base-linear arms.

Arms share one process and one model; the block linears are swapped by
replacing the blocks' leaf-module trees:
  A: stock mflux ``nn.Linear`` (fp32 input from the residual stream is
     promoted to an fp32 GEMM),
  B: ``bf16c`` (``tinytune.lora.Bf16BaseLinear``: bf16 GEMM, custom vjp),
  C: ``int8`` (``tinytune.lora.Int8BaseLinear``: W8A8G8),
  D / E: B / C with the single-stream ``to_out`` input fused,
  F: C with that and the q / k RMSNorm + RoPE fused
     (``tinytune.lora.set_fused_single_attention``),
  G: F with the double-stream blocks' q / k RMSNorm + RoPE and FF SwiGLUs
     also fused (``tinytune.lora.set_fused_double_blocks``),
  H: G plus LayerNorm + modulation and gated residuals
     (``tinytune.lora.set_fused_norm_mod``),
  I: H with the attention in bf16 (``tinytune.lora.set_bf16_attention``;
     changes numerics),
  J: C with every fusion (H plus the cast / LoRA-sum glue of the base
     linears in the int8 kernels, ``tinytune.lora.set_fusions``),
  K / L: C / H with the ``tinytune.lora.KEEP_BF16`` layers (double-stream
     ``ff.linear_out`` / ``ff_context.linear_out``, single-stream
     ``attn.to_out``; 30 of 100) as ``bf16c`` (#10 PI2 01:29, option (a)),
  M: J with bf16 attention (``int8_baseline.py --fused --bf16-attention``),
  N: M with the LoRA rank-16 products in the int8 GEMM epilogues
     (``tinytune.lora.set_lora_epilogue``, ``--lora-epilogue``),
  O: M with the whole backward evaluated at once instead of block by block
     (a step-loop change, not a model one),
  P: M with the single-stream projection read in place
     (``set_fused_single_attention(..., "unpack")``; the current
     ``int8_baseline.py --fused --bf16-attention``),
  Q: P with ``h = x @ A`` of each LoRA linear kept from the forward
     instead of recomputed in the backward (``tinytune.lora.set_keep_lora_h``).
  R: Q with ``x @ A`` / ``dY @ B.T`` computed in the quantize kernels
     (``tinytune.lora.set_lora_in_quant``).
  S: Q with mflux's step loop pipelined (``tinytune.pipeline``: the next
     step's graph is built while the GPU runs the last one; a step-loop
     change, use with ``--trainer-loop``).
  T: Q with the attention forward / backward of ``tinytune.ops.attn_bwd``
     (``tinytune.lora.set_own_attention_bwd``; bf16-level numerics change).
Only the block linears change between arms; embedders, modulation and the
final projection stay stock in every arm.
By default a step evaluates the backward block by block from the last
block (mflux's checkpointing order). ``--trainer-loop`` steps like
mflux's trainer with checkpointing off instead: read the loss (the
finiteness check), update, evaluate parameters and optimizer state; a
step's time is then from its start to the next step's start (the last one
to a final synchronize), so a pipelined step counts its GPU work, and each
phase records a hash of its final LoRA weights (equal hashes = bit-equal
training).
Each phase of ``--pattern`` first trains ``--heat`` seconds untimed with
its arm (so the GPU sits at its sustained clock, see M5 #1), then times
``--steps`` steps. Every step uses the same data item and noise seed and
restarts from the same LoRA weights. Wall-clock stamps per step let the
gpustat recording be summarized per phase. Each phase records its peak
memory and swap use; all arms' weights stay resident, so the peak includes
the other arms' weights.

Example: python benchmark/bench_three_arm.py CONFIG --out ab.json
"""
import argparse
import functools
import hashlib
import json
import random
import statistics
import subprocess
import time

import mlx.core as mx
from mlx import nn
from mlx import optimizers
from mlx.utils import tree_flatten, tree_unflatten
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.training.dataset.batch import DataItem
from mflux.models.common.training.lora.target_injector import inject_lora_targets
from mflux.models.common.training.runner import TrainingRunner
from mflux.models.common.training.state.training_spec import TrainingSpec
from mflux.models.common.training.trainer import TrainingTrainer
from mflux.models.flux2.training_adapter.flux2_edit_training_adapter import Flux2EditTrainingAdapter
from mflux.models.flux2.training_adapter.flux2_training_adapter import Flux2TrainingAdapter

from tinytune import lora
from tinytune import pipeline
from tinytune.sched.memory import drop_weights, frozen_parameters

# label -> (base linear kind or None for stock, fusions on top)
_ALL = ("swiglu", "norm_rope", "double", "norm_mod")
ARMS = {
    "A": (None, ()),
    "B": ("bf16c", ()),
    "C": ("int8", ()),
    "D": ("bf16c", ("swiglu",)),
    "E": ("int8", ("swiglu",)),
    "F": ("int8", ("swiglu", "norm_rope")),
    "G": ("int8", ("swiglu", "norm_rope", "double")),
    "H": ("int8", _ALL),
    "I": ("int8", _ALL + ("bf16_attention",)),
    "J": ("int8", _ALL + ("lora_linear",)),
    "K": ("int8keep", ()),
    "L": ("int8keep", _ALL),
    "M": ("int8", _ALL + ("lora_linear", "bf16_attention")),
    "N": ("int8", _ALL + ("lora_linear", "bf16_attention", "lora_epilogue")),
    "O": ("int8", _ALL + ("lora_linear", "bf16_attention", "one_eval")),
    "P": ("int8", _ALL + ("lora_linear", "bf16_attention", "unpack")),
    "Q": ("int8",
          _ALL + ("lora_linear", "bf16_attention", "unpack", "keep_lora_h")),
    "R": ("int8", _ALL + ("lora_linear", "bf16_attention", "unpack",
                          "keep_lora_h", "lora_in_quant")),
    "S": ("int8", _ALL +
          ("lora_linear", "bf16_attention", "unpack", "keep_lora_h", "pipeline")
         ),
    "T": ("int8", _ALL + ("lora_linear", "bf16_attention", "unpack",
                          "keep_lora_h", "own_attn_bwd")),
}


def convert(transformer, kind):
    """Convert the block linears to one arm's kind; returns the count."""
    if kind == "int8keep":
        return lora.convert_base_linears(
            transformer, "int8", keep=lora.KEEP_BF16) + (
                lora.convert_base_linears(transformer, "bf16c"))
    return lora.convert_base_linears(transformer, kind)


def set_arm_fusions(transformer, fusions):
    """Switch the ``tinytune.lora`` fusions named in ``fusions``."""
    single = ("unpack"
              if "unpack" in fusions else "swiglu_norm_rope" if "norm_rope"
              in fusions else "swiglu" if "swiglu" in fusions else None)
    lora.set_fused_single_attention(transformer, single)
    lora.set_fused_double_blocks(transformer, "double" in fusions)
    lora.set_fused_norm_mod(transformer, "norm_mod" in fusions)
    lora.set_bf16_attention(transformer, "bf16_attention" in fusions)
    lora.set_fused_lora_linears(transformer, "lora_linear" in fusions)
    lora.set_lora_epilogue(transformer, "lora_epilogue" in fusions)
    lora.set_keep_lora_h(transformer, "keep_lora_h" in fusions)
    lora.set_lora_in_quant(transformer, "lora_in_quant" in fusions)
    lora.set_own_attention_bwd(transformer, "own_attn_bwd" in fusions)
    pipeline.pipeline_mflux_trainer("pipeline" in fusions)


def _stamp():
    return time.strftime("%H:%M:%S") + f"{time.time() % 1:.3f}"[1:]


def _lora_hash(transformer):
    sha = hashlib.sha256()
    for _, p in tree_flatten(transformer.trainable_parameters()):
        sha.update(memoryview(p.view(mx.uint8)))
    return sha.hexdigest()[:16]


def _swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                         capture_output=True,
                         text=True,
                         check=True).stdout
    return float(out.split("used = ")[1].split("M")[0])


def load(config, item_index, checkpointing, drop_encoders):
    """Model with LoRA injected, one encoded data item and its loss setup.

    ``checkpointing`` None keeps the config's setting. ``drop_encoders``
    frees the text encoder and VAE weights once the item is encoded (the
    step never uses them).
    """
    spec = TrainingSpec.resolve(config_path=config, resume_path=None)
    mx.random.seed(spec.seed)
    cls = Flux2EditTrainingAdapter if spec.is_edit else Flux2TrainingAdapter
    adapter = cls(model_config=ModelConfig.from_name(spec.model),
                  quantize=spec.quantize,
                  model_path=spec.model_path)
    inject_lora_targets(adapter.transformer(), spec.lora_layers.targets)
    data = spec.data[item_index]
    width, height = TrainingRunner._resolve_data_dimensions(  # pylint: disable=protected-access
        training_spec=spec,
        image_path=data.image)
    latents, cond = adapter.encode_data(data_id=item_index,
                                        image_path=data.image,
                                        prompt=data.prompt,
                                        width=width,
                                        height=height,
                                        input_image_path=data.input_image)
    item = DataItem(data_id=item_index,
                    prompt=data.prompt,
                    image_path=data.image,
                    clean_latents=latents,
                    cond=cond,
                    width=width,
                    height=height)
    base = adapter.create_config(spec, width=width, height=height)
    adapter.freeze_base()
    TrainingTrainer._unfreeze_lora_layers(adapter.transformer())  # pylint: disable=protected-access
    if checkpointing is None:
        checkpointing = bool(spec.gradient_checkpointing)
    adapter.transformer().gradient_checkpointing = checkpointing
    if drop_encoders:
        model = adapter.model()
        for encoder in (model.text_encoder, model.vae):
            drop_weights(encoder, list(frozen_parameters(encoder)))
    return spec, adapter, base, item


def build_arm_trees(transformer, arms):
    """Leaf-module trees of every block for each base-linear kind used."""
    blocks = list(transformer.transformer_blocks) + list(
        transformer.single_transformer_blocks)
    stock = [b.leaf_modules() for b in blocks]
    trees = {None: stock}
    counts = {}
    for kind in sorted({ARMS[label][0] for label in arms} - {None}):
        for block, tree in zip(blocks, stock):
            block.update_modules(tree)
        counts[kind] = convert(transformer, kind)
        trees[kind] = [b.leaf_modules() for b in blocks]
    for block, tree in zip(blocks, stock):
        block.update_modules(tree)
    return blocks, trees, counts


def run(args):
    """Run the phases and return the result dict."""
    spec, adapter, base, item = load(args.config, args.item, args.checkpointing,
                                     args.drop_encoders)
    transformer = adapter.transformer()
    blocks, trees, counts = build_arm_trees(transformer, set(args.pattern))
    mx.eval(transformer.parameters())
    mx.clear_cache()
    lora0 = [(k, mx.array(v))
             for k, v in tree_flatten(transformer.trainable_parameters())]

    def loss_fn():
        return TrainingTrainer._single_example_loss(  # pylint: disable=protected-access
            adapter, spec, base, item, random.Random(args.seed))

    value_and_grad = nn.value_and_grad(model=adapter.model(), fn=loss_fn)

    def trainer_step(opt, pipelined):
        """Loss of one step as mflux's trainer runs it (checkpointing off)."""
        marks = [time.perf_counter()]
        loss, grads = value_and_grad()
        marks.append(time.perf_counter())
        assert bool(mx.isfinite(loss).item()), "non-finite loss"
        marks.append(time.perf_counter())
        opt.update(transformer, grads["transformer"])
        evaluate = mx.async_eval if pipelined else mx.eval
        evaluate(transformer.trainable_parameters(), opt.state)
        marks.append(time.perf_counter())
        # Host time of each part; pipelined, the last one only submits.
        parts = dict(
            zip(("build_s", "loss_wait_s", "update_s"),
                (b - a for a, b in zip(marks, marks[1:]))))
        return float(loss), parts

    def step(opt, one_eval):
        """Loss and the wall seconds of forward, backward and optimizer.

        The backward is evaluated block by block from the last one, as
        mflux's trainer does, or with ``one_eval`` all gradients at once.
        """
        marks = [time.perf_counter()]
        loss, grads = value_and_grad()
        mx.eval(loss)
        marks.append(time.perf_counter())
        if one_eval:
            mx.eval(grads)
        else:
            TrainingTrainer._evaluate_backward_in_block_order(loss, grads)  # pylint: disable=protected-access
        marks.append(time.perf_counter())
        opt.update(transformer, grads["transformer"])
        mx.eval(transformer.trainable_parameters(), opt.state)
        mx.synchronize()
        marks.append(time.perf_counter())
        parts = dict(
            zip(("fwd_s", "bwd_s", "opt_s"),
                (b - a for a, b in zip(marks, marks[1:]))))
        return float(loss), parts

    phases = []
    for label in args.pattern:
        kind, fusions = ARMS[label]
        for block, tree in zip(blocks, trees[kind]):
            block.update_modules(tree)
        set_arm_fusions(transformer, fusions)
        one_eval = "one_eval" in fusions
        if args.trainer_loop:
            run_step = functools.partial(trainer_step,
                                         pipelined="pipeline" in fusions)
        else:
            assert "pipeline" not in fusions, "pipeline needs --trainer-loop"
            run_step = functools.partial(step, one_eval=one_eval)
        transformer.update(tree_unflatten(lora0))
        opt = optimizers.AdamW(learning_rate=spec.optimizer.learning_rate)
        mx.reset_peak_memory()
        swap_start = _swap_used_mb()
        heat_start, heat_steps = time.perf_counter(), 0
        heat_wall = _stamp()
        while time.perf_counter() - heat_start < args.heat:
            run_step(opt)
            heat_steps += 1
        mx.synchronize()
        transformer.update(tree_unflatten(lora0))
        opt = optimizers.AdamW(learning_rate=spec.optimizer.learning_rate)
        steps = []
        for _ in range(args.steps):
            wall0, start = _stamp(), time.perf_counter()
            loss, parts = run_step(opt)
            steps.append({
                "total_s": time.perf_counter() - start,
                "start": start,
                "loss": loss,
                **parts, "wall0": wall0,
                "wall1": _stamp()
            })
        mx.synchronize()
        end = time.perf_counter()
        for s, nxt in zip(steps, [s["start"] for s in steps[1:]] + [end]):
            start = s.pop("start")
            if args.trainer_loop:
                s["total_s"] = nxt - start
        median = statistics.median(s["total_s"] for s in steps)
        phases.append({
            "arm": label,
            "peak_gb": mx.get_peak_memory() / 1e9,
            "active_gb": mx.get_active_memory() / 1e9,
            "swap_used_mb": [swap_start, _swap_used_mb()],
            "heat_steps": heat_steps,
            "heat_wall0": heat_wall,
            "steps": steps,
            "median_total_s": median,
            "lora_hash": _lora_hash(transformer)
        })
        print("PHASE",
              label,
              round(median, 4),
              "heat_steps",
              heat_steps,
              flush=True)
    per_arm = {}
    for p in phases:
        per_arm.setdefault(p["arm"], []).append(p["median_total_s"])
    mean = {k: statistics.mean(v) for k, v in per_arm.items()}
    return {
        "config": args.config,
        "pattern": args.pattern,
        "heat_s": args.heat,
        "checkpointing": adapter.transformer().gradient_checkpointing,
        "drop_encoders": args.drop_encoders,
        "converted": counts,
        "latent_shape": list(item.clean_latents.shape),
        "mlx": mx.__version__,
        "phases": phases,
        "per_arm_median_s": per_arm,
        "baseline_arm": args.pattern[0],
        "speedup_vs_baseline": {
            k: mean[args.pattern[0]] / v for k, v in mean.items()
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--pattern", default="ABCCBA")
    parser.add_argument("--heat", type=float, default=60.0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--item", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-checkpointing",
                        dest="checkpointing",
                        action="store_false",
                        default=None)
    parser.add_argument("--drop-encoders", action="store_true")
    parser.add_argument("--trainer-loop",
                        action="store_true",
                        help="Step like mflux's trainer (see the docstring).")
    args = parser.parse_args()
    result = run(args)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("RESULT", json.dumps(result["speedup_vs_baseline"]), flush=True)


if __name__ == "__main__":
    main()
