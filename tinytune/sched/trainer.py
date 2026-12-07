"""klein-base LoRA trainer with cooperative yield points.

One process serves a whole preemption run: the driver writes ``MODE``
(``none`` / ``block`` / ``step``) and ``ARM`` between arms, and the request
proxy raises ``REQ_FLAG``. ``checkpoint()`` runs after every block eval in
``block`` mode and after a whole optimizer step in ``step`` mode; in ``none``
mode the trainer never yields. Every checkpoint acknowledges through
``YieldGate`` so the proxy can start prefill.

With ``--stash-dir`` the frozen transformer weights are released while yielded
and restored before the step continues (``WeightStash``), for the 24 GB budget.
``--base int8`` swaps the block linears for W8A8G8 (``tinytune.lora``), which
halves the frozen weights the stash holds; ``--fused`` adds every elementwise
fusion on top.
The text encoder and VAE are dropped after the data is encoded: the step needs
only the precomputed latents and prompt embeddings.

Elastic memory: ``tier`` in CONTROL picks how much memory a ``block`` step
takes. ``small`` is the segmented step above (block inputs only, every block
recomputed in its backward). ``big`` is the stock graph without gradient
checkpointing, for when the LLM server is fully released; it checks the flag
after the forward and after every block's gradients, and a flag there drops
the step (its activations do not fit beside a restored server), clears MLX's
cache and only then yields and acknowledges. ``--big-kernels fo`` also
switches the big tier to TinyTune's full kernels (single-stream projection
unpacked, LoRA h kept, bf16 attention with its own flash backward); the small
tier keeps the default (``g3``) kernels.

usage: trainer.py CONFIG RUN_DIR [--seconds S] [--max-steps N] [--warm-steps N]
                  [--stash-dir D] [--base stock|int8] [--fused]
Writes RUN/trainer.jsonl; reads RUN/{CONTROL,STOP,REQ_FLAG}; writes TRAIN_READY.
CONTROL is a JSON {"mode": none|block|step, "arm": str, "tier": small|big}.
"""
import argparse
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx import nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.latent_creator.latent_creator import LatentCreator
from mflux.models.common.training.dataset.batch import DataItem
from mflux.models.common.training.lora.target_injector import inject_lora_targets
from mflux.models.common.training.runner import TrainingRunner
from mflux.models.common.training.state.training_spec import TrainingSpec
from mflux.models.common.training.trainer import TrainingTrainer
from mflux.models.flux2.training_adapter.flux2_training_adapter import (
    Flux2TrainingAdapter,)

from tinytune import lora
from tinytune.sched.checkpoint import drop_trainable, load_state, save_state
from tinytune.sched.gate import YieldGate
from tinytune.sched.memory import (
    WeightStash,
    drop_weights,
    frozen_parameters,
    phys_footprint,
)

GB = 1e9
TIERS = ("small", "big")


class StepAborted(Exception):
    """A flag reached a big-tier step; the argument names the yield point."""


FLAG, CONTROL, READY, STOP = "REQ_FLAG", "CONTROL", "TRAIN_READY", "STOP"


def swap_usage():
    """`vm.swapusage` as a one-line string."""
    return subprocess.run(["sysctl", "-n", "vm.swapusage"],
                          capture_output=True,
                          text=True,
                          check=True).stdout.strip()


class Trainer:
    """Segmented klein LoRA step with a switchable yield policy."""

    def __init__(self,
                 config,
                 run_dir,
                 warm_steps,
                 stash_dir,
                 *,
                 check_grads=False,
                 checkpoint_every=0,
                 resume=False,
                 base="stock",
                 fused=False,
                 cache_limit_gb=None,
                 adapter_every=0,
                 big_kernels="g3",
                 big_any_mode=False,
                 max_items=4):
        assert base in ("stock", "int8"), f"unknown base {base}"
        assert base == "int8" or not fused, "the fusions need the int8 base"
        self.run_dir = Path(run_dir)
        self.check_grads = check_grads
        self.checkpoint_every = checkpoint_every
        self.adapter_every = adapter_every
        self.resume = resume
        self.step_index = 0
        self.ckpt_path = self.run_dir / "ckpt.safetensors"
        self.release_path = self.run_dir / "release_all.safetensors"
        self.log = open(  # pylint: disable=consider-using-with
            self.run_dir / "trainer.jsonl",
            "a",
            buffering=1)
        self.gate = YieldGate(self.run_dir)
        self.warm_steps = warm_steps
        self.peak_footprint = 0
        self.step_s = []
        self.tier = "small"
        assert big_kernels in ("g3", "fo"), (
            f"unknown big kernels {big_kernels}")
        assert big_kernels == "g3" or fused, "the fo kernels need --fused"
        self.big_kernels = big_kernels
        # The tradeoff run (goal_1127 §1.3) keeps one step graph (big tier)
        # in every arm and changes only where the trainer yields.
        self.big_any_mode = big_any_mode
        # Training images used (0: all); the preemption runs use the first 4.
        self.max_items = max_items
        self._build(config, stash_dir, base, fused)
        if cache_limit_gb is not None:
            # Freed step buffers otherwise stay in MLX's cache between steps
            # (3.6-4.1 GB at the int8 step, #6), counted in the footprint.
            mx.set_cache_limit(int(cache_limit_gb * GB))
        if self.resume:
            started = time.time()
            assert self.ckpt_path.exists(), f"no checkpoint at {self.ckpt_path}"
            load_state(self.ckpt_path, self.transformer, self.optimizer)
            self.step_index = json.loads(
                (self.run_dir / "ckpt.json").read_text())["step"]
            self.event("resume", s=time.time() - started, step=self.step_index)

    def event(self, kind, **fields):
        self.log.write(
            json.dumps({
                "kind": kind,
                "wall": time.time(),
                **fields
            }) + "\n")

    def _build(self, config, stash_dir, base, fused):
        t0 = time.time()
        mx.reset_peak_memory()
        spec = TrainingSpec.resolve(config_path=config, resume_path=None)
        mx.random.seed(spec.seed)
        self.spec = spec
        self.adapter = Flux2TrainingAdapter(model_config=ModelConfig.from_name(
            spec.model),
                                            quantize=spec.quantize,
                                            model_path=spec.model_path)
        if spec.low_ram:
            # pylint: disable-next=protected-access
            TrainingRunner._apply_low_ram_tiling(self.adapter.model())
        inject_lora_targets(self.adapter.transformer(),
                            spec.lora_layers.targets)
        self._stage("load")
        # Freed encoder activations would otherwise stay in MLX's buffer cache
        # on top of the encoder weights: 5.6 GB, the trainer's start-up peak
        # (12.3 GB footprint, #6). Encoding runs once, so going without the
        # cache costs little.
        cache_limit = mx.set_cache_limit(0)
        self.items = []
        for i, data in enumerate(spec.data[:self.max_items or None]):
            # pylint: disable-next=protected-access
            width, height = TrainingRunner._resolve_data_dimensions(
                training_spec=spec, image_path=data.image)
            clean, cond = self.adapter.encode_data(
                data_id=i,
                image_path=data.image,
                prompt=data.prompt,
                width=width,
                height=height,
                input_image_path=data.input_image)
            mx.eval(clean, cond["prompt_embeds"])
            self.items.append(
                DataItem(data_id=i,
                         prompt=data.prompt,
                         image_path=data.image,
                         clean_latents=clean,
                         cond=cond,
                         width=width,
                         height=height))
        mx.set_cache_limit(cache_limit)
        self._stage("encode")
        self.base = self.adapter.create_config(self.spec,
                                               width=self.items[0].width,
                                               height=self.items[0].height)
        _ = self.base.scheduler
        self.adapter.freeze_base()
        # pylint: disable-next=protected-access
        TrainingTrainer._unfreeze_lora_layers(self.adapter.transformer())
        self.transformer = self.adapter.transformer()
        self.transformer.gradient_checkpointing = bool(
            spec.gradient_checkpointing)
        self.optimizer = optim.AdamW(learning_rate=spec.optimizer.learning_rate)
        model = self.adapter.model()
        for encoder in (model.text_encoder, model.vae):
            drop_weights(encoder, list(frozen_parameters(encoder)))
        self._stage("drop_encoders")
        if base == "int8":
            # After the encoders are gone, so that the bf16 and int8 copies of
            # the base never meet them in memory (24 GB budget at start-up).
            mx.clear_cache()
            lora.convert_base_linears(self.transformer, "int8")
            lora.set_fusions(self.transformer, fused)
            self._stage("convert")
        self.stash = None
        if stash_dir:
            self.stash = WeightStash(
                model.transformer,
                str(Path(stash_dir) / "transformer.safetensors"))
        self._stage("stash")
        mx.clear_cache()
        self.event("setup",
                   s=time.time() - t0,
                   low_ram=spec.low_ram,
                   quantize=spec.quantize,
                   base=base,
                   fused=fused,
                   items=len(self.items),
                   active_gb=mx.get_active_memory() / GB,
                   cache_gb=mx.get_cache_memory() / GB,
                   footprint_gb=self._footprint(),
                   stash_gb=(self.stash.nbytes / GB if self.stash else 0.0),
                   swap=swap_usage())
        self.stock_vg = nn.value_and_grad(
            model=self.adapter.model(),
            fn=lambda item, key: TrainingTrainer._single_example_loss(  # pylint: disable=protected-access
                self.adapter, self.spec, self.base, item, random.Random(key)))

    def _stage(self, name):
        """Log footprint and MLX peak of one start-up stage, then reset it."""
        mx.synchronize()
        self.event("setup_stage",
                   stage=name,
                   footprint_gb=self._footprint(),
                   active_gb=mx.get_active_memory() / GB,
                   cache_gb=mx.get_cache_memory() / GB,
                   mlx_peak_gb=mx.get_peak_memory() / GB)
        mx.reset_peak_memory()

    def _footprint(self):
        footprint = phys_footprint() / GB
        self.peak_footprint = max(self.peak_footprint, footprint)
        return footprint

    def _control(self):
        path = self.run_dir / CONTROL
        if not path.exists():
            return "none", "", "small"
        control = json.loads(path.read_text())
        tier = control.get("tier", "small")
        assert tier in TIERS, f"unknown tier {tier}"
        return control["mode"], control["arm"], tier

    def set_tier(self, tier):
        """Switch the memory tier between steps; the cache goes either way."""
        if tier == self.tier:
            return
        before = self._footprint()
        self.tier = tier
        self.transformer.gradient_checkpointing = (tier == "small" and bool(
            self.spec.gradient_checkpointing))
        if self.big_kernels == "fo":
            # The single-stream projection read in place, h = x @ A kept for
            # the backward, bf16 attention (a numerics change) with the
            # attentions' own flash backward (attn_bwd).
            big = tier == "big"
            lora.set_fused_single_attention(
                self.transformer, "unpack" if big else "swiglu_norm_rope")
            lora.set_keep_lora_h(self.transformer, big)
            lora.set_bf16_attention(self.transformer, big)
            lora.set_own_attention_bwd(self.transformer, big)
        mx.clear_cache()
        self.event("tier",
                   tier=tier,
                   footprint_before_gb=before,
                   footprint_gb=self._footprint())

    def abort_if_flagged(self, where):
        """Big tier: drop the step at a yield point if a request is flagged."""
        if self.gate.flagged():
            raise StepAborted(where)

    def drop_step(self, where, mode, arm, start):
        """After an aborted big step: free its buffers, then yield."""
        before = self._footprint()
        mx.clear_cache()
        self.event("abort",
                   where=where,
                   arm=arm,
                   lost_s=time.time() - start,
                   footprint_before_gb=before,
                   footprint_gb=self._footprint())
        self.checkpoint(where, mode, arm)

    def checkpoint(self, where, mode, arm):
        """Yield at a block/step boundary if the proxy raised the flag."""
        timings = {
            "release_s": 0.0,
            "restore_s": 0.0,
            "state_save_s": 0.0,
            "base_release_s": 0.0,
            "base_restore_s": 0.0,
            "state_load_s": 0.0
        }

        def release():
            started = time.time()
            if mode == "release_all":
                assert self.stash is not None, "release_all needs --stash-dir"
                step = time.time()
                save_state(self.release_path, self.transformer, self.optimizer)
                timings["state_save_s"] = time.time() - step
                step = time.time()
                self.stash.release()
                timings["base_release_s"] = time.time() - step
                drop_trainable(self.transformer, self.optimizer)
                mx.clear_cache()
            elif self.stash is not None:
                self.stash.release()
            timings["release_s"] = time.time() - started

        def restore():
            started = time.time()
            if mode == "release_all":
                step = time.time()
                self.stash.restore()
                timings["base_restore_s"] = time.time() - step
                step = time.time()
                load_state(self.release_path, self.transformer, self.optimizer)
                timings["state_load_s"] = time.time() - step
            elif self.stash is not None:
                self.stash.restore()
            timings["restore_s"] = time.time() - started

        record = self.gate.checkpoint(on_yield=release, on_resume=restore)
        if record is None:
            pause = self.gate.throttle_s()
            if pause:
                time.sleep(pause)
        else:
            seen, resumed = record
            self.event("yield",
                       where=where,
                       mode=mode,
                       arm=arm,
                       seen=seen,
                       resumed=resumed,
                       paused_s=resumed - seen,
                       stash=self.stash is not None,
                       **timings)

    def sample(self, item, seed):
        config = self.adapter.create_config(self.spec,
                                            width=item.width,
                                            height=item.height)
        config._scheduler = self.base.scheduler  # pylint: disable=protected-access
        rng = random.Random(seed)
        ts, ns = rng.randint(0, 2**32 - 1), rng.randint(0, 2**32 - 1)
        low = int(self.spec.training_loop.timestep_low)
        high = int(config.num_inference_steps if self.spec.training_loop.
                   timestep_high is
                   None else self.spec.training_loop.timestep_high)
        timestep = int(
            mx.random.randint(low=low,
                              high=high,
                              shape=[],
                              key=mx.random.key(ts)))
        noise = mx.random.normal(shape=item.clean_latents.shape,
                                 dtype=config.precision,
                                 key=mx.random.key(ns))
        latents = LatentCreator.add_noise_by_interpolation(
            clean=item.clean_latents,
            noise=noise,
            sigma=config.scheduler.sigmas[timestep])
        return config, timestep, noise, latents

    def block_vjp(self, block, kwargs, names, cotangents):
        flat = tree_flatten(block.trainable_parameters())
        keys = [key for key, _ in flat]
        params = [value for _, value in flat]

        def fn(*args):
            block.update(tree_unflatten(list(zip(keys, args[len(names):]))))
            out = block(**{**kwargs, **dict(zip(names, args[:len(names)]))})
            return list(out) if isinstance(out, (tuple, list)) else [out]

        _, grads = mx.vjp(fn, [kwargs[name] for name in names] + params,
                          cotangents)
        block.update(tree_unflatten(list(zip(keys, params))))
        return grads[:len(names)], list(zip(keys, grads[len(names):]))

    def seg_step(self, item, seed, mode, arm, *, apply=True):
        """Stock math as block segments, yielding after every block eval."""
        config, timestep, noise, latents = self.sample(item, seed)
        cond = item.cond
        dtype = latents.dtype
        ts = config.scheduler.timesteps[timestep]
        ts = (mx.full((latents.shape[0],), ts, dtype=dtype)
              if not isinstance(ts, mx.array) or ts.ndim == 0 else
              ts.astype(dtype))
        ts = ts * mx.where(mx.max(ts) <= 1.0, 1000.0, 1.0).astype(dtype)
        temb = self.transformer.time_guidance_embed(ts, None).astype(
            ModelConfig.precision)
        hidden = self.transformer.x_embedder(latents)
        encoder = self.transformer.context_embedder(cond["prompt_embeds"])
        image_ids = cond["img_ids"][0] if cond["img_ids"].ndim == 3 else cond[
            "img_ids"]
        text_ids = cond["text_ids"][0] if cond["text_ids"].ndim == 3 else cond[
            "text_ids"]
        image_rotary = self.transformer.pos_embed(image_ids)
        text_rotary = self.transformer.pos_embed(text_ids)
        rotary = (mx.concatenate([text_rotary[0], image_rotary[0]], axis=0),
                  mx.concatenate([text_rotary[1], image_rotary[1]], axis=0))
        img_mod = self.transformer.double_stream_modulation_img(temb)
        txt_mod = self.transformer.double_stream_modulation_txt(temb)
        single_mod = self.transformer.single_stream_modulation(temb)[0]
        mx.eval(hidden, encoder, rotary, img_mod, txt_mod, single_mod, temb)
        saved = []
        for i, block in enumerate(self.transformer.transformer_blocks):
            kwargs = {
                "hidden_states": hidden,
                "encoder_hidden_states": encoder,
                "temb_mod_params_img": img_mod,
                "temb_mod_params_txt": txt_mod,
                "image_rotary_emb": rotary,
                "kv_cache": None,
                "kv_cache_layer_idx": i,
            }
            saved.append(kwargs)
            encoder, hidden = block(**kwargs)
            mx.eval(encoder, hidden)
            self.checkpoint(f"fd{i}", mode, arm)
        text_len = encoder.shape[1]
        states = mx.concatenate([encoder, hidden], axis=1)
        single_saved = []
        for i, block in enumerate(self.transformer.single_transformer_blocks):
            kwargs = {
                "hidden_states": states,
                "temb_mod_params": single_mod,
                "image_rotary_emb": rotary,
                "kv_cache": None,
                "kv_cache_layer_idx": i,
            }
            single_saved.append(kwargs)
            states = block(**kwargs)
            mx.eval(states)
            self.checkpoint(f"fs{i}", mode, arm)

        def tail(z):
            projected = self.transformer.proj_out(
                self.transformer.norm_out(z[:, text_len:, ...], temb))
            return (item.clean_latents + projected - noise).square().mean()

        outs, (cotangent,) = mx.vjp(lambda z: [tail(z)], [states],
                                    [mx.array(1.0, dtype=mx.float32)])
        loss = outs[0]
        mx.eval(loss, cotangent)
        grads = []
        for i in reversed(range(len(
                self.transformer.single_transformer_blocks))):
            (cotangent,), block_grads = self.block_vjp(
                self.transformer.single_transformer_blocks[i], single_saved[i],
                ["hidden_states"], [cotangent])
            grads += [(f"single_transformer_blocks.{i}.{key}", value)
                      for key, value in block_grads]
            mx.eval(cotangent, [value for _, value in block_grads])
            single_saved[i] = None
            self.checkpoint(f"bs{i}", mode, arm)
        text_grad, hidden_grad = cotangent[:, :text_len,
                                           ...], cotangent[:, text_len:, ...]
        for i in reversed(range(len(self.transformer.transformer_blocks))):
            # The block returns (encoder, hidden); cotangents follow that order,
            # while the returned gradients follow the primal order.
            (hidden_next, text_next), block_grads = self.block_vjp(
                self.transformer.transformer_blocks[i], saved[i],
                ["hidden_states", "encoder_hidden_states"],
                [text_grad, hidden_grad])
            grads += [(f"transformer_blocks.{i}.{key}", value)
                      for key, value in block_grads]
            hidden_grad, text_grad = hidden_next, text_next
            mx.eval(hidden_grad, text_grad, [value for _, value in block_grads])
            saved[i] = None
            self.checkpoint(f"bd{i}", mode, arm)
        if apply:
            self.optimizer.update(self.transformer, tree_unflatten(grads))
            mx.eval(self.transformer.trainable_parameters(),
                    self.optimizer.state)
        return float(loss), dict(tree_flatten(tree_unflatten(grads)))

    def big_step(self, item, seed):
        """Stock graph without recomputation, evaluated forward first and then
        block by block from the last (mflux's order); returns the loss and the
        forward's seconds. Raises ``StepAborted`` at a flagged yield point."""
        start = time.time()
        loss, grads = self.stock_vg(item, seed)
        mx.eval(loss)
        forward_s = time.time() - start
        self.abort_if_flagged("fwd")
        groups = {}
        for path, grad in tree_flatten(grads):
            # pylint: disable-next=protected-access
            prefix = TrainingTrainer._BLOCK_PREFIX.match(path)
            groups.setdefault(prefix.group(1) if prefix else "",
                              []).append(grad)
        for key in reversed(list(groups)):
            mx.eval(*groups[key])
            self.abort_if_flagged(key)
        flat = grads.get("transformer", grads) if isinstance(grads,
                                                             dict) else grads
        self.optimizer.update(self.transformer, flat)
        mx.eval(self.transformer.trainable_parameters(), self.optimizer.state)
        return float(loss), forward_s

    def stock_step(self, item, seed, apply=True):
        loss, grads = self.stock_vg(item, seed)
        # pylint: disable-next=protected-access
        TrainingTrainer._evaluate_backward_in_block_order(loss, grads)
        flat = grads.get("transformer", grads) if isinstance(grads,
                                                             dict) else grads
        if apply:
            self.optimizer.update(self.transformer, flat)
            mx.eval(self.transformer.trainable_parameters(),
                    self.optimizer.state)
        return float(loss), dict(tree_flatten(flat))

    def grad_check(self):
        """Compare segmented and stock LoRA gradients on the same draw."""
        start = time.time()
        _, segmented = self.seg_step(self.items[0], 5, "block", "", apply=False)
        _, stock = self.stock_step(self.items[0], 5, apply=False)
        common = [key for key in stock if key in segmented]
        numerator = sum(
            float(
                mx.sum((segmented[key].astype(mx.float32) -
                        stock[key].astype(mx.float32))**2)) for key in common)
        denominator = sum(
            float(mx.sum(stock[key].astype(mx.float32)**2)) for key in common)
        self.event("gradcheck",
                   s=time.time() - start,
                   n_common=len(common),
                   n_segmented=len(segmented),
                   n_stock=len(stock),
                   rel_l2=(numerator / max(denominator, 1e-30))**0.5)
        mx.clear_cache()

    def save_adapter(self):
        """Write the LoRA as mflux's own adapter file, for previews.

        Same file as mflux's ``save_frequency`` checkpoints, so one loader
        serves both arms; the rename keeps a reader from seeing half a file.
        """
        started = time.time()
        path = self.run_dir / "adapter.safetensors"
        tmp = self.run_dir / "adapter.tmp.safetensors"
        self.adapter.save_lora_adapter(path=tmp, training_spec=self.spec)
        tmp.replace(path)
        self.event("adapter",
                   step=self.step_index,
                   path=str(path),
                   s=time.time() - started)

    def run(self, seconds, max_steps=0):
        """Train until ``seconds`` pass, STOP appears or the run reaches
        ``max_steps`` (0: no limit); the last adapter is saved at the limit."""
        for warm in range(self.warm_steps):
            for kind in ("stock", "seg"):
                start = time.time()
                item = self.items[warm % len(self.items)]
                if kind == "stock":
                    self.stock_step(item, 100 + warm)
                else:
                    self.seg_step(item, 101 + warm, "block", "")
                mx.synchronize()
                self.event("solo_step", step_kind=kind, s=time.time() - start)
        if self.check_grads:
            self.grad_check()
        (self.run_dir / READY).write_text(str(time.time()))
        end = time.time() + seconds
        k = 0
        while (time.time() < end and not (self.run_dir / STOP).exists() and
               not (max_steps and self.step_index >= max_steps)):
            mode, arm, tier = self._control()
            assert tier == "small" or mode == "block" or self.big_any_mode, (
                "big tier needs block (or --big-any-mode)")
            self.set_tier(tier)
            item = self.items[k % len(self.items)]
            start = time.time()
            forward_s = None
            if mode == "block" and tier == "big":
                aborted = None
                try:
                    loss, forward_s = self.big_step(item, 1000 + k)
                except StepAborted as error:
                    aborted = error.args[0]
                # Outside the handler, whose traceback would keep the step's
                # graph alive through the frames.
                if aborted is not None:
                    self.drop_step(aborted, mode, arm, start)
                    continue
                elapsed = time.time() - start
            elif mode == "block":
                loss, _ = self.seg_step(item, 1000 + k, mode, arm)
                elapsed = time.time() - start
            else:
                loss, _ = self.stock_step(item, 1000 + k)
                elapsed = time.time() - start
                if mode in ("step", "release_all"):
                    # Outside the timed step: the naive arms move their whole
                    # cost to the pause between steps.
                    self.checkpoint("step_end", mode, arm)
            self.step_s.append(elapsed)
            self.event("step",
                       k=k,
                       start=start,
                       s=elapsed,
                       loss=loss,
                       mode=mode,
                       arm=arm,
                       tier=tier,
                       forward_s=forward_s,
                       median_s=statistics.median(self.step_s[-20:]),
                       active_gb=mx.get_active_memory() / GB,
                       cache_gb=mx.get_cache_memory() / GB,
                       mlx_peak_gb=mx.get_peak_memory() / GB,
                       footprint_gb=self._footprint())
            mx.reset_peak_memory()
            k += 1
            self.step_index += 1
            if (self.checkpoint_every and
                    self.step_index % self.checkpoint_every == 0):
                started = time.time()
                save_state(self.ckpt_path, self.transformer, self.optimizer)
                (self.run_dir / "ckpt.json").write_text(
                    json.dumps({"step": self.step_index}))
                self.event("checkpoint",
                           step=self.step_index,
                           s=time.time() - started)
            if self.adapter_every and self.step_index % self.adapter_every == 0:
                self.save_adapter()
        reached = bool(max_steps) and self.step_index >= max_steps
        if (reached and self.adapter_every and
                self.step_index % self.adapter_every):
            self.save_adapter()
        self.event("done",
                   reached_max_steps=reached,
                   steps=k,
                   resumed_from=self.step_index - k,
                   peak_gb=mx.get_peak_memory() / GB,
                   peak_footprint_gb=self.peak_footprint,
                   swap=swap_usage())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("run_dir")
    ap.add_argument("--seconds", type=float, default=500)
    ap.add_argument("--max-steps",
                    type=int,
                    default=0,
                    help="stop after this many optimizer steps (0: no limit)")
    ap.add_argument("--warm-steps", type=int, default=1)
    ap.add_argument("--stash-dir", default="")
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--checkpoint-every", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--base", choices=("stock", "int8"), default="stock")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--adapter-every",
                    type=int,
                    default=0,
                    help="write adapter.safetensors (mflux LoRA) every N steps")
    ap.add_argument("--big-kernels",
                    choices=("g3", "fo"),
                    default="g3",
                    help="big tier kernels: g3's, or fo (unpack, keep LoRA h, "
                    "bf16 attention with its own backward)")
    ap.add_argument("--big-any-mode",
                    action="store_true",
                    help="allow the big tier in none / step mode too (stock "
                    "step, no drop); for comparing yield policies")
    ap.add_argument("--max-items",
                    type=int,
                    default=4,
                    help="training images to use (0: all)")
    ap.add_argument("--cache-limit-gb",
                    type=float,
                    default=None,
                    help="MLX buffer cache limit after setup (default: MLX's)")
    args = ap.parse_args()
    Trainer(args.config,
            args.run_dir,
            args.warm_steps,
            args.stash_dir,
            check_grads=args.check_grads,
            checkpoint_every=args.checkpoint_every,
            resume=args.resume,
            base=args.base,
            fused=args.fused,
            cache_limit_gb=args.cache_limit_gb,
            adapter_every=args.adapter_every,
            big_kernels=args.big_kernels,
            big_any_mode=args.big_any_mode,
            max_items=args.max_items).run(args.seconds, args.max_steps)


if __name__ == "__main__":
    main()
