"""Qwen3 PubMedQA LoRA trainer with cooperative yield points.

Follows the contract of ``tinytune.sched.trainer`` (the FLUX.2 trainer) so the
same driver (``benchmark/bench_tradeoff.py --trainer qwen``) and ``YieldProxy`` run it:
reads ``RUN/{CONTROL,STOP,REQ_FLAG}``, writes ``RUN/TRAIN_READY`` and JSON
events to ``RUN/trainer.jsonl`` (``setup`` / ``solo_step`` / ``step`` /
``abort`` / ``yield`` / ``checkpoint`` / ``done``). Without CONTROL the mode
is ``none``.

Modes (no gradient checkpointing in any of them):

* ``none``  -- whole step evaluated at once, never yields.
* ``step``  -- as ``none``, then yields after the optimizer update.
* ``block`` -- forward evaluated, then the LoRA gradients decoder layer by
  decoder layer from the last; the flag is checked after the forward and
  after every layer. A flag drops the step (its partial work is lost, logged
  as ``abort``), frees MLX's cache and yields.

Offline runs (accuracy): ``--max-steps N --seconds S`` trains until either
limit and saves LoRA + AdamW state to ``RUN/state.safetensors`` and the step
to ``RUN/ckpt.json``; the next invocation on the same RUN resumes, so a long
run fits the GPU queue's per-item limit. ``RUN/adapter.safetensors`` holds
the LoRA weights in the stock layout after every save.

usage: python -m tinytune.llm.trainer MODEL_DIR DATA_DIR RUN_DIR
           [--base bf16c|int8] [--fused] [--seconds S] [--max-steps N] ...
"""
import argparse
import json
import re
import statistics
import time
from pathlib import Path

import mlx.core as mx
from mlx import nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from tinytune.llm import codebase
from tinytune.llm import model as llm
from tinytune.llm import pubmedqa
from tinytune.sched.checkpoint import load_state, save_state
from tinytune.sched.gate import YieldGate
from tinytune.sched.memory import phys_footprint

GB = 1e9
FLAG, CONTROL, READY, STOP = "REQ_FLAG", "CONTROL", "TRAIN_READY", "STOP"
_LAYER = re.compile(r"^model\.layers\.(\d+)\.")


class StepAborted(Exception):
    """A flag reached a ``block`` step; the argument names the yield point."""


class Trainer:
    """One training process."""

    # pylint: disable=too-many-instance-attributes

    def __init__(self, args):
        self.args = args
        self.run_dir = Path(args.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.run_dir / "trainer.jsonl", "a", buffering=1,  # pylint: disable=consider-using-with
                        encoding="utf-8")
        self.gate = YieldGate(self.run_dir)
        started = time.time()
        self.model, self.tokenizer = llm.load_lora_model(args.model_dir,
                                                         args.base,
                                                         rank=args.rank,
                                                         scale=args.scale,
                                                         seed=args.seed,
                                                         fused=args.fused)
        if args.task == "code":
            train, _ = codebase.split(args.data_dir, seed=args.split_seed)
            self.batches = codebase.Batches(self.tokenizer, args.data_dir,
                                            train, batch=args.batch,
                                            seq=args.seq, seed=args.seed)
        else:
            train, _ = pubmedqa.split(args.data_dir, seed=args.split_seed)
            self.batches = pubmedqa.Batches(self.tokenizer, train,
                                            batch=args.batch, seq=args.seq,
                                            seed=args.seed)
        self.optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
        self.vg = nn.value_and_grad(self.model, pubmedqa.loss_fn)
        self.step_index = 0
        self.state_path = self.run_dir / "state.safetensors"
        if self.state_path.exists():
            self.optimizer.init(self.model.trainable_parameters())
            load_state(self.state_path, self.model, self.optimizer)
            self.step_index = json.loads(
                (self.run_dir / "ckpt.json").read_text())["step"]
        trainable, bases = llm.count_params(self.model)
        self.step_s = []
        self.event("setup",
                   s=time.time() - started,
                   base=args.base,
                   fused=args.fused,
                   trainable=trainable,
                   lora_linears=bases,
                   resumed_step=self.step_index,
                   footprint_gb=phys_footprint() / GB,
                   args=vars(args))

    def event(self, kind, **fields):
        self.log.write(
            json.dumps({
                "kind": kind,
                "wall": time.time(),
                **fields
            }) + "\n")

    def control(self):
        path = self.run_dir / CONTROL
        if not path.exists():
            return "none", ""
        data = json.loads(path.read_text())
        return data.get("mode", "none"), data.get("arm", "")

    def checkpoint(self, where, mode, arm):
        record = self.gate.checkpoint()
        if record is None:
            pause = self.gate.throttle_s()
            if pause:
                time.sleep(pause)
            return
        seen, resumed = record
        self.event("yield",
                   where=where,
                   mode=mode,
                   arm=arm,
                   seen=seen,
                   resumed=resumed,
                   paused_s=resumed - seen)

    def apply(self, grads):
        self.optimizer.update(self.model, grads)
        mx.eval(self.model.trainable_parameters(), self.optimizer.state)

    def whole_step(self, batch):
        loss, grads = self.vg(self.model, *batch)
        mx.eval(loss, grads)
        self.apply(grads)
        return float(loss)

    def block_step(self, batch):
        """Forward, then gradients layer by layer from the last; raises
        ``StepAborted`` at a flagged yield point."""
        loss, grads = self.vg(self.model, *batch)
        mx.eval(loss)
        if self.gate.flagged():
            raise StepAborted("fwd")
        groups = {}
        for path, grad in tree_flatten(grads):
            match = _LAYER.match(path)
            groups.setdefault(int(match.group(1)) if match else -1,
                              []).append(grad)
        for layer in sorted(groups, reverse=True):
            mx.eval(*groups[layer])
            if self.gate.flagged():
                raise StepAborted(f"layer{layer}")
        self.apply(grads)
        return float(loss)

    def save(self):
        started = time.time()
        save_state(self.state_path, self.model, self.optimizer)
        mx.save_safetensors(str(self.run_dir / "adapter.safetensors"),
                            llm.lora_state(self.model))
        (self.run_dir / "ckpt.json").write_text(
            json.dumps({"step": self.step_index}))
        self.event("checkpoint", step=self.step_index, s=time.time() - started)

    def run(self):
        args = self.args
        for w in range(args.warm_steps):
            start = time.time()
            # Warm steps compile kernels; their updates are not kept.
            loss, grads = self.vg(self.model, *self.batches(w))
            mx.eval(loss, grads)
            self.event("solo_step", s=time.time() - start, loss=float(loss))
        (self.run_dir / READY).write_text(str(time.time()))
        end = time.time() + args.seconds
        while (time.time() < end and not (self.run_dir / STOP).exists() and
               not (args.max_steps and self.step_index >= args.max_steps)):
            mode, arm = self.control()
            batch = self.batches(self.step_index)
            start = time.time()
            if mode == "block":
                aborted = None
                try:
                    loss = self.block_step(batch)
                except StepAborted as error:
                    aborted = error.args[0]
                if aborted is not None:
                    mx.clear_cache()
                    self.event("abort", where=aborted, arm=arm,
                               lost_s=time.time() - start)
                    self.checkpoint(aborted, mode, arm)
                    continue
            else:
                loss = self.whole_step(batch)
            elapsed = time.time() - start
            if mode == "step":
                self.checkpoint("step_end", mode, arm)
            self.step_s.append(elapsed)
            self.event("step",
                       k=self.step_index,
                       start=start,
                       s=elapsed,
                       loss=loss,
                       mode=mode,
                       arm=arm,
                       median_s=statistics.median(self.step_s[-20:]),
                       active_gb=mx.get_active_memory() / GB,
                       cache_gb=mx.get_cache_memory() / GB,
                       mlx_peak_gb=mx.get_peak_memory() / GB,
                       footprint_gb=phys_footprint() / GB)
            mx.reset_peak_memory()
            self.step_index += 1
            if args.save_every and self.step_index % args.save_every == 0:
                self.save()
        if args.save_every:
            ckpt = self.run_dir / "ckpt.json"
            saved = json.loads(ckpt.read_text())["step"] if ckpt.exists() else -1
            if saved != self.step_index:
                self.save()
        self.event("done",
                   step=self.step_index,
                   reached_max_steps=bool(args.max_steps) and
                   self.step_index >= args.max_steps,
                   peak_gb=mx.get_peak_memory() / GB)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model_dir")
    ap.add_argument("data_dir")
    ap.add_argument("run_dir")
    ap.add_argument("--task", choices=("pubmedqa", "code"), default="pubmedqa",
                    help="code: DATA_DIR is a repository root")
    ap.add_argument("--base", choices=llm.BASES, default="int8")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--warm-steps", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=768)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    Trainer(parse_args(argv)).run()


if __name__ == "__main__":
    main()

__all__ = ["Trainer", "main", "tree_unflatten"]
