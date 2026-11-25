"""Where the unclassified time of one klein LoRA training step goes.

The op-class split (``bench_step_split.py``) leaves 28-54 ms of the
measured step unaccounted for. This script times, for one arm of
``bench_three_arm.py`` (default ``Q`` = F, ``int8_baseline.py --fused
--bf16-attention``), the host-side parts of each step separately:
  build_s     ``value_and_grad()``: mflux's loss draws the timestep with a
              GPU ``int()`` sync, then Python builds the forward graph and
              MLX the backward graph; the GPU has nothing queued meanwhile
  fwd_s       ``mx.eval(loss)``
  bwd_s       the block-by-block backward evals of mflux's trainer
  opt_build_s ``opt.update`` (graph only)
  opt_s       evaluating the update, then ``mx.synchronize``
It also counts the primitives of one step's graph by type (most launch one
kernel; views do not), and times a chain of dependent tiny elementwise
kernels to get the cost of one launch inside an eval.

Example: python benchmark/bench_step_overhead.py CONFIG --out overhead.json
"""
import argparse
import collections
import json
import os
import random
import re
import statistics
import tempfile
import time

import mlx.core as mx
from mlx import nn
from mlx import optimizers
from mlx.utils import tree_flatten
from mflux.models.common.training.trainer import TrainingTrainer

from bench_three_arm import ARMS, build_arm_trees, load, set_arm_fusions

# Primitives that only change the view of a buffer and launch no kernel.
VIEWS = {
    "Broadcast", "Reshape", "Squeeze", "ExpandDims", "Transpose", "Slice",
    "AsStrided", "StopGradient", "Split", "Depends", "Unflatten", "Flatten",
    "BroadcastAxes"
}


def _stamp():
    return time.strftime("%H:%M:%S") + f"{time.time() % 1:.3f}"[1:]


def primitive_counts(*outputs):
    """Histogram of primitive labels in the graph of ``outputs``."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "g.dot")
        mx.export_to_dot(path, *outputs)
        with open(path, encoding="utf-8") as f:
            labels = re.findall(r'label ="([^"]+)", shape=rectangle', f.read())
    return collections.Counter(labels)


def launch_cost_us(n, cols):
    """Microseconds per kernel of a chain of ``n`` dependent elementwise ops."""
    x = mx.zeros((cols,))
    mx.eval(x)
    best = float("inf")
    for _ in range(5):
        y = x
        for _ in range(n):
            y = y * 0.999 + 1.0
        start = time.perf_counter()
        mx.eval(y)
        best = min(best, time.perf_counter() - start)
    # Without mx.compile the multiply and the add are two kernels.
    return best / (2 * n) * 1e6


def run(args):
    """Time the host-side parts of ``--steps`` steps of one arm."""
    spec, adapter, base, item = load(args.config, args.item, False, True)
    transformer = adapter.transformer()
    blocks, trees, counts = build_arm_trees(transformer, {args.arm})
    kind, fusions = ARMS[args.arm]
    for block, tree in zip(blocks, trees[kind]):
        block.update_modules(tree)
    set_arm_fusions(transformer, fusions)
    mx.eval(transformer.parameters())
    mx.clear_cache()

    def loss_fn():
        return TrainingTrainer._single_example_loss(  # pylint: disable=protected-access
            adapter, spec, base, item, random.Random(args.seed))

    value_and_grad = nn.value_and_grad(model=adapter.model(), fn=loss_fn)
    opt = optimizers.AdamW(learning_rate=spec.optimizer.learning_rate)

    def step():
        marks = [time.perf_counter()]
        loss, grads = value_and_grad()
        marks.append(time.perf_counter())
        mx.eval(loss)
        marks.append(time.perf_counter())
        TrainingTrainer._evaluate_backward_in_block_order(loss, grads)  # pylint: disable=protected-access
        marks.append(time.perf_counter())
        opt.update(transformer, grads["transformer"])
        marks.append(time.perf_counter())
        mx.eval(transformer.trainable_parameters(), opt.state)
        mx.synchronize()
        marks.append(time.perf_counter())
        names = ("build_s", "fwd_s", "bwd_s", "opt_build_s", "opt_s")
        parts = dict(zip(names, (b - a for a, b in zip(marks, marks[1:]))))
        parts["total_s"] = marks[-1] - marks[0]
        return parts

    heat_wall, heat_start = _stamp(), time.perf_counter()
    while time.perf_counter() - heat_start < args.heat:
        step()
    steps = []
    for _ in range(args.steps):
        wall0 = _stamp()
        steps.append({**step(), "wall0": wall0, "wall1": _stamp()})
    median = {
        k: statistics.median(s[k] for s in steps)
        for k in steps[0]
        if k.endswith("_s")
    }

    loss, grads = value_and_grad()
    graph = primitive_counts(loss, *(g for _, g in tree_flatten(grads)))
    mx.eval(loss, grads)
    opt.update(transformer, grads["transformer"])
    opt_graph = primitive_counts(
        *(p for _, p in tree_flatten(transformer.trainable_parameters())))
    mx.eval(transformer.trainable_parameters(), opt.state)
    prefix = TrainingTrainer._BLOCK_PREFIX  # pylint: disable=protected-access
    groups = {
        (prefix.match(path) or [None, ""])[1] for path, _ in tree_flatten(grads)
    }
    # The forward, one per gradient group, the optimizer.
    n_evals = len(groups) + 2

    launch = {
        f"{cols}": launch_cost_us(args.chain, cols) for cols in (64, 1 << 20)
    }

    def kernels(counter):
        return sum(n for label, n in counter.items() if label not in VIEWS)

    return {
        "config": args.config,
        "arm": args.arm,
        "converted": counts,
        "mlx": mx.__version__,
        "heat_s": args.heat,
        "heat_wall0": heat_wall,
        "steps": steps,
        "median": median,
        "evals_per_step": n_evals,
        "step_primitives": dict(graph.most_common()),
        "step_kernels": kernels(graph),
        "opt_primitives": dict(opt_graph.most_common()),
        "opt_kernels": kernels(opt_graph),
        "launch_us_per_kernel_by_size": launch,
        "chain": args.chain,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", default="Q", choices=sorted(ARMS))
    parser.add_argument("--item", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heat", type=float, default=45.0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--chain", type=int, default=2000)
    args = parser.parse_args()
    result = run(args)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("MEDIAN",
          json.dumps({
              k: round(v, 4) for k, v in result["median"].items()
          }),
          "kernels",
          result["step_kernels"],
          "+ opt",
          result["opt_kernels"],
          "launch_us",
          result["launch_us_per_kernel_by_size"],
          flush=True)


if __name__ == "__main__":
    main()
