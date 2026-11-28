"""Step time and memory of one Qwen3-4B LoRA arm (one queue item, kind=t).

Loads the arm, runs ``--warm`` steps, then times ``--steps`` whole training
steps (forward + LoRA backward + AdamW, evaluated at once, as the ``none``
mode of ``tinytune.llm.trainer``) on the first PubMedQA training batches.
Writes OUT_JSON with every step time, the median, MLX's peak memory over the
timed steps and the process footprint.

usage: llm_step_bench.py MODEL_DIR DATA_DIR OUT_JSON --arm bf16c|int8|int8_fused
"""
import argparse
import json
import statistics
import time

import mlx.core as mx
from mlx import nn
import mlx.optimizers as optim

from tinytune.llm import model as llm
from tinytune.llm import pubmedqa
from tinytune.sched.memory import phys_footprint

ARMS = {"bf16c": ("bf16c", False), "int8": ("int8", False),
        "int8_fused": ("int8", True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=768)
    args = ap.parse_args()
    base, fused = ARMS[args.arm]
    t0 = time.time()
    model, tok = llm.load_lora_model(args.model_dir, base, fused=fused)
    load_s = time.time() - t0
    weights_gb = mx.get_active_memory() / 1e9
    train, _ = pubmedqa.split(args.data_dir)
    batches = pubmedqa.Batches(tok, train, batch=args.batch, seq=args.seq)
    opt = optim.AdamW(learning_rate=1e-4, weight_decay=0.0)
    vg = nn.value_and_grad(model, pubmedqa.loss_fn)

    def step(k):
        loss, grads = vg(model, *batches(k))
        opt.update(model, grads)
        mx.eval(loss, model.trainable_parameters(), opt.state)
        return float(loss)

    for k in range(args.warm):
        step(k)
    mx.synchronize()
    mx.reset_peak_memory()
    times, losses = [], []
    for k in range(args.warm, args.warm + args.steps):
        start = time.perf_counter()
        losses.append(step(k))
        times.append(time.perf_counter() - start)
    result = {
        "arm": args.arm,
        "batch": args.batch,
        "seq": args.seq,
        "tokens_per_step": args.batch * args.seq,
        "load_s": load_s,
        "weights_active_gb": weights_gb,
        "step_s": times,
        "median_s": statistics.median(times),
        "mlx_peak_gb": mx.get_peak_memory() / 1e9,
        "footprint_gb": phys_footprint() / 1e9,
        "losses": losses,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "step_s"}))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
