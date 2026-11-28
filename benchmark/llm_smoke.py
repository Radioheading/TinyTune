"""Correctness smoke test of ``tinytune.llm`` (one queue item, kind=c).

1. bf16c vs stock mlx_lm (LoRA B random, same in both): logits must agree.
2. int8 fused vs int8 unfused (same random LoRA, loaded in the stock layout
   through ``load_lora_state``): logits must agree up to fp32 summation order.
3. One training step per arm: loss finite, LoRA gradient norm > 0.

usage: llm_smoke.py MODEL_DIR DATA_DIR OUT_JSON
"""
# pylint: disable=missing-function-docstring
import gc
import json
import sys
import time

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load

from tinytune.llm import model as llm
from tinytune.llm import pubmedqa


def random_lora(model, seed=1):
    mx.random.seed(seed)
    out = {}
    for k, v in tree_flatten(model.trainable_parameters()):
        out[k] = (mx.random.normal(v.shape) * 0.02).astype(v.dtype)
    return out


def logits_of(model, batch):
    inputs, pos, _, _ = batch
    hidden = model.model(inputs)
    b, a = pos.shape
    g = mx.take_along_axis(
        hidden, mx.broadcast_to(pos[..., None], (b, a, hidden.shape[-1])), 1)
    out = llm.lm_logits(model, g).astype(mx.float32)
    mx.eval(out)
    return out


def compare(a, b, mask):
    diff = mx.abs(a - b).max(-1)
    rel = float((diff * mask).max()) / float(mx.abs(a).max())
    top_a, top_b = mx.argmax(a, -1), mx.argmax(b, -1)
    agree = float(((top_a == top_b) * mask).sum() / mask.sum())
    return {"max_abs_rel": rel, "top1_agree": agree}


def step_check(model, batch):
    vg = nn.value_and_grad(model, pubmedqa.loss_fn)
    t0 = time.time()
    loss, grads = vg(model, *batch)
    mx.eval(loss, grads)
    norm = sum(float((g.astype(mx.float32)**2).sum())
               for _, g in tree_flatten(grads))**0.5
    return {
        "loss": float(loss),
        "grad_norm": norm,
        "s": time.time() - t0,
        "peak_gb": mx.get_peak_memory() / 1e9
    }


def free(*objs):
    del objs
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()


def main():
    model_dir, data_dir, out = sys.argv[1:4]
    report = {}
    train, _ = pubmedqa.split(data_dir)

    # Stock reference: mlx_lm model + LoRA, no TinyTune base.
    stock, tok = load(model_dir)
    stock.freeze()
    mx.random.seed(0)
    linear_to_lora_layers(stock, len(stock.model.layers), {
        "rank": 16, "scale": 2.0, "dropout": 0.0, "keys": list(llm.LORA_KEYS)
    })
    lora = random_lora(stock)
    llm.load_lora_state(stock, lora)
    batch = pubmedqa.Batches(tok, train[:4], batch=4, seq=768)(0)
    mask = batch[3]
    ref = logits_of(stock, batch)
    report["stock_step"] = step_check(stock, batch)
    free(stock)
    del stock

    results = {}
    for name, base, fused in (("bf16c", "bf16c", False),
                              ("int8", "int8", False), ("int8_fused", "int8",
                                                        True)):
        mx.reset_peak_memory()
        t0 = time.time()
        model, _ = llm.load_lora_model(model_dir, base, fused=fused)
        load_s = time.time() - t0
        llm.load_lora_state(model, lora)
        # Round trip of the stock-layout adapter.
        back = llm.lora_state(model)
        rt = max(float(mx.abs(back[k] - lora[k]).max()) for k in lora)
        results[name] = logits_of(model, batch)
        report[name] = {
            "load_s": load_s,
            "adapter_roundtrip_max_abs": rt,
            "vs_stock": compare(ref, results[name], mask),
            "step": step_check(model, batch),
            "trainable": llm.count_params(model)[0],
            "lora_linears": llm.count_params(model)[1],
        }
        print(name, json.dumps(report[name]), flush=True)
        free(model)
        del model
    report["int8_fused_vs_int8"] = compare(results["int8"],
                                           results["int8_fused"], mask)
    print(json.dumps(report, indent=1))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
