"""Isolate the fused-vs-unfused gap of ``llm_smoke.py`` (kind=c).

Pairs, same random LoRA (stock layout), same batch:
  det        int8 run twice on one model (determinism)
  norm_rope  bf16c vs bf16c + fused q / k RMSNorm + RoPE only
  lora       int8 vs int8 + fused int8+LoRA linears only
  both       int8 vs int8 + both fusions
For each: logits max |diff| / max |ref|, top-1 agreement on target tokens,
target loss of both, and the max relative diff of layer 0's output.

usage: llm_smoke2.py MODEL_DIR DATA_DIR OUT_JSON
"""
# pylint: disable=missing-function-docstring
import gc
import json
import sys

import mlx.core as mx

from tinytune.llm import model as llm
from tinytune.llm import pubmedqa
from benchmark.llm_smoke import compare, logits_of, random_lora


def layer0(model, inputs):
    h = model.model.embed_tokens(inputs)
    out = model.model.layers[0](h, "causal", None)
    mx.eval(out)
    return out.astype(mx.float32)


def build(model_dir, base, lora_arrays, **fuse):
    model, _ = llm.load_lora_model(model_dir, base)
    if fuse:
        llm.set_fusions(model, **fuse)
    llm.load_lora_state(model, lora_arrays)
    return model


def measure(model, batch):
    loss = float(pubmedqa.loss_fn(model, *batch))
    return logits_of(model, batch), layer0(model, batch[0]), loss


def main():
    model_dir, data_dir, out = sys.argv[1:4]
    train, _ = pubmedqa.split(data_dir)
    probe, tok = llm.load_lora_model(model_dir, "bf16c")
    lora = random_lora(probe)
    batch = pubmedqa.Batches(tok, train[:4], batch=4, seq=768)(0)
    mask = batch[3]
    del probe
    gc.collect()
    mx.clear_cache()
    report = {}
    pairs = {
        "norm_rope": (("bf16c", {}), ("bf16c", {"lora": False, "norm_rope": True})),
        "lora": (("int8", {}), ("int8", {"lora": True, "norm_rope": False})),
        "both": (("int8", {}), ("int8", {"lora": True, "norm_rope": True})),
    }
    m = build(model_dir, "int8", lora)
    a, a0, la = measure(m, batch)
    b, b0, lb = measure(m, batch)
    report["det"] = dict(compare(a, b, mask), loss=(la, lb),
                         layer0_rel=float(mx.abs(a0 - b0).max() / mx.abs(a0).max()))
    del m
    gc.collect()
    mx.clear_cache()
    zero = {k: mx.zeros_like(v) if k.endswith("lora_b") else v
            for k, v in lora.items()}
    pairs["base_int8_vs_bf16c"] = (("bf16c", {}), ("int8", {}))
    for name, ((base_a, fa), (base_b, fb)) in pairs.items():
        arrays = zero if name.startswith("base_") else lora
        ma = build(model_dir, base_a, arrays, **fa)
        a, a0, la = measure(ma, batch)
        del ma
        gc.collect()
        mx.clear_cache()
        mb = build(model_dir, base_b, arrays, **fb)
        b, b0, lb = measure(mb, batch)
        del mb
        gc.collect()
        mx.clear_cache()
        report[name] = dict(compare(a, b, mask), loss=(la, lb),
                            layer0_rel=float(mx.abs(a0 - b0).max() /
                                             mx.abs(a0).max()))
        print(name, report[name], flush=True)
    print(json.dumps(report, indent=1))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
