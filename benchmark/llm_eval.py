"""PubMedQA test accuracy of one arm, with or without a trained adapter (kind=c).

Inference runs on the arm's own base (low-bit train + low-bit inference vs
bf16 train + bf16 inference, as the DreamBooth comparison). The adapter is the
stock-layout ``adapter.safetensors`` of ``tinytune.llm.trainer``; without
``--adapter`` the LoRA B is zero (the zero-shot base).

usage: llm_eval.py MODEL_DIR DATA_DIR OUT_JSON --arm A [--adapter PATH] [--limit N]
"""
import argparse
import json
import time

import mlx.core as mx

from tinytune.llm import model as llm
from tinytune.llm import pubmedqa
from benchmark.llm_step_bench import ARMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seq", type=int, default=768)
    args = ap.parse_args()
    base, fused = ARMS[args.arm]
    model, tok = llm.load_lora_model(args.model_dir, base, fused=fused)
    if args.adapter:
        llm.load_lora_state(model, mx.load(args.adapter))
    _, test = pubmedqa.split(args.data_dir)
    if args.limit:
        test = test[:args.limit]
    t0 = time.time()
    result = pubmedqa.evaluate(model, tok, test, seq=args.seq)
    result.update(arm=args.arm, adapter=args.adapter, eval_s=time.time() - t0)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("preds", "pubids")}))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
