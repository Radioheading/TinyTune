"""Greedy generations of the base model and our LoRA for poster examples (kind=c).

medical: PubMedQA test questions (pubids). Base: chat template, thinking
off. Ours: the training prompt; the LoRA writes "<decision>. <reason>".
code: project-identifier sites in held-out DeepInfer files (indices into
``codebase.sample_identifiers``); both models continue the raw source until
two newlines or ``--max-new`` tokens.

No KV cache (the fused attention is cache-free): every token re-runs the
prefix, fine for a few short examples.

usage: llm_examples.py MODEL DATA OUT_JSON --task medical|code --adapter A
                       [--ids ...] [--max-new N]
"""
import argparse
import json

import mlx.core as mx

from tinytune.llm import codebase
from tinytune.llm import model as llm
from tinytune.llm import pubmedqa


def greedy(model, ids, max_new, stop):
    out = []
    for _ in range(max_new):
        logits = model(mx.array([ids + out]))[0, -1]
        tok = int(mx.argmax(logits))
        out.append(tok)
        if stop(out):
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--task", choices=("medical", "code"), required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--seq", type=int, default=768)
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",") if x]
    results = []
    for who in ("base", "ours"):
        if who == "base":
            model, tok = llm.load_lora_model(args.model_dir, "bf16c")
        else:
            model, tok = llm.load_lora_model(args.model_dir, "int8", fused=True)
            llm.load_lora_state(model, mx.load(args.adapter))
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        if args.task == "medical":
            _, test = pubmedqa.split(args.data_dir)
            by_id = {e["pubid"]: e for e in test}
            for pid in ids:
                e = by_id[pid]
                if who == "base":
                    prompt = pubmedqa.chat_prompt_ids(tok, e, args.seq)
                else:
                    prompt, _ = pubmedqa.encode(tok, e, args.seq)
                gen = greedy(model, prompt, args.max_new,
                             lambda o: o[-1] in eos)
                results.append({"who": who, "pubid": pid,
                                "question": e["question"],
                                "gold": e["final_decision"],
                                "context": e["context"]["contexts"],
                                "long_answer": e["long_answer"],
                                "text": tok.decode([t for t in gen
                                                    if t not in eos])})
        else:
            train, test = codebase.split(args.data_dir)
            names = codebase.project_identifiers(args.data_dir, train)
            samples, _ = codebase.sample_identifiers(tok, args.data_dir, test,
                                                     names, n=1000,
                                                     seq=args.seq)
            for i in ids:
                prompt, target, meta = samples[i]
                gen = greedy(model, prompt, args.max_new,
                             lambda o: tok.decode(o).count("\n") >= 2)
                results.append({"who": who, "index": i, **meta,
                                "target": tok.decode(target),
                                "context": tok.decode(prompt[-120:]),
                                "text": tok.decode(gen)})
        del model
        mx.clear_cache()
    for r in results:
        print(json.dumps({k: v for k, v in r.items()
                          if k not in ("context", "long_answer")}))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
