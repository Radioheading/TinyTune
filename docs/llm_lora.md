# LLM LoRA on the TinyTune stack (medical QA, company code)

The W8A8G8 base linears, the fused int8 + LoRA GEMM, the fused q / k RMSNorm + RoPE and the block-level yield protocol also train a Qwen3-4B LoRA (`tinytune/llm/`). Two tasks stand in for private data: PubMedQA (medical QA) and DeepInfer (a code repository released in October 2026, after the model). Both datasets are public; they are proxies.

## Setup

Same environment as the README, plus `mlx-lm` and `datasets`:

```bash
pip install mlx-lm==0.32.2 datasets
```

- **Model.** Qwen3-4B as an mlx_lm directory (`config.json`, safetensors, tokenizer files). FLUX.2-klein-base-4B ships one as its text encoder: link `text_encoder/*` and `tokenizer/*` of the snapshot into one directory.
- **Medical data.** `python -c "from datasets import load_dataset; load_dataset('qiaojin/PubMedQA','pqa_labeled').save_to_disk('data/pubmedqa_labeled')"`. Split: 500 train / 500 test, stratified by answer, seed 0.
- **Code data.** `git clone --depth 1 https://github.com/deepseek-ai/DeepInfer data/DeepInfer` (we used commit `a679bb8`). Split by file, seed 0: 243 train / 27 test files.

## Run

```bash
export MODEL=/path/to/qwen3_4b
DATA=data/pubmedqa_labeled scripts/run_llm_lora.sh medical int8_fused
DATA=data/DeepInfer        scripts/run_llm_lora.sh code    int8_fused
```

`ARM` is `bf16c` (BF16 base on the same code path), `int8` or `int8_fused`. Each run trains 250 steps (batch 4, sequence 768, rank-16 LoRA on every linear of all 36 layers, AdamW 1e-4) and evaluates the adapter on the held-out split:

- medical: accuracy and macro-F1 over yes / no / maybe (`eval.json`);
- code: exact completion of project-defined names in held-out files, overall and for names not in the prompt (`eval.json`).

Baselines without an adapter: `benchmark/llm_eval.py MODEL DATA OUT --arm bf16c` (medical, add `--chat` for the chat-template baseline) or `--task code_ident` (code). Step time and memory: `benchmark/llm_step_bench.py`. Correctness checks: `benchmark/llm_smoke.py`, `benchmark/llm_smoke2.py`. Example generations: `benchmark/llm_examples.py`. Training beside Splash: `benchmark/bench_tradeoff_llm.py` (same arms and protocol as `run_preempt.sh`).

## Results (M5 Max, 3 seeds)

| Task | Metric | Base | BF16 LoRA | Ours (int8 + fusions) | Train time, 250 steps | Peak memory |
|---|---|---|---|---|---|---|
| Medical QA | accuracy % | 29.80 | 76.00 | 75.60 | 370 → 289 s (1.28×) | 26.4 → 22.4 GB |
| Company code | project-name exact % | 46.60 | 57.73 | 56.93 | 408 → 323 s (1.26×) | 32.2 → 28.4 GB |

Beside Qwen3.8-27B on Splash (medical LoRA, batch 2): first token 0.137 s per-block vs 0.335 s per-step, decode 84.2 vs 83.8 tok/s (35.4 when running together), training speed kept 0.90.
