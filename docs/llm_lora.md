# LLM LoRA on the TinyTune stack (medical QA, company code)

The W8A8G8 base linears, the fused int8 + LoRA GEMM, the fused q / k RMSNorm + RoPE and the block-level yield protocol also train a Qwen3-4B LoRA (`tinytune/llm/`). Two tasks stand in for private data: PubMedQA (medical QA) and DeepInfer (a code repository released in October 2026, after the model). Both datasets are public; they are proxies.

## Setup

Same environment as the README, plus `mlx-lm` and `datasets`:

```bash
pip install mlx-lm==0.32.2 datasets   # also in requirements.txt
```

- **Model.** Qwen3-4B as an mlx_lm directory (`config.json`, safetensors, tokenizer files). FLUX.2-klein-base-4B ships one as its text encoder: link `text_encoder/*` and `tokenizer/*` of the snapshot into one directory.
- **Medical data.** `python -c "from datasets import load_dataset; load_dataset('qiaojin/PubMedQA','pqa_labeled').save_to_disk('data/pubmedqa_labeled')"`. Split: 500 train / 500 test, stratified by answer, seed 0.
- **Code data.** `git clone https://github.com/deepseek-ai/DeepInfer data/DeepInfer && git -C data/DeepInfer checkout a679bb8`. Split by file, seed 0: 243 train / 27 test files.

## Run

```bash
export MODEL=/path/to/qwen3_4b
DATA=data/pubmedqa_labeled scripts/run_llm_lora.sh medical int8_fused
DATA=data/DeepInfer        scripts/run_llm_lora.sh code    int8_fused
```

`ARM` is `bf16c` (BF16 base on the same code path), `int8` or `int8_fused`. Each run trains 250 steps (batch 4, sequence 768, rank-16 LoRA on every linear of all 36 layers, AdamW 1e-4) and evaluates the adapter on the held-out split:

- medical: accuracy and macro-F1 over yes / no / maybe (`eval.json`);
- code: exact completion of project-defined names in held-out files, overall and for names not in the prompt (`eval.json`).

Baselines without an adapter: `benchmark/llm_eval.py MODEL DATA OUT --arm bf16c` (medical, add `--chat` for the chat-template baseline) or `--task code_ident` (code). Step time and memory: `benchmark/llm_step_bench.py`. Correctness checks: `benchmark/llm_smoke.py`, `benchmark/llm_smoke2.py`. Example generations: `benchmark/llm_examples.py`. Training beside Splash: `TRAINER=qwen scripts/run_preempt.sh SPLASH_DIR LLM_DIR` (same arms and protocol as the FLUX run). Averages over seeds: `python scripts/summarize_llm.py`.

## Results (M5 Max, mean of 3 seeds)

### Medical QA (Qwen3-4B, 250 steps, 500 held-out PubMedQA questions)

| Method | Accuracy % | Training time | Speedup | Peak GPU memory |
|---|---|---|---|---|
| Base model (chat template) | 29.80 | – | – | – |
| BF16 LoRA (`bf16c`) | 76.00 | 370 s | 1.00× | 26.4 GB |
| **TinyTune (`int8_fused`)** | **75.60** | **289 s** | **1.28×** | **22.4 GB** |

### Company code (Qwen3-4B, 250 steps, 1000 names in 27 held-out DeepInfer files)

| Method | Project-name exact % | Training time | Speedup | Peak GPU memory |
|---|---|---|---|---|
| Base model | 46.60 | – | – | – |
| BF16 LoRA (`bf16c`) | 57.73 | 408 s | 1.00× | 32.2 GB |
| **TinyTune (`int8_fused`)** | **56.93** | **323 s** | **1.26×** | **28.4 GB** |

### Against mlx-lm (company-code data, 60 steps, batch 4 × 768, rank-16 LoRA on all linears)

| Method | Training tokens/s | Speedup | Peak GPU memory |
|---|---|---|---|
| mlx-lm 0.32.2 BF16 LoRA | 1780 | 1.00× | 33.8 GB |
| mlx-lm 0.32.2 4-bit QLoRA | 1564 | 0.88× | 26.7 GB |
| BF16 LoRA (`bf16c`) | 1892 | 1.06× | 32.2 GB |
| **TinyTune (`int8_fused`)** | **2428** | **1.36×** | **28.4 GB** |

Two runs per arm, interleaved A B C D D C B A. mlx-lm: mean of the tokens/s it reports at steps 20–60, peak from `mx.get_peak_memory()` after training; ours: median step time after step 5.

```bash
python benchmark/mlx_lm_data.py $MODEL data/DeepInfer data/mlxlm      # same 768-token windows as --task code
python -m mlx_lm convert --hf-path $MODEL -q --q-bits 4 --q-group-size 64 --mlx-path models/qwen3_4b_q4
python -m mlx_lm lora --model $MODEL --train --data data/mlxlm -c configs/mlx_lm_lora.yaml --num-layers -1 \
  --batch-size 4 --iters 60 --learning-rate 1e-4 --optimizer adamw --max-seq-length 768   # or --model models/qwen3_4b_q4
```

### Beside Qwen3.8-27B on Splash (medical LoRA, batch 2, 10 chat turns)

| Scheduling | First token | Decode |
|---|---|---|
| No training | 0.087 s | 103 tok/s |
| Run together | 0.161 s | 35.4 tok/s |
| Per-step preemption | 0.335 s | 83.8 tok/s |
| **Per-block preemption (TinyTune)** | **0.137 s** | **84.2 tok/s** |
