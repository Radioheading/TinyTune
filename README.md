# TinyTune: Preemptible W8A8G8 Private LoRA Fine-Tuning Alongside Local LLMs

[[Report](paper/tinytune_report_ieee.pdf)] [[Poster](poster/tinytune_poster.pdf)] [[LLM tasks](docs/llm_lora.md)]

TinyTune fine-tunes LoRAs on private data (photos, medical records, company code) on a MacBook, while a local LLM agent keeps running on the same GPU. Our innovations include:

- **Native W8A8G8 training.** The frozen base model's forward and input-gradient GEMMs run as int8 × int8 → int32 on the M5 matrix units; the LoRA branch stays in BF16.
- **Fused kernels.** Element-wise operators and the LoRA branch are fused into the int8 GEMMs, and the attention backward is a single fused kernel, which keeps intermediate tensors on-chip instead of writing them to GPU memory and reading them back.
- **Block-level preemption.** When the LLM receives a request, training yields the GPU at the next transformer block instead of finishing the whole training step.

![TinyTune on three private-data tasks](assets/overview.png)

## Demo

![TinyTune demo](assets/demo.gif)

The same DreamBooth LoRA (500 steps at 512²) trained by mflux BF16 and by TinyTune on one M5 Max, then the three techniques and the generated images. Full video with sound: [assets/tinytune_demo.mp4](assets/tinytune_demo.mp4) (53 s).

**Live demo.** [docs/live_demo.md](docs/live_demo.md) ([中文](docs/live_demo_zh.md)) runs it live in under 5 minutes: TinyTune trains a LoRA while the local LLM answers questions, then the trained model generates images. `scripts/live_demo.py` has the commands.

## Results on an Apple M5 Max (48 GB)

The same training stack runs three tasks. PubMedQA and DeepInfer are public stand-ins for private data; DeepInfer was released in October 2026, after the model.

#### Photos → images (FLUX.2-klein-base-4B, 500 steps at 512², can + clock subjects, 3 seeds each, 25 prompts)

| Method | DINO | Training time | Speedup | Peak GPU memory |
|---|---|---|---|---|
| Base model | 0.209 | – | – | – |
| BF16 LoRA (mflux) | 0.591 | 434 s | 1.00× | 19.9 GB |
| **TinyTune** | **0.599** | **242 s** | **1.79×** | **13.2 GB** |

#### Medical QA (Qwen3-4B, 250 steps, 500 held-out PubMedQA questions, 3 seeds)

| Method | PubMedQA accuracy % | Training time | Speedup | Peak GPU memory |
|---|---|---|---|---|
| Base model | 29.80 | – | – | – |
| BF16 LoRA (same code path) | 76.00 | 370 s | 1.00× | 26.4 GB |
| **TinyTune** | **75.60** | **289 s** | **1.28×** | **22.4 GB** |

#### Company code (Qwen3-4B, 250 steps, 1000 names in 27 held-out DeepInfer files, 3 seeds)

| Method | Project-name exact % | Training time | Speedup | Peak GPU memory |
|---|---|---|---|---|
| Base model | 46.60 | – | – | – |
| BF16 LoRA (same code path) | 57.73 | 408 s | 1.00× | 32.2 GB |
| **TinyTune** | **56.93** | **323 s** | **1.26×** | **28.4 GB** |

#### Against mlx-lm (Qwen3-4B, company-code data, 60 steps, batch 4 × 768, rank-16 LoRA on all linears)

| Method | Training tokens/s | Speedup | Peak GPU memory |
|---|---|---|---|
| mlx-lm 0.32.2 BF16 LoRA | 1780 | 1.00× | 33.8 GB |
| mlx-lm 0.32.2 4-bit QLoRA | 1564 | 0.88× | 26.7 GB |
| BF16 LoRA (same code path) | 1892 | 1.06× | 32.2 GB |
| **TinyTune** | **2428** | **1.36×** | **28.4 GB** |

### Image customization at two resolutions (FLUX.2-klein-base-4B LoRA, DreamBooth, 500 steps)

| | Time | Speedup | Peak GPU memory |
|---|---|---|---|
| mflux BF16, 512² | 434 s | 1.00× | 19.9 GB |
| **TinyTune, 512²** | **242 s** | **1.79×** | **13.2 GB** |
| mflux BF16, 1024² | 1820 s | 1.00× | 42.2 GB |
| **TinyTune, 1024²** | **1031 s** | **1.77×** | **32.1 GB** |

### Local LLM alongside training (Qwen3.8-27B 4-bit on Splash, 10 chat turns while a LoRA trains)

| | FLUX LoRA: first token | FLUX LoRA: decode | Qwen3-4B LoRA: first token | Qwen3-4B LoRA: decode |
|---|---|---|---|---|
| No training | 84 ms | 106 tok/s | 87 ms | 103 tok/s |
| Run together | 228 ms | 26 tok/s | 161 ms | 35 tok/s |
| Per-step preemption | 273 ms | 81 tok/s | 335 ms | 84 tok/s |
| **Per-block preemption (ours)** | **129 ms** | **84 tok/s** | **137 ms** | **84 tok/s** |

## Installation

Requires an Apple silicon Mac with Metal 4 `matmul2d` support (tested on M5 Max, macOS 26).

```bash
git clone https://github.com/Radioheading/TinyTune.git
cd TinyTune
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

FLUX.2-klein-base-4B is downloaded by mflux on first use. The image-quality scores need `torch` and `transformers`, the LLM tasks `mlx-lm` and `datasets`; all are in `requirements.txt`.

## Data

DreamBooth subjects from [google/dreambooth](https://huggingface.co/datasets/google/dreambooth):

```bash
python scripts/prepare_data.py dog 512 data/dog512
python scripts/prepare_data.py monster_toy 1024 data/monster1024
python scripts/prepare_data.py monster_toy 512 data/monster512   # for the preemption run
python scripts/prepare_data.py can 512 data/can512               # for image quality
python scripts/prepare_data.py clock 512 data/clock512
```

Medical QA ([PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA), pqa_labeled) and company code ([DeepInfer](https://github.com/deepseek-ai/DeepInfer), commit `a679bb8`):

```bash
python -c "from datasets import load_dataset; load_dataset('qiaojin/PubMedQA', 'pqa_labeled').save_to_disk('data/pubmedqa_labeled')"
git clone https://github.com/deepseek-ai/DeepInfer data/DeepInfer && git -C data/DeepInfer checkout a679bb8
```

Qwen3-4B as an mlx_lm directory (`config.json`, safetensors, tokenizer files). FLUX.2-klein-base-4B ships one as its text encoder: link `text_encoder/*` and `tokenizer/*` of its Hugging Face snapshot into one directory, e.g. `models/qwen3_4b`.

## Reproduce

### Training speed and memory

```bash
scripts/run_speed.sh 512     # about 25 min
scripts/run_speed.sh 1024    # about 100 min
```

Trains mflux BF16 and TinyTune for 500 steps each, interleaved (mflux, TinyTune, TinyTune, mflux), and prints the mean time, speedup and peak GPU memory.

### Image quality (DINO, CLIP-I, CLIP-T)

Scoring needs `pip install torch transformers` (DINOv2-base and CLIP ViT-B/16 are downloaded on first use).

```bash
for s in 5 6 7; do for arm in mflux tinytune; do scripts/run_quality.sh can $arm $s; done; done
for s in 3 4 5; do for arm in mflux tinytune; do scripts/run_quality.sh clock $arm $s; done; done
scripts/run_quality.sh can base; scripts/run_quality.sh clock base
python scripts/summarize_quality.py
```

Each run trains a LoRA for 498 steps at 512², generates the 25 standard DreamBooth prompts with inference seed 0 (`benchmark/dreambooth_gen.py`), and scores every image against the subject's training photos (`benchmark/dreambooth_score.py`): DINO and CLIP-I are the mean cosine similarity to the photos, CLIP-T the similarity to the prompt. One run takes about 11 minutes (4 min training, 7 min generation).

### Medical QA and company code (Qwen3-4B)

```bash
export MODEL=models/qwen3_4b
for s in 0 1 2; do for arm in bf16c int8_fused; do
  SEED=$s DATA=data/pubmedqa_labeled scripts/run_llm_lora.sh medical $arm
  SEED=$s DATA=data/DeepInfer        scripts/run_llm_lora.sh code    $arm
done; done
python benchmark/llm_eval.py $MODEL data/pubmedqa_labeled results/llm_lora/medical_base/eval.json --arm bf16c --chat
python benchmark/llm_eval.py $MODEL data/DeepInfer results/llm_lora/code_base/eval.json --arm bf16c --task code_ident
python scripts/summarize_llm.py
```

Each run trains 250 steps (batch 4, sequence 768, rank-16 LoRA on every linear of all 36 layers) and evaluates on the held-out split: 500 PubMedQA questions (accuracy), or 1000 project-defined names in 27 held-out DeepInfer files (exact completion). `bf16c` is the BF16 base on the same code path; `int8_fused` is TinyTune (`int8` drops the fusions). One run takes 6–10 minutes. Details: [docs/llm_lora.md](docs/llm_lora.md).

### Preemption

This needs [Splash](https://github.com/incoai/splash) 1.7.2 (commit `2afc7337`) built from source, and the Qwen3.8-27B-4bit model directory that Splash resolves for `mlx-community/Qwen3.8-27B-4bit` (the directory containing `config.json`, `target/`, `draft/` and `tokenizer/`).

```bash
scripts/run_preempt.sh /path/to/splash /path/to/qwen3.8-27b-4bit   # FLUX LoRA in the background, about 40 min
TRAINER=qwen MODEL=models/qwen3_4b DATA=data/pubmedqa_labeled \
  scripts/run_preempt.sh /path/to/splash /path/to/qwen3.8-27b-4bit   # Qwen3-4B medical LoRA
```

It runs four arms (no training, run together, per-step, per-block), interleaved A B C D D C B A. In each run, training runs alone for 40 s, then 10 chat turns of one conversation are sent 15 s apart (the first turn carries a 3.5k-token document, up to 128 output tokens per turn). For each run it prints the median first-token latency, the median decode speed, and the training speed relative to training alone; the [Local LLM alongside training](#local-llm-alongside-training-qwen38-27b-4-bit-on-splash-10-chat-turns-while-a-lora-trains) table reports the mean of each arm's two runs.

## Code

```
tinytune/
  quant.py          W8A8G8 format (per-channel weights, per-token activations / gradients)
  lora.py           int8 base linears with fused LoRA, fused attention and element-wise blocks
  ops/              Metal kernels: int8 GEMM, fused element-wise ops, attention backward
  sched/trainer.py  block-by-block trainer that yields to the LLM
  sched/proxy.py    OpenAI-compatible proxy in front of the LLM server; raises the yield flag
benchmark/
  mflux_baseline.py, int8_baseline.py   500-step training runs (mflux BF16 / TinyTune)
  bench_tradeoff.py, analyze_tradeoff.py  one preemption run (FLUX or Qwen3-4B trainer) / summary
  bench_attn_bwd.py                     attention backward microbenchmark
  dreambooth_gen.py, dreambooth_score.py  evaluation images and their DINO / CLIP scores
  llm_eval.py                           medical QA accuracy / code name completion of a Qwen3-4B (+ LoRA)
configs/            mflux training configs (rank-16 LoRA on 60 layers)
scripts/            data preparation and the reproduction scripts (speed, quality, preemption)
tools/              GPU frequency / power sampler
tinytune/llm/       Qwen3 LoRA on the same kernels: model, trainer, medical QA and code tasks
scripts/run_llm_lora.sh               train + evaluate one LLM-task arm; summarize_llm.py averages them
paper/              report (LaTeX, IEEE format in main_ieee.tex) and figure scripts
poster/             poster source (HTML) and PDF
```

## Tests

`python -m pytest tests` (89 tests, about 20 s on an M5 Max; the kernel tests need the GPU).

| File | What it checks |
|---|---|
| `test_quant.py` | numpy reference of W8A8G8: rounding error bound, linear forward / dX within 2% of fp32 |
| `test_int8_gemm.py` | int8 quantize and GEMM kernels against the numpy reference (codes, scales, both layouts, long rows, addend epilogue) |
| `test_fused.py` | fused element-wise kernels (SwiGLU, q / k RMSNorm + RoPE, LayerNorm + modulation, gated residual) against stock mflux ops, forward and VJP |
| `test_flash_attn.py`, `test_attn_bwd.py` | fused attention backward against an fp32 reference and MLX's VJP |
| `test_sched.py` | preemption: yield flag and acknowledgement, LLM proxy, state checkpoint, memory release |
| `test_memory.py` | releasing and restoring frozen weights is bit-exact |
| `test_trainer_steps.py` | the trainer stops at `--max-steps` and saves the last adapter |
