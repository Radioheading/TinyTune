# TinyTune: Preemptible W8A8G8 Private LoRA Fine-Tuning Alongside Local LLMs

[[Report](paper/tinytune_report_ieee.pdf)] [[Poster](poster/tinytune_poster.pdf)] [[LLM tasks](docs/llm_lora.md)]

TinyTune fine-tunes LoRAs on private data (photos, medical records, company code) on a MacBook, while a local LLM agent keeps running on the same GPU. Our innovations include:

- **Native W8A8G8 training.** The frozen base model's forward and input-gradient GEMMs run as int8 × int8 → int32 on the M5 matrix units; the LoRA branch stays in BF16.
- **Fused kernels.** Element-wise operators and the LoRA branch are fused into the int8 GEMMs, and the attention backward is a single fused kernel, which keeps intermediate tensors on-chip instead of writing them to GPU memory and reading them back. This cuts memory traffic and kernel launches: the element-wise fusion alone makes training 1.23× faster, and the fused attention backward takes 2.1 ms per layer vs. 3.7 ms in MLX.
- **Block-level preemption.** When the LLM receives a request, training yields the GPU at the next transformer block instead of finishing the whole training step, so the LLM's first token arrives in 129–137 ms instead of 273–335 ms.

![TinyTune on three private-data tasks](assets/overview.png)

## Results on an Apple M5 Max (48 GB)

The same training stack runs three tasks. PubMedQA and DeepInfer are public stand-ins for private data; DeepInfer was released in October 2026, after the model.

| Task | Method | Quality | Training time | Speedup | Peak GPU memory |
|---|---|---|---|---|---|
| Photos → images<br><sub>FLUX.2-klein-base-4B · DINO · base model 0.209</sub> | BF16 LoRA (mflux) | 0.591 | 434 s | 1.00× | 19.9 GB |
| | **TinyTune** | **0.599** | **242 s** | **1.79×** | **13.2 GB** |
| Medical QA<br><sub>Qwen3-4B · PubMedQA accuracy % · base model 29.80</sub> | BF16 LoRA | 76.00 | 370 s | 1.00× | 26.4 GB |
| | **TinyTune** | **75.60** | **289 s** | **1.28×** | **22.4 GB** |
| Company code<br><sub>Qwen3-4B · project-name exact % · base model 46.60</sub> | BF16 LoRA | 57.73 | 408 s | 1.00× | 32.2 GB |
| | **TinyTune** | **56.93** | **323 s** | **1.26×** | **28.4 GB** |

- **Images:** 500 steps vs. mflux BF16 at 512²; DINO is the mean over the can and clock subjects, 3 training seeds each, 25 prompts.
- **Qwen3-4B:** 250 steps vs. a BF16 base on the same code path, mean of 3 seeds, held-out test splits. Setup and commands: [docs/llm_lora.md](docs/llm_lora.md).

### Image customization (FLUX.2-klein-base-4B, DreamBooth)

Training a FLUX.2-klein-base-4B LoRA for 500 steps:

| | Time | Speedup | Peak GPU memory |
|---|---|---|---|
| mflux BF16, 512² | 434 s | 1.00× | 19.9 GB |
| **TinyTune, 512²** | **242 s** | **1.79×** | **13.2 GB** |
| mflux BF16, 1024² | 1820 s | 1.00× | 42.2 GB |
| **TinyTune, 1024²** | **1031 s** | **1.77×** | **32.1 GB** |

### Local LLM alongside training

Qwen3.8-27B (4-bit, Splash) answers 10 chat turns while a LoRA trains in the background:

| | FLUX LoRA: first token | FLUX LoRA: decode | Qwen3-4B LoRA: first token | Qwen3-4B LoRA: decode |
|---|---|---|---|---|
| No training | 84 ms | 106 tok/s | 87 ms | 103 tok/s |
| Run together | 228 ms | 26 tok/s | 161 ms | 35 tok/s |
| Per-step preemption | 273 ms | 81 tok/s | 335 ms | 84 tok/s |
| **Per-block preemption (ours)** | **129 ms** | **84 tok/s** | **137 ms** | **84 tok/s** |

Training keeps 0.90× (FLUX) and 0.90× (Qwen3-4B) of its speed when running alone.

## Installation

Requires an Apple silicon Mac with Metal 4 `matmul2d` support (tested on M5 Max, macOS 26).

```bash
git clone https://github.com/Radioheading/TinyTune.git
cd TinyTune
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

FLUX.2-klein-base-4B is downloaded by mflux on first use.

## Data

DreamBooth subjects from [google/dreambooth](https://huggingface.co/datasets/google/dreambooth):

```bash
python scripts/prepare_data.py dog 512 data/dog512
python scripts/prepare_data.py monster_toy 1024 data/monster1024
python scripts/prepare_data.py monster_toy 512 data/monster512   # for the preemption run
```

## Reproduce

### Training speed and memory

```bash
scripts/run_speed.sh 512     # about 25 min
scripts/run_speed.sh 1024    # about 100 min
```

Each run trains 500 steps, interleaving mflux BF16 and TinyTune (mflux, TinyTune, TinyTune, mflux), and prints the mean time, speedup and peak GPU memory. GPU frequency and power are logged with `tools/gpustat.sh` (no sudo). We do not normalize for GPU clock; in our runs mflux ran at a 5–13% higher clock.

### Image quality (DINO, CLIP-I, CLIP-T)

Scoring needs `pip install torch transformers` (DINOv2-base and CLIP ViT-B/16 are downloaded on first use).

```bash
python scripts/prepare_data.py can 512 data/can512
python scripts/prepare_data.py clock 512 data/clock512
for s in 5 6 7; do for arm in mflux tinytune; do scripts/run_quality.sh can $arm $s; done; done
for s in 3 4 5; do for arm in mflux tinytune; do scripts/run_quality.sh clock $arm $s; done; done
scripts/run_quality.sh can base; scripts/run_quality.sh clock base
python scripts/summarize_quality.py
```

Each run trains a LoRA for 498 steps at 512², generates the 25 standard DreamBooth prompts with inference seed 0 (`benchmark/dreambooth_gen.py`), and scores every image against the subject's training photos (`benchmark/dreambooth_score.py`): DINO and CLIP-I are the mean cosine similarity to the photos, CLIP-T the similarity to the prompt. One run takes about 11 minutes (4 min training, 7 min generation).

### Preemption

This needs [Splash](https://github.com/incoai/splash) 1.7.2 (commit `2afc7337`) built from source, and the Qwen3.8-27B-4bit model directory that Splash resolves for `mlx-community/Qwen3.8-27B-4bit` (the directory containing `config.json`, `target/`, `draft/` and `tokenizer/`).

```bash
scripts/run_preempt.sh /path/to/splash /path/to/qwen3.8-27b-4bit   # about 40 min
```

It runs four arms (no training, run together, per-step, per-block), interleaved A B C D D C B A. In each run, training runs alone for 40 s, then 10 chat turns of one conversation are sent 15 s apart (the first turn carries a 3.5k-token document, up to 128 output tokens per turn). It prints the median first-token latency of follow-up turns, the median decode speed, and the training speed relative to training alone.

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
  bench_tradeoff.py, analyze_tradeoff.py  one preemption run / summary
  bench_attn_bwd.py                     attention backward microbenchmark
  dreambooth_gen.py, dreambooth_score.py  evaluation images and their DINO / CLIP scores
configs/            mflux training configs (rank-16 LoRA on 60 layers)
scripts/            data preparation and the reproduction scripts (speed, quality, preemption)
tools/              GPU frequency / power sampler
tinytune/llm/       Qwen3 LoRA on the same kernels: model, trainer, medical QA and code tasks
scripts/run_llm_lora.sh               train + evaluate one LLM-task arm (docs/llm_lora.md)
paper/              report (LaTeX, IEEE format in main_ieee.tex) and figure scripts
poster/             poster source (HTML) and PDF
```

Tests: `python -m pytest tests`.
