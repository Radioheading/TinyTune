# TinyTune: Native W8A8G8 LoRA Training on a MacBook

[[Report](paper/tinytune_report.pdf)] [[Poster](poster/tinytune_poster.pdf)]

TinyTune trains diffusion-model LoRAs on Apple silicon while a local LLM keeps running on the same GPU.

- **Native W8A8G8 training.** The frozen base model's forward and input-gradient GEMMs run as int8 × int8 → int32 on the M5 matrix units; the LoRA branch stays in BF16.
- **Fused kernels.** Element-wise operators and the LoRA branch are fused into the int8 GEMMs, and the attention backward is a single fused kernel.
- **Block-level preemption.** When the LLM receives a request, training yields the GPU at the next transformer block.

![teaser](assets/teaser.png)

On an Apple M5 Max (48 GB), training a FLUX.2-klein-base-4B LoRA for 500 steps:

| | Time | Speedup | Peak GPU memory |
|---|---|---|---|
| mflux BF16, 512² | 434 s | 1.00× | 19.9 GB |
| **TinyTune, 512²** | **242 s** | **1.79×** | **13.2 GB** |
| mflux BF16, 1024² | 1820 s | 1.00× | 42.2 GB |
| **TinyTune, 1024²** | **1031 s** | **1.77×** | **32.1 GB** |

With LoRA training in the background, Qwen3.8-27B (4-bit, Splash):

| | First token | Decode | Training speed |
|---|---|---|---|
| No training | 84 ms | 106 tok/s | – |
| Run together | 228 ms | 26 tok/s | 0.93 |
| Per-step preemption | 273 ms | 81 tok/s | 0.93 |
| **Per-block preemption (ours)** | **129 ms** | **84 tok/s** | 0.90 |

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
configs/            mflux training configs (rank-16 LoRA on 60 layers)
scripts/            data preparation and the two reproduction scripts
tools/              GPU frequency / power sampler
paper/              report (LaTeX) and figure scripts
poster/             poster source (HTML) and PDF
```

Tests: `python -m pytest tests`.
