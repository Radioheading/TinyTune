# TinyTune: Native W8A8G8 LoRA Training on a MacBook with Millisecond-Level Preemption

Main results on one Apple M5 Max (48 GB), MLX 0.32.4, powermode 2. A value is "measured" when it is a direct wall-clock or step-time reading. An "estimated" value is labelled in place.

## Abstract

MacBooks run the local LLM that users keep open all day. A background LoRA job must not slow that LLM. TinyTune trains a FLUX.2-klein-base-4B DreamBooth LoRA in W8A8G8 on an M5 Max. The forward and dX GEMMs issue int8×int8→int32 products on the M5 matrix units, and the LoRA branch stays bf16. Fused kernels and a hand-written attention backward cut kernel time. Per-block preemption hands the GPU to an arriving chat request at a transformer-block boundary and resumes the step after the answer. On 500 steps at 512², the full system is 1.79× faster than a tuned mflux bf16 trainer. Its attention backward is 1.5–1.8× faster than MLX 0.32.4 and 3.1–3.3× faster than PyTorch MPS. With training in the background, decode reaches 83.5 tok/s against 26.0 tok/s when both run together, and follow-up first token is 0.13 s. Quality matches bf16.

## 1. Introduction

A MacBook is the machine a user works on all day. The local LLM sits in the same session as everything else. We measured Splash with Qwen3.8-27B-4bit at 106.2 tok/s of decode with no trainer running. With a LoRA trainer running beside it and no yield policy, decode falls to 26.0 tok/s. The user sees the drop in a chat window, from a background job that was supposed to customize a model.

This paper trains the LoRA on the same GPU without that drop. TinyTune has three parts. First, the frozen base GEMMs of the diffusion transformer run natively in int8. Weights, activations and the dX gradient are int8, with int32 accumulation. Second, the elementwise chain is fused and the attention backward is a single kernel. Third, the trainer yields to the LLM after each transformer block, not after a whole step.

Novelty: **First native W8A8G8 training on a MacBook, with optimized kernels and millisecond-level preemption.** Native means the forward and backward GEMMs execute on the M5 MPP `matmul2d` unit and accumulate int8×int8 into int32. The path does not dequantize weights into a float matmul. We do not claim the first on-device int8 training. PockEngine trained int8 models on a DSP before this work.

Contributions:

- A native W8A8G8 LoRA trainer. On 500 steps at 512², the full system is 1.79× faster than a tuned mflux bf16 trainer.
- Fused kernels and a hand-written attention backward. The backward is 1.5–1.8× faster than MLX 0.32.4 and 3.1–3.3× faster than PyTorch MPS.
- Per-block preemption. With a request arriving during training, decode is 83.5 tok/s against 26.0 tok/s for running both jobs together. Follow-up first token is 0.13 s.
- LoRA quality matches bf16 on DINO, CLIP-I and CLIP-T.

## 2. Related Work

**MLX quantized Linear (`QQLinear`).** MLX stores int8 weights and dequantizes them into a floating-point matmul on Metal. The GPU does not accumulate int8 products. This is simulated quantization: it saves memory, not GEMM time.

**QLoRA in mlx-lm and mflux.** These tools quantize the frozen weights. Training still runs bf16 or fp32 GEMMs and a bf16 backward pass. The activations and the gradient side are not int8.

**mflux W8A8.** mflux exposes 8-bit weights and 8-bit activations for inference. There is no int8 backward path, so it cannot train.

**PockEngine.** PockEngine performs on-device int8 training on a DSP. It does not run native int8 GEMMs on the Mac GPU.

TinyTune differs in all three places. The forward and dX GEMMs run int8×int8→int32 on the M5 matrix units. Activations are quantized per token. The gradient side is int8 as well. The LoRA branch stays bf16 and holds every trainable parameter.

## 3. Design

### 3.1 Native int8 W8A8G8

Only the frozen base linears inside the transformer blocks are quantized. The model has 5 double-stream and 20 single-stream blocks, 25 in total. Embedders, modulation projections outside the blocks, the final norm and projection, and the LoRA branch stay in bf16.

A base linear computes `y = x @ W.T + b` with `x: [T, K]` and `W: [N, K]`.

- Weight: symmetric int8, one fp32 scale per output channel. The weight is quantized once from bf16.
- Activation: symmetric int8, one fp32 scale per token. The scale is computed on the fly from the bf16 input.
- Forward: `y = (x_q @ W_q.T)_int32 * s_x[:, None] * s_w[None, :] + b`.
- Backward: only dX, because the base weight is frozen. The per-output-channel weight scale is folded into dY first, which is exact: `dY @ (s_w * W_q) = (dY * s_w) @ W_q`. The product is quantized per token, and `dX = (g_q @ W_q)_int32 * s_g[:, None]`.

Accumulation is exact int32. The epilogue runs in fp32 and casts to bf16. The kernel issues int8×int8→int32 on the MPP `matmul2d` unit; there is no dequantize-then-float matmul.

The format lowers peak memory. The 500-step run peaks at 19.93 GB for the bf16 baseline, 13.74 GB for W8A8G8 plus fusion, and 13.20 GB with the attention backward. The lower footprint leaves room for the LLM and for the memory handoff in Section 3.3.

### 3.2 Fused kernels and a hand-written attention backward

The elementwise chain is fused into few dispatches: SwiGLU plus concat, QK norm plus RoPE, LN modulation, and the gated residual. The linear glue rides inside the int8 kernel: the single-stream projection is unpacked in place, and the LoRA backward reuses the saved `h`.

The attention backward is one kernel. It computes `S = QK^T` and `dP = dO V^T` in the same pass, writes `P` and `scale * dS`, and leaves `dV`, `dK` and `dQ` as matmuls. The forward uses a flash forward that keeps `L`. Kernel shapes are `(1, 24, N, 128)` in bf16, with `N = 1536` at 512² and `N = 4608` at 1024². Section 4.2 measures the backward against MLX and PyTorch.

### 3.3 Per-block preemption

A request proxy raises a flag when a chat request arrives. The trainer checks the flag at a yield point, writes an ack, and pauses. The LLM prefill starts on the ack. When the answer ends, the flag clears and the trainer resumes. In the big-tier step graph used in Section 4.3, a flagged step is dropped and its buffers are freed before the ack. With `--stash-dir` the same checkpoint can also release the frozen transformer weights, for a 24 GB memory budget.

The yield point is a policy. `Run together` never yields. `Per-step preemption` yields after an optimizer step. `Per-block preemption` yields after each of the 25 transformer blocks. Block mode drops the in-flight step when it yields: one request costs at most one step of partial work, about 0.2–0.4 s in the tradeoff run. That drop is the price of answering sooner. Section 4.3 measures the tradeoff.

## 4. Evaluation

### 4.1 End-to-end training speed

Setup: DreamBooth dog at 512², rank 16, 60 LoRA layers, 500 steps, no gradient checkpointing, text encoder and VAE offloaded after encoding. Three arms:

- **S**: the mflux trainer with bf16 linear and bf16 attention. This is the strong baseline; every free setting is on.
- **F**: W8A8G8 base GEMMs plus the fused kernels.
- **F+O**: F plus the hand-written attention backward. This is the full system.

The order is S F FO FO F S, with two segments per arm (seeds 0 and 1). Wall clock covers the whole 500-step segment, from `TrainingRunner.train` to its return. It includes model load, data encoding, the int8 conversion, the steps and the LoRA save.

| Arm | Wall clock, s (seed 0 / seed 1) | Median step, ms | Peak, GB | GPU clock, MHz |
|---|---|---|---|---|
| S (mflux bf16) | 433.6 / 433.4 | 855.2 / 855.1 | 19.93 | 1238 / 1253 |
| F (W8A8G8 + fused) | 258.6 / 258.0 | 509.4 / 508.1 | 13.74 | 1186 / 1193 |
| F+O (full system) | 242.6 / 241.6 | 476.4 / 475.5 | 13.20 | 1167 / 1175 |

The full system is **1.79×** faster than S: `S/(F+O)` on wall clock, 2 segments per arm, paired 1.788 and 1.794. The rungs are S/F = 1.678× and F/(F+O) = 1.067×. The attention backward is inside the 1.79×; we do not multiply the rungs.

Peak memory is 19.93 GB for S, 13.74 GB for F and 13.20 GB for F+O.

Frequency: "bf16 runs averaged 5–7% higher GPU clock; we report wall-clock speedup without frequency normalization." S ran at 1238–1253 MHz and F+O at 1167–1175 MHz. We report no equal-clock converted number.

An earlier S/F ablation measured 1.70× (1.699×, 500 steps). That rung covers int8 plus fusion and does not include the attention backward. It is the middle rung of the ladder, not the headline.

### 4.2 Kernels

Setup: one backward pass on shape `(1, 24, N, 128)` in bf16, `N = 1536` (512²) and `N = 4608` (1024²). Our backward and MLX 0.32.4's SDPA VJP are timed as forward plus backward minus forward. PyTorch 2.15 MPS is timed as a pure `autograd.grad` with `retain_graph`. Order A B B A, two runs per arm.

| N | Ours, ms | MLX 0.32.4, ms | PyTorch MPS (pure), ms | Ours / MLX | Ours / PyTorch |
|---|---|---|---|---|---|
| 1536 | 2.066 / 2.138 | 3.682 / 3.741 | 6.806 / 7.243 | **1.77×** | **3.3×** |
| 4608 | 20.67 / 19.45 | 29.82 / 30.19 | 62.38 / 62.78 | **1.50×** | **3.1×** |

Our attention backward is **1.5–1.8× faster than MLX 0.32.4** and **3.1–3.3× faster than PyTorch MPS**. The PyTorch runs held a 3–8% higher GPU clock than ours, so the comparison is conservative.

Our flash forward is 15–25% slower than MLX: 0.93–0.99 ms against 0.75–0.86 ms at N = 1536, and 9.8–10.1 ms against 8.0–8.2 ms at N = 4608. Forward plus backward is still 1.25–1.5× faster. `metal-flash-attention` does not build on macOS 26.

### 4.3 Preemption tradeoff

Setup: the same Splash model (Qwen3.8-27B-4bit) and the same F+O trainer step graph. Only the yield policy changes. Each segment trains for 40 s alone as a speed reference, then sends 10 turns of one conversation over 150 s. Turn 0 carries a 3.5k-token document; the rest are follow-ups. Order A B C D D C B A, two segments per arm.

| Arm | Follow-up first token, median s | Decode, median tok/s | Training speed / solo |
|---|---|---|---|
| No training | 0.084 | 106.2 | n/a |
| Run together | 0.228 | 26.0 | 0.926 |
| Per-step preemption | 0.273 | 80.7 | 0.925 |
| Per-block preemption (ours) | **0.129** | **83.5** | **0.901** |

With training in the background, decode is **83.5 tok/s versus 26.0 tok/s** when both jobs run together, or **3.2×**. Follow-up first token is **0.13 s versus 0.27 s** for per-step preemption, or **2.1×**. Training keeps **90%** of its solo speed (0.901).

The cost of block mode is visible in the last column. Per-block yields 10 times per segment and drops the in-flight step, so training runs 2.4 points below per-step preemption (0.901 against 0.925). The LLM also decodes below its solo rate (80.7–83.5 against 106.2 tok/s). The GPU is hotter between turns, 69 °C against 44 °C, and the cause is not separated in this run.

![Training speed versus LLM latency for the four yield policies.](../m5_1127/tradeoff.png)

Figure: training speed versus LLM first token for No training, Run together, Per-step preemption and Per-block preemption (ours).

### 4.4 Quality

Setup: FLUX.2-klein-base-4B DreamBooth on two subjects. Each subject has 3 training seeds: can 5, 6, 7 and clock 3, 4, 5. Each run generates 25 prompts at inference seed 0. That gives 6 runs per arm. S is the mflux bf16 trainer. F+O is the full system. No LoRA is the base model.

| Arm | DINO ↑ | CLIP-I ↑ | CLIP-T ↑ | Runs |
|---|---|---|---|---|
| mflux bf16 (S) | 0.5909 | 0.7843 | 0.3054 | 6 |
| Ours (F+O) | 0.5986 | 0.7842 | 0.3065 | 6 |
| No LoRA | 0.2091 | 0.6480 | 0.3103 | 2 |

int8 training matches bf16 on all three metrics. The no-LoRA row shows that both LoRA arms move far above the base model on DINO and CLIP-I, the two subject-identity metrics. No-LoRA CLIP-T is slightly higher because CLIP-T scores text-image alignment, not subject identity.

### 4.5 1024²

TBD (1024² S/(F+O), running).

### 4.6 Base versus LoRA

![Base model (top) and the same prompt with our LoRA (bottom) for monster toy, can and clock.](base_vs_lora.png)

Figure: one image per cell at inference seed 0. Top row: base model. Bottom row: LoRA trained with W8A8G8 on M5. Prompts are "a sks monster toy on the beach", "a sks can on the beach" and "a sks clock on the beach". The base model draws a green dinosaur, an empty beach and a plain black alarm clock. The LoRA recovers the trained subject in all three cells. The monster LoRA comes from the 500-step parallel arm; can is the 498-step W8A8G8 plus fusion run at seed 6, and clock is the same recipe at seed 3.

## 5. Limitations

- One M5 Max, two segments per arm. Speed numbers have no confidence interval.
- Training speed is measured at 512² only. The 1024² run is still in progress (Section 4.5).
- S is not an official mflux option. We added bf16 linear and bf16 attention switches to the mflux trainer. Both change numerics. S quality is not scored separately.
- Per-block preemption trades 2.4 points of training throughput for a shorter wait, and it drops at most one in-flight step per request.
- Decode with training in the background stays below solo decode, 83.5 against 106.2 tok/s. The cause is not isolated.
- The kernel comparison covers MLX 0.32.4 and PyTorch 2.15 MPS on one machine.
- Quality covers two subjects and 6 runs per arm.

## Appendix A: Agent workflow, 1.52×

The workflow runs a full agent script (write a web page, train a LoRA, generate images) on the same machine. P is our parallel arm, B is the mflux strong baseline in parallel, Q is ours in serial. P/B = **1.520×** on whole-workflow wall clock (B 696.2 s, P 458.0 s; paired 1.518 and 1.523). P/Q = 1.426× (Q 653.2 s).

This number depends on the script. It contains five 30 s simulated user pauses, which are script settings, not measured user behaviour. The LLM share of the agent phase is 34.0% with those pauses and 64.9% without them. The B arm also exceeds physical memory: its processes peak at 54.8 GiB combined on a 48 GB machine, against 38.3 GiB for P. The mflux trainer alone peaks at 19.66 GB, against 13.69 GB for ours. Part of B's time is memory pressure, not compute. The workflow number is context for the design; it is not the headline.

## Appendix B: The 14× first token

The 14× first token comes from a measurement on 11-24. The trainer was mflux bf16 with gradient checkpointing, so one step took seconds. The machine had 48 GB. The request arrived 10% into a step, and it was a hot request. In that cell, per-block preemption answered 14.08× sooner than whole-step yielding.

With the current F+O trainer the same comparison is 2.1× (Section 4.3). The step is about 0.47 s, so there is less of a step left to wait for. The 14× is not comparable to the numbers in Section 4 and is not a headline.

## Appendix C: h200 simulation quality

The h200 simulation trains with the diffusers DreamBooth script and emulates W8A8G8 with `torch._int_mm`. It covers 57 run pairs across five subjects: dog, cat and dog6 with 3 training seeds each, can with 25 and clock with 23. Each run generates 100 images. On the pre-registered Gate 1′ subset, the combined loss-rate difference is −1.0 pp, below the 5 pp bound. The conclusion is the same as Section 4.4: same quality. Section 4.4 uses the M5 kernels; this appendix uses emulation.

## Appendix D: Earlier speed measurements

- Old ladder, S I F C C F I S: S/F = 1.676× at 500 steps, two segments per arm.
- Earlier reversed ablation, S J F F J S: S/F = 1.699× at 500 steps, two segments per arm.

Both are separate measurements from Section 4.1. They are reported here for continuity and are not combined with the 1.79×.

## Sources

Every number in the text maps to a file or to a #1 post. `results/m5_1127/` is a copy of the original summaries; the provenance file lists original paths and SHA-256.

| Number or claim | Value in text | Source |
|---|---|---|
| S/(F+O), full 500-step segment | 1.79× | `results/m5_1127/e1_summary.json` field `S_over_FO_total`; #1 7206487421 |
| Paired S/(F+O) | 1.788 / 1.794 | same file, `S_over_FO_total_pairs`; #1 7206487421 |
| S/F, F/(F+O) | 1.678× / 1.067× | same file, `S_over_F_total`, `F_over_FO_total`; #1 7206487421 |
| Wall clock, median step, peak GB, MHz for six runs | Section 4.1 table | same file, `runs.*.total_s` / `median_step_s` / `peak_metal_gb` / `gpu_timed`; #1 7206487421 |
| Setup: 500 steps, dog 512², rank 16, 60 layers, order S F FO FO F S, 2 segments | Section 4.1 | same file, `goal` and `order`; `benchmark/` ladder config; #1 7206487421 |
| 1.70× (1.699×) earlier S/F ablation | Section 4.1 | `results/abl60.json`; #1 7176334782 |
| Attention backward ms, N 1536 / 4608 | Section 4.2 table | `results/m5_1127/demo_v6_card.json`, `kernels.bwd_ms`; #1 7205398794 |
| Ours/MLX 1.77× / 1.50×, ours/PyTorch 3.3× / 3.1× | Section 4.2 | same file, ratios of `kernels.bwd_ms`; #1 7205398794 |
| Shape (1,24,N,128), bf16, A B B A, two runs, MLX 0.32.4 / PyTorch 2.15 MPS | Section 4.2 | `results/m5_1127/demo_v6_card.json`; #1 7205398794 |
| Flash forward 0.93–0.99 vs 0.75–0.86 ms (N=1536), 9.8–10.1 vs 8.0–8.2 ms (N=4608); 15–25% slower; fwd+bwd 1.25–1.5×; PyTorch clock 3–8% higher | Section 4.2 | #1 7205398794 |
| Setup: 40 s solo, 10 turns over 150 s, 3.5k-token turn 0, order A B C D D C B A, 2 segments | Section 4.3 | #1 7207029776 |
| Follow-up first token, decode, training speed per arm | Section 4.3 table | `results/m5_1127/e3_summary.json`, `*.ttft_hot_median_s`, `*.decode_median_tok_s`, `*.train_rel`; #1 7207029776 |
| 3.2× decode, 2.1× first token, 90% training | Section 4.3 | ratios of the preceding row; #1 7207029776 |
| 10 yields per segment, 0.2–0.4 s dropped per request, 2.4 points | Section 4.3 | #1 7207029776 |
| 69 °C vs 44 °C, cause not isolated | Section 4.3 | #1 7207029776 |
| Tradeoff figure | Section 4.3 | `results/m5_1127/tradeoff.png`; #1 7207029776 |
| DINO / CLIP-I / CLIP-T means for S, F+O, no LoRA | Section 4.4 table | `results/m5_1127/quality_s_vs_fo.json`, `arm_mean`; #1 7208205287 |
| Quality setup: can 5/6/7, clock 3/4/5, 25 prompts, inference seed 0, 6 runs | Section 4.4 | #1 7208205287 |
| 1024² placeholder | Section 4.5 | #1 7208306361 |
| Base versus LoRA image, prompts, monster 500 steps, can/clock 498 steps at seeds 6/3 | Section 4.6 | `/Users/Shared/dev/scratch/obs_mfa/basevslora/`; `results/report/base_vs_lora.png`; #1 7205508985 |
| Workflow 1.520×, 696.2 / 458.0 s, paired 1.518 / 1.523, 1.426× / 653.2 s | Appendix A | `results/m5_1127/workflow_v6_summary.json`, `means`; `results/report/workflow_section.md`; #1 7188137479 |
| 5 × 30 s pauses, 34.0% / 64.9% LLM share | Appendix A | same file, `agent_pause_s` / `agent_llm_share` / `agent_llm_share_no_pause`; #1 7188137479 |
| B peak 54.8 GiB, P 38.3 GiB, trainer 19.66 / 13.69 GB | Appendix A | same file, `max_total_gib` / `trainer_peak_metal_gb`; #1 7188137479 |
| 14.08× first token, old trainer and conditions | Appendix B | `results/preempt_naive_48gb.json`, `multiples["0.1_hot"]["step"]["ttft"]`; #1 7207029776 |
| 0.47 s per step for F+O | Appendix B | `results/m5_1127/e1_summary.json`, `runs[...F+O s0].median_step_s`; #1 7206487421 |
| 57 run pairs, 5 subjects, 100 images per run, −1.0 pp, 5 pp bound | Appendix C | `results/report/quality_section.md` Section 2; `results/m4/stats.json` |
| Old ladder S/F = 1.676× | Appendix D | `results/ladder60.json`; #1 7169870462 |
| Earlier ablation S/F = 1.699× | Appendix D | `results/abl60.json`; #1 7176334782 |
| Related Work framing: QQLinear simulated, QLoRA weights only, mflux W8A8 inference only, PockEngine DSP | Section 2 | `docs/goal_1127.md`, "新故事" |
| W8A8G8 format, 5 + 20 blocks, int32 accumulation, dX-only | Section 3.1 | `tinytune/quant.py` module docstring; `tinytune/sched/trainer.py` |
| Yield policies `none` / `step` / `block`; `--stash-dir` and the 24 GB budget | Section 3.3 | `tinytune/sched/trainer.py` module docstring |
