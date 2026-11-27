# TinyTune: Native W8A8G8 LoRA Training on a MacBook with Millisecond-Level Preemption

All measurements are on one Apple M5 Max (48 GB) with MLX 0.32.4 and powermode 2. Every number is a direct wall-clock, step-time or latency reading unless it is labelled otherwise, and the Sources table at the end maps each one to a file or a #1 post.

## Abstract

Fine-tuning diffusion models with LoRA on personal devices enables private, personalized image generation. However, a MacBook is also where users run their local LLM all day, and the two workloads compete for the same GPU: running a LoRA trainer next to the LLM cuts its decode speed from 106 to 26 tokens/s. Moreover, existing low-bit training on Apple GPUs either quantizes only the weights or dequantizes to bf16 before the matmul, so it saves memory but not time. In this paper, we propose TinyTune, a system that trains LoRA natively in int8 on a MacBook while keeping the local LLM responsive. TinyTune runs the forward and backward GEMMs of the frozen base model as int8×int8→int32 products on the M5 matrix units (W8A8G8), fuses the element-wise operators and the LoRA branch into these kernels, and replaces the attention backward with a hand-written kernel. To protect the LLM, TinyTune checks for chat requests at the end of the forward pass and after each block of the backward pass, drops the in-flight step when a request arrives, and recomputes that step after the answer. On an Apple M5 Max, TinyTune trains a FLUX.2-klein-base-4B DreamBooth LoRA 1.79× faster than mflux in bf16 at 512² (1.77× at 1024²) with the same quality, and its attention backward is 1.5–1.8× faster than MLX. With training in the background, the LLM decodes 3.2× faster than when both jobs run together and its first token arrives 2.1× sooner than with step-level yielding, while training keeps 90% of its solo speed.

## 1. Introduction

Personalizing a text-to-image model with a few photos of one subject is a common use of LoRA fine-tuning, and doing it on the user's own laptop keeps those photos private. The workload is substantial even for a small model: a 500-step DreamBooth LoRA of FLUX.2-klein-base-4B at 512² takes 434 s and peaks at 19.93 GB on an M5 Max with a tuned mflux bf16 trainer. A laptop, however, is not an idle training server. The same machine runs the user's local LLM for most of the day; on our M5 Max, Splash serving Qwen3.8-27B-4bit decodes at 106.2 tokens/s when nothing else uses the GPU.

A critical issue in on-device fine-tuning is therefore that the trainer and the LLM share one GPU, and the sharing is very uneven. When the two jobs simply run together, the trainer keeps 92.6% of its solo speed while the LLM's decode falls from 106.2 to 26.0 tokens/s, and the first token of a follow-up turn takes 0.228 s instead of 0.084 s. To the user, a job that was supposed to run quietly in the background shows up as a chat window that suddenly types far more slowly. Making training cheaper helps only partly, because any time the trainer holds the GPU is time the LLM waits.

Existing tools address neither side well. On the compute side, low-bit training on Apple GPUs does not run low-bit arithmetic: MLX `QQLinear` quantizes weights, activations and gradients (mxfp8/nvfp4), but on Metal it dequantizes to bf16 before the matmul, so it simulates low precision, and the QLoRA paths in mlx-lm and mflux quantize only the frozen weights and still compute in bf16. mflux does run W8A8 GEMMs on the M5 matrix units, but only for inference. On the scheduling side, the two simple policies are to let the jobs run together, which produces the slowdown above, or to have the trainer yield after each optimizer step. A step of our trainer takes about 0.48 s, so step-level yielding still leaves the follow-up first token at 0.273 s. These limitations emphasize the need for a trainer that both computes less per step and returns the GPU at a finer granularity than a step.

In this paper, we build on two observations (Figure 1). First, the M5 GPU has int8 matrix units (MPP `matmul2d`) that accumulate int8×int8 into int32, and to our knowledge no existing training path on the Mac issues its GEMMs to them. Second, a diffusion transformer step is a sequence of 25 blocks with natural boundaries, and the LLM needs the GPU only for short, bursty requests, so the trainer can give the GPU back at a block boundary instead of waiting for the step to finish. Based on these insights, we propose TinyTune, a LoRA trainer for Apple GPUs that runs the frozen base model natively in W8A8G8 and yields to the LLM inside the step.

![LLM decode speed, follow-up first token and training speed for four ways of sharing the GPU.](../m5_1127/tradeoff_bars.png)

**Figure 1.** Sharing one M5 Max GPU between a local LLM (Qwen3.8-27B-4bit) and the F+O trainer under four policies: No training, Run together, Per-step preemption and Per-block preemption (TinyTune, the only coloured bar). The left panel shows the LLM's decode speed (higher is better), the middle panel the first token of follow-up turns (lower is better), and the right panel training speed relative to training alone (higher is better; n/a without training). Values are medians over two segments per policy. Per-block preemption keeps decode at 83.5 tokens/s against 26.0 when both jobs run together and has the shortest first token among the training policies, 0.13 s, while training runs at 0.90 of its solo speed.

TinyTune has three components. The frozen base linears inside the transformer blocks run as int8×int8→int32 GEMMs in both the forward pass and the dX backward pass, with per-token activation and gradient scales and per-channel weight scales, while the LoRA branch and all trainable parameters stay in bf16 (Section 3.1). The element-wise chain and the LoRA branch's additions are fused into few dispatches and into the int8 GEMM epilogue, and the attention backward is a hand-written kernel (Section 3.2). Finally, a request proxy flags each chat request, and the trainer checks the flag at the end of the forward pass and after each block of the backward pass, drops the in-flight step when the flag is set, and recomputes the same step after the answer (Section 3.3). On a 500-step DreamBooth run at 512², the full system is 1.79× faster than a tuned mflux bf16 trainer and lowers peak memory from 19.93 to 13.20 GB, with DINO, CLIP-I and CLIP-T scores matching bf16. With a chat running against the trainer, the LLM decodes at 83.5 tokens/s instead of 26.0 tokens/s, and the follow-up first token is 0.13 s instead of 0.27 s with step-level yielding.

## 2. Related Work

Low-bit training on Apple GPUs has so far traded memory, not time: MLX `QQLinear` quantizes weights, activations and gradients (mxfp8/nvfp4) but dequantizes to bf16 before the matmul on Metal, and mlx-lm QLoRA and mflux LoRA training quantize only the frozen weights. Native int8 GEMMs do run on the M5 in mflux W8A8 and in several inference-only projects, but these paths have no backward pass and mflux disables W8A8 together with LoRA. Integer and fully quantized training methods such as Jetfire, SwitchBack and IntLoRA target CUDA GPUs, and PockEngine performs integer training on DSPs and microcontrollers while its Apple M1 backend compiles the training graph to Metal without int8. To our knowledge, TinyTune is the first system that trains on a MacBook with both the forward and the backward GEMMs executed natively in int8 on the GPU matrix units. We do not claim the first on-device int8 training.

## 3. Design

### 3.1 Native int8 W8A8G8

TinyTune quantizes only the frozen base linears inside the transformer blocks. FLUX.2-klein-base-4B has 5 double-stream and 20 single-stream blocks, 25 in total; the embedders, the modulation projections outside the blocks, the final norm and projection, and the LoRA branch stay in bf16. A base linear computes `y = x @ W.T + b` with `x: [T, K]` and `W: [N, K]`. The weight is quantized once from bf16 to symmetric int8 with one fp32 scale per output channel, and the activation is quantized on the fly to symmetric int8 with one fp32 scale per token, so the forward pass is `y = (x_q @ W_q.T)_int32 * s_x[:, None] * s_w[None, :] + b`.

Because the base weight is frozen, the backward pass needs only dX. TinyTune first folds the per-output-channel weight scale into dY, which is exact because `dY @ (s_w * W_q) = (dY * s_w) @ W_q`, then quantizes the product per token and computes `dX = (g_q @ W_q)_int32 * s_g[:, None]`. Both GEMMs issue int8×int8→int32 on the MPP `matmul2d` unit with exact int32 accumulation, and the epilogue applies the scales in fp32 and casts to bf16; there is no dequantize-then-float matmul anywhere on this path. The format also lowers memory: the 500-step run peaks at 19.93 GB for the bf16 baseline and at 13.74 GB with W8A8G8 and fusion, which leaves more room for the LLM on the same machine.

### 3.2 Fused kernels and attention backward

TinyTune fuses three groups of operators. The first group is element-wise: RMSNorm with RoPE on the query and key, SwiGLU with its concatenation, the LN modulation, and the gated residual each run as one dispatch instead of a chain of small ones. The second group is the LoRA branch, which can only be fused together with the int8 GEMM. In the forward pass, the int8 GEMM epilogue adds the LoRA output to the base output, and in the backward pass it adds the LoRA contribution to dX, so neither addition needs its own dispatch. The LoRA backward also reuses `h = xA` saved in the forward pass instead of recomputing it. In the single-stream blocks, a separate fused kernel reads the output of the int8 QKV-MLP projection in place and produces q and k (with RMSNorm and RoPE), v and the SwiGLU input without split copies. The rank-16 LoRA products themselves remain bf16 matmuls; an option that also moves them into the epilogue (`--lora-epilogue`) is off by default and is not part of the final system. Because the LoRA fusion exists only on the int8 path and the final configuration enables the in-place unpacking together with it, we count the gain of this group together with the int8 GEMMs (J/F in Section 4.1) rather than separately.

The third component is the attention backward. MLX computes the SDPA VJP with its own fused kernel, and PyTorch MPS falls back to the math path when gradients are needed. TinyTune instead uses a hand-written kernel that computes `S = QK^T` and `dP = dO V^T` in the same pass and writes `P` and `scale * dS`, leaving `dV`, `dK` and `dQ` as matmuls; the forward pass uses a flash forward that keeps the log-sum-exp `L` for the backward. The kernel shapes are `(1, 24, N, 128)` in bf16, with `N = 1536` at 512² and `N = 4608` at 1024². Section 4.2 compares this backward against MLX and PyTorch.

### 3.3 Per-block preemption

A request proxy sits in front of the LLM server and raises a flag when a chat request arrives. The trainer polls this flag at fixed yield points; when it sees the flag, it writes an acknowledgement and pauses, the LLM starts prefill on the acknowledgement, and the flag clears when the answer ends. The yield point defines the policy. Run together never yields, Per-step preemption yields only after an optimizer step, and Per-block preemption, which is TinyTune's policy, checks the flag at the end of the forward pass and after the gradients of each transformer block are computed in the backward pass. The forward pass itself has no check inside it, so the block granularity applies to the backward pass only.

Preemption inside a step does not resume the step. TinyTune's trainer evaluates the step graph without recomputation (the big memory tier), and a half-finished step holds activations and partial gradients that a resume would have to keep alive while the LLM runs. Instead, when the flag is set at a yield point, the trainer drops the step, frees its buffers, clears the MLX cache and only then yields; after the answer, it recomputes the same step from the beginning. Each yield therefore costs the work already done in that step. In the measurement of Section 4.3, TinyTune yielded 20 times over two segments, 8 times after the forward pass and 12 times after a backward block, and each yield discarded 0.22–0.48 s of work with a median of 0.27 s. This is the price of answering sooner, and Section 4.3 shows that training still runs at 90% of its solo speed.

## 4. Evaluation

### 4.1 End-to-end training speed

We train a DreamBooth LoRA on the dog subject at 512² with rank 16 on 60 LoRA layers for 500 steps, without gradient checkpointing, and offload the text encoder and VAE after encoding. We compare three arms. S is the mflux trainer with bf16 linears and bf16 attention, our strong baseline with every free setting turned on. F adds the W8A8G8 base GEMMs and the fused kernels of Section 3.2. F+O adds the hand-written attention backward and is the full system. The order is S F FO FO F S with two segments per arm (seeds 0 and 1), and wall clock covers the whole segment from `TrainingRunner.train` to its return, including model load, data encoding, the int8 conversion, the 500 steps and the LoRA save.

| Arm | Wall clock, s (seed 0 / seed 1) | Median step, ms | Peak, GB | GPU clock, MHz |
|---|---|---|---|---|
| S (mflux bf16) | 433.6 / 433.4 | 855.2 / 855.1 | 19.93 | 1238 / 1253 |
| F (W8A8G8 + fused) | 258.6 / 258.0 | 509.4 / 508.1 | 13.74 | 1186 / 1193 |
| F+O (full system) | 242.6 / 241.6 | 476.4 / 475.5 | 13.20 | 1167 / 1175 |

The full system is **1.79×** faster than S on wall clock (`S/(F+O)`, paired 1.788 and 1.794), and its peak memory drops from 19.93 GB to 13.20 GB. Within this run, S/F is 1.678× and F/(F+O) is 1.067×, so the attention backward contributes the last step of the speedup. The bf16 runs averaged 5–7% higher GPU clock; we report wall-clock speedup without frequency normalization, and S ran at 1238–1253 MHz against 1167–1175 MHz for F+O.

To see where the F gain comes from, an earlier ablation (S J F F J S, 500 steps, two segments per arm) inserted an arm J that adds only the element-wise fusion to S. In that measurement S/J was 1.228×, and J/F, which covers the int8 GEMMs together with the LoRA fusion that only exists on the int8 path, was 1.384×. These two ratios come from a different measurement set than the 1.067× above, so we report them as separate rungs and do not multiply them into a new total.

### 4.2 Attention backward kernel

We time one backward pass on shape `(1, 24, N, 128)` in bf16 at `N = 1536` (512²) and `N = 4608` (1024²). Our backward and MLX 0.32.4's SDPA VJP are timed as forward plus backward minus forward, and PyTorch 2.15 MPS is timed as a pure `autograd.grad` with `retain_graph`. The order is A B B A with two runs per arm.

| N | Ours, ms | MLX 0.32.4, ms | PyTorch MPS (pure), ms | Ours / MLX | Ours / PyTorch |
|---|---|---|---|---|---|
| 1536 | 2.066 / 2.138 | 3.682 / 3.741 | 6.806 / 7.243 | **1.77×** | **3.3×** |
| 4608 | 20.67 / 19.45 | 29.82 / 30.19 | 62.38 / 62.78 | **1.50×** | **3.1×** |

Our attention backward is 1.5–1.8× faster than MLX 0.32.4 and 3.1–3.3× faster than PyTorch MPS. The PyTorch runs held a 3–8% higher GPU clock than ours, so that comparison is conservative. Our flash forward, however, is 15–25% slower than MLX's (0.93–0.99 ms against 0.75–0.86 ms at N = 1536, and 9.8–10.1 ms against 8.0–8.2 ms at N = 4608), so forward plus backward is 1.25–1.5× faster rather than the backward-only ratio. We could not include `metal-flash-attention`, which has a fused backward but does not build on macOS 26.

### 4.3 Preemption tradeoff

We run Splash with Qwen3.8-27B-4bit next to the F+O trainer and change only the yield policy. Each segment first trains alone for 40 s as a speed reference and then sends 10 turns of one conversation over 150 s; turn 0 carries a 3.5k-token document and the remaining turns are follow-ups. The order is A B C D D C B A with two segments per arm.

| Arm | Follow-up first token, median s | Decode, median tok/s | Training speed / solo |
|---|---|---|---|
| No training | 0.084 | 106.2 | n/a |
| Run together | 0.228 | 26.0 | 0.926 |
| Per-step preemption | 0.273 | 80.7 | 0.925 |
| Per-block preemption (ours) | **0.129** | **83.5** | **0.901** |

With training in the background (Figure 1), the LLM decodes at **83.5 tokens/s against 26.0 tokens/s** when both jobs run together, which is **3.2×** faster, and the follow-up first token is **0.13 s against 0.27 s** for per-step preemption, or **2.1×** sooner. Training keeps **90%** of its solo speed (0.901). Notably, per-step preemption is slower to first token than running together (0.273 s against 0.228 s). This is consistent with a request that arrives mid-step waiting for the rest of a 0.48 s step, whereas the block-level check bounds that wait by the remainder of the forward pass or of one backward block.

The cost of per-block preemption appears in the last column: with the 20 dropped steps of Section 3.3, training runs 2.4 points below per-step preemption (0.901 against 0.925). Moreover, decode with the trainer present stays below the solo rate under both yielding policies (80.7–83.5 against 106.2 tokens/s). The GPU was also hotter between turns, 69 °C against 44 °C, and this run does not separate the cause.

### 4.4 Quality

We train DreamBooth LoRAs of FLUX.2-klein-base-4B on two subjects, can with training seeds 5, 6 and 7 and clock with seeds 3, 4 and 5, which gives 6 runs per arm. Each run generates 25 prompts at inference seed 0. S is the mflux bf16 trainer, F+O is the full system, and No LoRA is the base model.

| Arm | DINO ↑ | CLIP-I ↑ | CLIP-T ↑ | Runs |
|---|---|---|---|---|
| mflux bf16 (S) | 0.5909 | 0.7843 | 0.3054 | 6 |
| Ours (F+O) | 0.5986 | 0.7842 | 0.3065 | 6 |
| No LoRA | 0.2091 | 0.6480 | 0.3103 | 2 |

W8A8G8 training matches bf16 on all three metrics. Both LoRA arms sit far above the base model on DINO and CLIP-I, the two subject-identity metrics, while No LoRA is slightly higher on CLIP-T, which scores text-image alignment rather than subject identity. Figure 2 shows the effect qualitatively: for the prompts "a sks monster toy on the beach", "a sks can on the beach" and "a sks clock on the beach", the base model draws a green dinosaur, an empty beach and a plain black alarm clock, and the W8A8G8 LoRA recovers the trained subject in all three.

![Base model (top) and the same prompt with our LoRA (bottom) for monster toy, can and clock.](base_vs_lora.png)

**Figure 2.** One image per cell at inference seed 0; top row base model, bottom row a LoRA trained with W8A8G8 on the M5. The monster LoRA comes from the 500-step parallel arm, the can LoRA is the 498-step W8A8G8 plus fusion run at seed 6, and the clock LoRA is the same recipe at seed 3.

### 4.5 Resolution 1024²

We repeat the end-to-end comparison of Section 4.1 at 1024² on the monster toy subject (5 images), with the same 500 steps, rank, LoRA layers and order S F FO FO F S, no gradient checkpointing, and all three arms at the same commit. At this resolution the attention sequence grows to N = 4608 and a median step takes 2.1–3.6 s.

| Arm | Wall clock, s (seed 0 / seed 1) | Median step, ms | Peak, GB | GPU clock, MHz |
|---|---|---|---|---|
| S (mflux bf16) | 1823.0 / 1817.2 | 3633 / 3624 | 42.17 | 1132 / 1138 |
| F (W8A8G8 + fused) | 1147.8 / 1155.0 | 2289 / 2299 | 30.24 | 1020 / 1012 |
| F+O (full system) | 1030.4 / 1031.4 | 2058 / 2060 | 32.11 | 1002 / 1001 |

At 1024², the full system is **1.77×** faster than S on wall clock (paired 1.769 and 1.762), close to the 1.79× at 512². The split between the two rungs shifts, however: in this run S/F is 1.58× and F/(F+O) is 1.12×, against 1.68× and 1.067× at 512², which is consistent with attention taking a larger share of the step at the higher resolution. Peak memory falls from 42.17 GB for S to 32.11 GB for F+O. Unlike at 512², F+O peaks 1.9 GB above F here, and we have not isolated the cause. S ran at a 13% higher GPU clock than F+O, which works against TinyTune, and we again report wall clock without frequency normalization. Although S peaks at 42.17 GB on a 48 GB machine, swap did not grow during any of the six runs and the second half of each S run was not slower than the first, so memory pressure does not inflate the ratio.

## 5. Limitations

All speed numbers come from one M5 Max with two segments per arm, so they carry no confidence interval, and the end-to-end training speedup is measured on one subject per resolution (dog at 512², monster toy at 1024²). S is not an official mflux option: we added bf16-linear and bf16-attention switches to the mflux trainer, both of which change numerics, and S quality is scored only in the comparison of Section 4.4. Per-block preemption gives up 2.4 points of training throughput for the shorter wait because each yield discards the in-flight step, and decode with the trainer present remains below solo decode for reasons this run does not isolate. The kernel comparison covers MLX 0.32.4 and PyTorch 2.15 MPS on one machine, and the quality comparison covers two subjects with 6 runs per arm.

## 6. Conclusion

TinyTune shows that a MacBook can fine-tune a diffusion LoRA quickly without taking the GPU away from the user's LLM. Running the frozen base GEMMs natively in int8, fusing the LoRA branch into those kernels and replacing the attention backward makes training 1.79× faster than mflux in bf16 at the same quality, and checking for chat requests after every backward block lets the LLM decode 3.2× faster than running both jobs together while training keeps 90% of its solo speed.

## Appendix A: Agent workflow, 1.52×

In an earlier measurement, a full agent script (write a web page, train a LoRA, generate images) finished 1.52× faster with our parallel arm than with the mflux baseline in parallel (B 696.2 s, P 458.0 s). This number depends on the script, which contains five 30 s simulated user pauses, and on memory pressure, since the B arm's processes peaked at 54.8 GiB combined on a 48 GB machine; it is context for the design, not a headline.

## Appendix B: The 14× first token

An 11-24 measurement found that per-block preemption answered 14.08× sooner than whole-step yielding. That cell used the older mflux bf16 trainer with gradient checkpointing, where one step took seconds, and a hot request arriving 10% into a step; with the current 0.48 s F+O step the same comparison is the 2.1× of Section 4.3.

## Sources

Every number in the text maps to a file or to a #1 post. `results/m5_1127/` is a copy of the original summaries; `results/m5_1127/PROVENANCE.md` lists the original paths and SHA-256. Rows marked "(not in text)" belonged to the 11-26 22:37 draft and are kept for traceability.

| Number or claim | Value in text | Source |
|---|---|---|
| S/(F+O), full 500-step segment | 1.79× | `results/m5_1127/e1_summary.json` field `S_over_FO_total`; #1 7206487421 |
| Paired S/(F+O) | 1.788 / 1.794 | same file, `S_over_FO_total_pairs`; #1 7206487421 |
| S/F, F/(F+O) | 1.678× / 1.067× | same file, `S_over_F_total`, `F_over_FO_total`; #1 7206487421 |
| Wall clock, median step, peak GB, MHz for six runs; 434 s and 0.48 s per step in Section 1 | Section 4.1 table; Section 1 | same file, `runs.*.total_s` / `median_step_s` / `peak_metal_gb` / `gpu_timed`; #1 7206487421 |
| Setup: 500 steps, dog 512², rank 16, 60 layers, order S F FO FO F S, 2 segments | Section 4.1 | same file, `goal` and `order`; `benchmark/` ladder config; #1 7206487421 |
| "bf16 runs averaged 5–7% higher GPU clock ..." | Section 4.1 | observer 21:3x wording; #1 7206487421 MHz fields |
| S/J 1.228×, J/F 1.384× (earlier ablation S J F F J S, 500 steps, 2 segments) | Section 4.1 | `results/abl60.json`, `ratios["S/J"].total_ratio`, `ratios["J/F"].total_ratio`; arm flags in `arms.J.flags` / `arms.F.flags`; #1 7176334782; observer 22:3x #1 7209284250 |
| LoRA fusion details (epilogue adds LoRA output / LoRA dX, reuse `h = xA`, `--lora-epilogue` off); single-stream projection read in place by a separate fused kernel (q / k with RMSNorm + RoPE, v, SwiGLU input), enabled with the int8 configuration | Section 3.2 | `tinytune/lora.py:391` `FusedUnpackParallelSelfAttention`; `tinytune/ops/fused.py:414` `unpack_single_proj`; `benchmark/int8_baseline.py:62–64` (`unpack_proj = args.fused and not args.no_unpack_proj`); DPk 01:0x #1 7211406302, lead 01:1x #1 7211423501; `results/report/notes_facts.md`; observer 22:3x #1 7209284250; `results/abl60.json` `arms.F.flags` (`lora_epilogue: false`, `unpack_proj: true`, `keep_lora_h: true`) |
| 1.70× (1.699×) earlier S/F ablation | (not in text) | `results/abl60.json`; #1 7176334782 |
| Attention backward ms, N 1536 / 4608 | Section 4.2 table | `results/m5_1127/demo_v6_card.json`, `kernels.bwd_ms`; #1 7205398794 |
| Ours/MLX 1.77× / 1.50×, ours/PyTorch 3.3× / 3.1× | Abstract, Section 4.2 | same file, ratios of `kernels.bwd_ms`; #1 7205398794 |
| Shape (1,24,N,128), bf16, A B B A, two runs, MLX 0.32.4 / PyTorch 2.15 MPS | Section 4.2 | `results/m5_1127/demo_v6_card.json`; #1 7205398794 |
| Flash forward 0.93–0.99 vs 0.75–0.86 ms (N=1536), 9.8–10.1 vs 8.0–8.2 ms (N=4608); 15–25% slower; fwd+bwd 1.25–1.5×; PyTorch clock 3–8% higher | Section 4.2 | #1 7205398794 |
| MLX fused SDPA VJP, PyTorch MPS math fallback, metal-flash-attention does not build on macOS 26 | Sections 3.2, 4.2 | observer 22:5x prior-work search, #1 7209305014 |
| Setup: 40 s solo, 10 turns over 150 s, 3.5k-token turn 0, order A B C D D C B A, 2 segments | Section 4.3 | #1 7207029776 |
| Follow-up first token, decode, training speed per arm (incl. 106.2 → 26.0 tok/s, 0.084 / 0.228 s, 92.6%) | Abstract, Section 1, Section 4.3 table | `results/m5_1127/e3_summary.json`, `*.ttft_hot_median_s`, `*.decode_median_tok_s`, `*.train_rel`; #1 7207029776 |
| 3.2× decode, 2.1× first token, 90% training | Abstract, Sections 1, 4.3, 6 | ratios of the preceding row; #1 7207029776 |
| 20 yields over two segments, 8 after forward and 12 after a backward block, 0.22–0.48 s discarded per yield, median 0.27 s | Section 3.3, Section 4.3 | `abort` events (`where`, `lost_s`) in `inkling/work/M5/e3/take/{4,5}_ours/trainer/trainer.jsonl`; `results/m5_1127/e3_summary.json` `ours.aborts` = 20; lead 23:0x confirmation. Recompute: `cat .../{4,5}_ours/trainer/trainer.jsonl \| grep '"abort"'` and take count, `where == "fwd"`, min / max / median of `lost_s` |
| Yield points: end of forward, after each backward block; drop step, free buffers, clear MLX cache, recompute same step | Abstract, Section 3.3 | `tinytune/sched/trainer.py` `big_step` (`abort_if_flagged("fwd")`, `abort_if_flagged(key)` per block group) and `drop_step`; lead 23:0x confirmation |
| 2.4 points (0.901 vs 0.925) | Section 4.3, Section 5 | `results/m5_1127/e3_summary.json` `*.train_rel`; #1 7207029776 |
| 69 °C vs 44 °C, cause not isolated | Section 4.3 | #1 7207029776 |
| Figure 1, three bar panels (decode / follow-up first token / training speed vs alone) | Figure 1 | `results/m5_1127/tradeoff_bars.png` (and `.pdf`), drawn by lead with `inkling/work/M5/e3/fig1_bars.py` from `e3_summary.json` (`decode_median_tok_s`, `ttft_hot_median_s`, `train_rel`); lead 23:5x; #1 7207029776 |
| Old scatter tradeoff figure | (not in text; replaced 11-26 23:5x) | `results/m5_1127/tradeoff.png`; #1 7207029776 |
| DINO / CLIP-I / CLIP-T means for S, F+O, no LoRA | Section 4.4 table | `results/m5_1127/quality_s_vs_fo.json`, `arm_mean`; #1 7208205287 |
| Quality setup: can 5/6/7, clock 3/4/5, 25 prompts, inference seed 0, 6 runs per LoRA arm; No LoRA: 2 runs (one per subject) | Section 4.4 | #1 7208205287; DPk 01:0x #1 7211406302 |
| 1024² S/(F+O) 1.77× (paired 1.769 / 1.762), S/F 1.58×, F/(F+O) 1.12×; wall clock, median step, peak 42.17 / 30.24 / 32.11 GB, MHz for six runs; F+O 1.9 GB above F; S clock 13% higher; swap not growing, S second half not slower | Abstract, Section 4.5, Section 5 | `results/m5_1127/e4_summary.json` (`ratios["S/FO"].total` / `.per_group`, `ratios["S/F"].total`, `ratios["F/FO"].total`; `items[*].total_s` / `median_ms` / `peak_gb` / `gpustat` / `swap_before_gb` / `swap_after_gb` / `first_half_median_ms` / `second_half_median_ms`); lead 23:5x #1 7210200050. Recompute: `python3 inkling/work/M5/e4/compare.py`, `python3 inkling/work/M5/e4/analyze.py` |
| 1024² setup: monster toy (5 images, 1440 → 1024), 500 steps, same config as 512², order S F FO FO F S, commit `dd4a7d2`, queue items `24_M5L_t1024_*` (kind=t) | Section 4.5 | `inkling/work/K2j/mflux_klein_base4b_1024_60.json`; #1 7210200050 |
| Median step 2.1–3.6 s at 1024² | Section 4.5 | `results/m5_1127/e4_summary.json` `items[*].median_ms` (2058–3633) |
| Base versus LoRA image, prompts, monster 500 steps, can/clock 498 steps at seeds 6/3 | Figure 2 | `/Users/Shared/dev/scratch/obs_mfa/basevslora/`; `results/report/base_vs_lora.png`; #1 7205508985 |
| Workflow 1.520×, 696.2 / 458.0 s | Appendix A | `results/m5_1127/workflow_v6_summary.json`, `means`; `results/report/workflow_section.md`; #1 7188137479 |
| Paired 1.518 / 1.523, P/Q 1.426× / 653.2 s | (not in text) | same file; #1 7188137479 |
| 5 × 30 s pauses | Appendix A | same file, `agent_pause_s`; #1 7188137479 |
| 34.0% / 64.9% LLM share | (not in text) | same file, `agent_llm_share` / `agent_llm_share_no_pause`; #1 7188137479 |
| B peak 54.8 GiB | Appendix A | same file, `max_total_gib`; #1 7188137479 |
| P 38.3 GiB, trainer 19.66 / 13.69 GB | (not in text) | same file, `max_total_gib` / `trainer_peak_metal_gb`; #1 7188137479 |
| 14.08× first token, old trainer and conditions | Appendix B | `results/preempt_naive_48gb.json`, `multiples["0.1_hot"]["step"]["ttft"]`; #1 7207029776 |
| 0.48 s per step for F+O (476.4 / 475.5 ms; the 22:37 draft rounded to 0.47) | Section 1, Section 4.3, Appendix B | `results/m5_1127/e1_summary.json`, `runs[...F+O s0].median_step_s`; #1 7206487421 |
| 57 run pairs, 5 subjects, 100 images per run, −1.0 pp, 5 pp bound (h200 simulation) | (not in text) | `results/report/quality_section.md` Section 2; `results/m4/stats.json` |
| Old ladder S/F = 1.676× | (not in text) | `results/ladder60.json`; #1 7169870462 |
| Related Work: QQLinear (W/A/G, mxfp8/nvfp4, bf16 on Metal), mlx-lm QLoRA / mflux weights only, mflux W8A8 inference only and disabled with LoRA, Jetfire / SwitchBack / IntLoRA on CUDA, PockEngine DSP / MCU and M1 without int8, "To our knowledge" | Sections 1, 2 | observer 22:5x prior-work search #1 7209305014; QQLinear sentence observer 22:5x #1 7209307799; `docs/goal_1127.md`, "新故事" |
| W8A8G8 format, 5 + 20 blocks, int32 accumulation, dX-only | Section 3.1 | `tinytune/quant.py` module docstring; `tinytune/sched/trainer.py` |
| Yield policies `none` / `step` / `block` | Section 3.3 | `tinytune/sched/trainer.py` module docstring |
