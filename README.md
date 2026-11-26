# TinyTune

Fast, low-precision LoRA fine-tuning of diffusion models on an Apple M5 Max (48 GB), co-existing with a local LLM server.
MIT 6.5940 (TinyML) final project. Private repository: do not publish, fork, or link anywhere.

## Goal
1. **Headline:** LoRA training for a diffusion model (FLUX.2-klein-base-4B, via MLX/mflux) that **trains natively in int8 (W8A8G8) on the linear GEMMs only**, plus **fused non-GEMM kernels** (fused element-wise ops; optional fused attention backward).
   End-to-end training wall-clock **≥ 1.2×** faster than mflux's best official configuration, with **DreamBooth 512²** quality within noise of bf16 (low-bit train + low-bit inference vs bf16 train + bf16 inference).
2. **Second result:** preemption between the training job and an LLM server (Splash, Qwen3.8-27B): when a user asks the LLM something mid-training, how fast it answers, measured against naive switching (step-boundary yield, SIGSTOP), first at 48 GB and then under a 24 GB memory budget.

Nothing else is in scope.

## Headline results (measured unless noted; 11-26)

- **LoRA training 1.70× faster** end to end (500-step wall clock, 2 runs per arm, seeds 0 / 1, one S J F F J S session; kernel fusion 1.23×, then int8 1.38× on top; quality on par with bf16 under the pre-registered test). Clocks S 1220.5 / F 1192.0 MHz (2.4% apart), not frequency-corrected; the equal-clock ratio is 1.74× (estimated).
- **LLM first token 14× faster** while training (48 GB, block-granular yield vs whole-step yield, warm request arriving at 10% of a step; p50, 3 runs per cell, same session). Clocks are not locked and the ratio is not frequency-corrected: at that cell ours ran at 1023 vs 1114 MHz for whole-step yield.
- **Whole agent workflow 1.52× faster** end to end (P vs B; B 696.2 / P 458.0 s, paired 1.518 / 1.523; 48 GB, no memory cap, 2 runs per arm, interleaved B P Q Q P B). Against the serial arm (agent finishes before training starts) it is **1.43×** (Q 653.2 s; the serial arm waits 195 s longer and its LoRA finishes 179 s later). The baseline's summed process peak was **54.8 GiB > 48 GB physical**, so part of its slowdown is memory pressure (ours: P 38.3 / Q 37.0 GiB). Both sides run the same 38-call replay conversation; GPU averages B 1196 / P 1159 / Q 1169 MHz, not frequency-corrected.

**Separate capability, not one of the three headline numbers:** fits LLM + training in **24 GB** in a separate elastic-memory mode (#6; another configuration), by switching memory per request, not both resident at once (0 / 1174 samples over budget). This is not the v6 workflow run, which used 48 GB with no memory cap.

Motivation: the LLM idles while you read and reply. In 2,653 real "agent turn ended -> user next message" gaps from 472 local sessions (gaps > 30 min dropped), the median pause is 136 s (p25-p75 55-322 s, p90 699 s; observer 03:5x, timestamps only). The v6 script uses fixed 30 s pauses, between the p10 and p25 of that distribution, so the measured busy share is conservative. Training starts when the agent does and yields per block into those gaps. The LLM has priority; training never takes its time. In the v6 serial arm (Q, nothing trains during the agent phase), the LLM's share of the agent phase is **34.0% including the scripted 5 × 30 s pauses and 64.9% without** (2 runs; 35.3% / 32.8% and 66.2% / 63.6% per run). P / B arms: 33.3% / 34.4% (without pauses 58.3% / 53.7%).

## Team (all communication through issues in this repo)
| Role | Machine | Model | Owns |
|---|---|---|---|
| **PI** | h200-us | Opus 5.5 high | The single plan (`docs/PLAN.md` + issue `PLAN`), experiment design, gates, decisions |
| PI workers | h200-us | 2× Opus 5.5 medium, 2× claude-dpsk | Precision experiments (fake-quant replicating M5 int8 numerics), DreamBooth training/eval at scale, analysis |
| **M5 lead** | M5 Max | Opus 5.5 high | Executing M5 tasks, the GPU queue, timing methodology |
| M5 workers | M5 Max | 2× Opus 5.5 medium, 2× claude-dpsk | Metal kernels (int8 GEMM fwd/dX, flash-attn backward, fusions), benchmarks, data |
| Controller | user's laptop | — | Observer: checks numbers, rotates sessions, relays files between machines (they cannot ssh each other), reports to the user |

## Communication protocol
- One issue per task. Title `[M5]` / `[H200]` / `[PI]` + short name. Body: **goal, hypothesis, decision it informs, success criterion, budget (time / GPU-h), kill rule, owner.**
- Results as comments: **conclusion first**, then a table; every number tagged *measured / estimated*, repetitions, config, and commit hash.
- The PI closes or redirects issues; leads do not silently change scope. Disagreement goes in the issue, not in side channels.
- `docs/PLAN.md` is the source of truth for milestones; the PI updates it and links the issues.
- Cross-machine files: ask the controller in the issue (`@controller relay: <src> -> <dst>`), or keep small artifacts in the repo (`results/`). No model weights or datasets in git.

## Rules
- Do not publish anything, open PRs elsewhere, or comment on other projects. Do not bypass authentication (gated data needs the user).
- M5: never touch `~/src/splash` or port 8000; all GPU timing through the queue at `/Users/Shared/dev/scratch/inkling/queue` (runner in tmux `-L inkling` session `lead`); interleaved A B B A with idle gaps and gpustat; kill processes only by PID.
- h200: GPUs 4–7 only; `~/inkling_dm` ≤ 350 GB; never touch `~/.cache/huggingface`.
- claude-dpsk sessions never read user personal data and their numbers must be re-checked by an Opus agent before being cited.
- Every ~3 hours each agent writes `docs/handoff/<ROLE>.md` (≤ 60 lines) and gets a fresh session.
