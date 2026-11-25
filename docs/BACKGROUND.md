# What is already known (from the 11-24 work; verify before relying on it)

## Baselines and profiling (M5 Max, MLX 0.32.4, mflux 0.24.0)
- klein-base-4B **edit** LoRA, 1024² (8,704 tokens = 4,096 target + 4,096 reference + 512 text), bf16 base, grad checkpointing: **14.28 s/step**. Breakdown (1 run, synthetic-shape timing): base GEMM 21%, attention 32% (backward alone 3.33 s vs forward 0.59 s), in-block element-wise (norm/RoPE/modulation/cast) 48%, recompute ≈ 27%.
- klein-base text-to-image LoRA 1024²: ~5.7–6.6 s/step; 512²: ~1.3 s/step. mflux official low-memory options (quantize 4 + checkpointing + low_ram) are the baseline: 6.58 s/step, 17.7 GB peak at 1024² T2I. Default bf16 without them swaps heavily.
- MLX 0.32.4 attention backward is `sdpa_vjp_blocked` (1024×1024 blocks, S/P/dP round-trip through memory), not a real flash backward. Reference for a true Metal flash backward: `philipturner/metal-flash-attention` (MIT): dQ kernel + dK/dV kernel, no FP32 atomics. Re-implement with M5 `matmul2d`.
- M5 matmul2d (macOS 26.6 runtime): int8×int8→int32 works. int8 GEMM vs MLX bf16 on real layer shapes: 1.35–2.1× (GEMM only), 1.2–2.0× incl. quantization. Per-128-column group-scale int8 kernel v1 was 0.33–0.49× (pipeline broken by per-group scaling) — avoid.
- Naive W8A8 (per-token act / per-channel weight, int8 forward + int8 dX, LoRA path bf16), unfused: 1.27× per step at 512² T2I, ~1.30× at 1024². **Unexplained**: GEMM share alone cannot give that → needs the control arm "bf16 custom-vjp linear" (same code path, no quantization).
- Quality so far is inconclusive: gradient-level checks were 3–5× the noise floor; a 150-step edit-LoRA on 7 synthetic samples could not discriminate (LoRA had almost no effect). DreamBooth 512² is the agreed evaluation.

## Preemption (48 GB, both processes resident; 1 run each)
- Splash alone: TTFT cold 2.74–2.88 s / warm 0.07–0.10 s, decode 66–74 tok/s.
- Bare co-run: TTFT cold 5.26 s, decode 24–29 tok/s.
- Ours (yield at block boundary, whole answer): TTFT cold 3.40 s / warm 0.11 s, decode 60–82 tok/s, training paused (no lost work), gradients bit-identical.
- "Yield only during prefill" loses on both sides: Apple GPU time-slices between processes; decode + training do not overlap. *(Note: the time-slicing explanation was measured not to hold, #6 PI6 16:5x: a cross-process control of two one-core kernels gives S = 2.00, so two queues do run concurrently; decode and training do not overlap because each fills every GPU core, `results/overlap_probe.json`.)*
- Naive baselines still to measure: step-boundary yield, SIGSTOP/SIGCONT.
- 24 GB budget: Splash 19.4 GiB + training 8.4 GiB after clear_cache → over budget; training must drop base weights/optimizer to SSD or stop.
