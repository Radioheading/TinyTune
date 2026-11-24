# PLAN (owned by the PI — rewrite freely)
Milestones to be filled in by the PI. Draft from the controller:
1. Lock baselines (M5): mflux best official config on DreamBooth 512² — step time, total time, quality.
2. Gate 1 (H200, fake-quant): does naive W8A8G8 pass DreamBooth 512² quality?
3. Kernels (M5): fused int8 GEMM fwd/dX; flash-attention backward; element-wise fusions — each validated and A/B timed. Gate 2: end-to-end ≥ 1.2×.
4. Real M5 W8A8G8 DreamBooth run agrees with the H200 emulation.
5. Preemption: vs naive at 48 GB; then 24 GB budget.
6. By 12/1: demo and poster figures. Poster 12/2, presentation 12/10, report 12/13.
