# 海报数字出处(`poster/poster.typ`)

一行一个数:海报原文 → 出处(报告节 / JSON 路径 / issue 帖)→ 分母、次数、实测 / 估算。
报告节都在 `results/report/`;JSON 都在 `results/`。海报只抄数，不新算;下面标"由 JSON 取整"的，是把 JSON 里的值按海报位数四舍五入。

## 标题条

| 海报原文 | 出处 | 分母 / 次数 / 性质 |
|---|---|---|
| 2.056× faster 500-step LoRA training (wall-clock) than mflux bf16 | `speed_section.md` 结论第 1 条、1.1 节(`7722522`);`results/s60_abccba.json` `ratios.C.total_ratio` = 2.0555 | A′ = mflux bf16 不开检查点;C′ = int8 + fused + bf16 attention;口径 #19 / #20 PI6 15:4x |
| int8 + fusion alone 1.785× | 同上 `ratios.B.total_ratio` = 1.7849 | A′ / B′ |
| Both offload the text encoder (2 runs per arm) | `speed_section.md` 开头"口径"、1 节"offload";`s60_abccba.json` segments(每臂 2 段) | 实测 |
| non-inferior … (pre-registered, 80 runs) | `quality_section.md` 第 2 节 | Gate 1′,每臂 40 run 共 80,实测 |
| int8 inference on par with bf16 (32 prompts) | `inference_section.md` 第 2 节;`results/infer18/stats.json` | 32 prompt × 种子 0,实测 |
| 1.38–1.71× / 2.30–3.34× (cold / warm) | `preempt_section.md` 结论第 1 条、第 1 节主表 g3 行;`results/preempt_final_24gb.json` | g3 对 B(n0+n5),每格 6 / 6 次，实测 |
| 0 / 1174 samples over | `preempt_section.md` 第 1 节 n4+n6 行 | 实测 |

## Setup / Metrics

| 海报原文 | 出处 | 备注 |
|---|---|---|
| Apple M5 Max, 48 GB | `README.md` | — |
| FLUX.2-klein-base-4B; 512², 500 steps | `README.md`;`results/f60_acca.json` `segments[].steps` = 500 | — |
| LoRA rank 16 on 60 layers, sigma grid 290;mflux and ours both offload the text encoder (and VAE) after prompt encoding | `speed_section.md` 第 1 节"两组共用的设置";`quality_section.md` 第 3 节;offload 口径 #20 PI6 15:4x、`speed_section.md` 第 1 节 | M5 训练配置 |
| Splash 1.7.2, Qwen3.8-27B-4bit; ≈ 3.55k tokens, 96 output tokens | `preempt_section.md` 第 4 节"请求 trace" | — |
| 5 subjects; 25 prompts × 4 inference seeds = 100 images | `quality_section.md` 开头 | — |
| dinov2-base / CLIP ViT-B/16;identifier removed | `quality_section.md` 开头 | — |
| Lost image: per-image DINO < 0.3 | `quality_section.md` 第 2 节判据 | — |
| TTFT, cold / warm 定义 | `preempt_section.md` 第 4 节 | — |

## Limitations

| 海报原文 | 出处 | 备注 |
|---|---|---|
| speed from 2 runs per arm, no CI; breakdown from older 100-layer config | `speed_section.md` 第 6 节 | — |
| Gate 1 (15 clusters) failed on DINO / CLIP-I, driven by one run | `quality_section.md` 第 2 节"为什么换判据"(DINO −0.35 δ [−1.42, +0.39],CLIP-I −0.09 δ [−1.15, +0.74];can 种子 2) | 实测;海报只写结论不写数 |
| Gate 1′ fixed before the new seeds | `quality_section.md` 第 2 节(PI2 01:28,未看 can 5–9 任何画质数) | — |
| dog × 2 seeds | `quality_section.md` 第 3 节 | — |
| 1 seed | `inference_section.md` 第 4 节 | — |

## Method

| 海报原文 | 出处 | 备注 |
|---|---|---|
| 100 GEMMs;weight per output channel;activation per token;forward / backward 公式;LoRA sees bf16 x, dY | `tinytune/quant.py` 模块 docstring;`results/sq/base_linears.json`(100 项) | 格式定义 |
| Memory: peak 13.7 GB (int8 arm C′) vs 35.4 GB (mflux bf16 A′), neither swaps | `speed_section.md` 1.1 节表(峰值 GB、swap 增量 MB);`results/s60_abccba.json` segments `peak_metal_gb` | 实测，每臂 2 段 |
| SwiGLU and q/k norm + RoPE within 1 bf16 ulp of an fp32 reference;LayerNorm + modulation, gated residual | `speed_section.md` 第 3 节"数值";`results/fused_ops.json` tests 字段 | 单测 |
| linear glue / proj unpack / LoRA reuses h: bit-identical | `speed_section.md` 第 3 节"数值"(#3 K2b 21:1x;`keep_lora_h.json` `first_loss_equal`) | — |
| bf16 attention changes numerics, not lossless | `speed_section.md` 第 3 节"数值"、第 6 节 | — |
| own flash-attention backward 1.00–1.01× vs MLX, not used | `speed_section.md` 结论第 3 条、第 4 节;`results/flash_attn_bwd.json` | 实测 |
| keeps its first 8.5 GiB resident;pre-reads next chunk | `preempt_section.md` 第 1 节"各行配置"g3 / P3 | — |
| int8 lower trainer peak frees the 8.5 GiB | `preempt_section.md` 第 1 节 g3(PI3 05:0x) | — |
| footprint ≤ 22.355 GiB, sampled every 0.25 s, one sample over rejects | `preempt_section.md` 第 4 节"内存上限" | — |
| 示意图条长:B 6.38 s (n0, 3 runs), g3 3.63 s (6 runs) | `preempt_section.md` 第 1 节 TTFT 绝对值表,10% 冷 p50,n0+n5 / n4+n6 | 实测;条内分段未测，海报已注明 |

## Result 1 训练速度(#19 速度节,main `7722522`,offload 口径)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| 图 `speed_bars.png`(图内小字脚注:mflux 默认常驻 A / C* = 2.320×,`f60_acca.json`;海报上 2.320× 只出现在这一处) | `results/report/speed_bars.png`(`report_figures.py speed`) | — |
| C′: 2.056× measured, 2.021× equal clock | `speed_section.md` 1.1 节;`results/s60_abccba.json` | 整段实测;等频估算;每臂 2 段 |
| B′: 1.785× / 1.762× | 同上 | 同上 |
| A′ = mflux bf16 without gradient checkpointing (its faster setting) | `speed_section.md` 第 2 节(1.213 对 1.455 s/步,常驻时测) | — |
| all three arms offload; 2 runs per arm; one A′ B′ C′ C′ B′ A′ session | `speed_section.md` 1.1 节 | — |
| Goal ≥ 1.2× | `README.md` | — |
| figure's footnote: mflux default, encoders resident, A swaps on 48 GB | `speed_section.md` 1.2 节(A 峰值 43.6 GB,swap +1228 / +2000 MB) | — |
| bf16 GEMM instead of fp32 1.156×, int8 on top 1.162× (with checkpointing) | `speed_section.md` 第 3 节;`results/m5_three_arm_512.json` `steady_dog512_gc1` | 旧 100 层配置，同进程稳态，1 组，实测 |
| all fusion + linear glue vs unfused int8 1.305× | `speed_section.md` 第 3 节;`results/fused_step.json` CJJC | 同上 |
| bf16 attention alone 1.152× (60-layer, full run) | `speed_section.md` 1.1 节 B′ / C′ | 500 步整段，实测 |
| 不能相乘 | `speed_section.md` 第 3 节 | — |

## Result 2 训练画质(h200 仿真)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| −1.0 pp [−2.25, +0.15] | `quality_section.md` 第 2 节;`results/gate1p/naive.json` | 80 run,bootstrap 10⁴,实测 |
| can seeds 5–24 + clock seeds 3–22, 40 runs per arm | 同上 | — |
| Pass = upper bound < 5 pp | 同上(判据) | — |
| one severe failure ≈ 13–20 pp | `quality_section.md` 第 2 节 | — |
| Severe runs: can 5/20 vs 4/20, clock 3/20 vs 3/20 | `quality_section.md` 第 2 节 | 实测 |
| all 15 Δ within ±0.03;13 / 15 CIs contain 0, other two favour int8 | `quality_section.md` 第 1 节;`quality_table.md` | 配对 t,描述 |
| Runs per arm: dog / cat / dog6 3, can 25, clock 23;M5 dog 2 seeds | `quality_section.md` 第 1、3 节 | — |
| 图 `gate1p_paired.png`、`quality_delta.png` | `results/report/`(`benchmark/report_figures.py`) | — |

## Result 3 推理(M5)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| 1024²: 1.50× / 1.67× | `inference_section.md` 第 1 节;`results/infer/t1024.json` | 实测,A Q O O Q A,每段 2 张 |
| 512²: 1.48× / 1.82× | 同上;`results/infer/t512.json` | 实测，每段 3 张 |
| 28 steps | `inference_section.md` 开头 | — |
| CLIP-T O − bf16 +0.0009 [−0.0004, +0.0024];lower bound > −0.005 | `inference_section.md` 第 2 节;`results/infer18/stats.json`(+0.00094 [−0.00043, +0.00238],由报告取整) | 32 prompt,配对 bootstrap 10⁴,实测 |
| CLIP-I gap −0.0018 [−0.0050, +0.0015] | 同上(−0.00179 [−0.00499, +0.00153]) | 实测 |
| DINO gap −0.0143 [−0.0348, +0.0010] | 同上(−0.01426 [−0.03480, +0.00104]) | 实测 |
| margins 0.0066 / 0.0212 | 同上(0.1 s,s = 0.0659 / 0.2118) | — |
| 图 `infer_montage.png`;prompts chosen after the verdict, worst cases | `inference_section.md` 第 2 节"并排图" | 描述 |

## Result 4 抢占(M5)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| Cold 1.71 / 1.58 / 1.47 / 1.38×;Warm 3.34 / 2.96 / 2.60 / 2.30× | `preempt_tables.md` g3 行;`results/preempt_final_24gb.json` | p50,每格 6 / 6 次，实测 |
| TTFT g3 3.63/1.15, 3.68/1.16, 3.66/1.17, 3.65/1.17 s | `preempt_tables.md` n4+n6 行 | 实测 |
| TTFT B, n0 6.38/3.83, 5.90/3.37, 5.42/2.98, 5.07/2.60 s | `preempt_tables.md` n0 行 | n0 一个会话的 p50,每格 3 次(海报脚注已写明);倍数的分母是 n0+n5 共 6 次 |
| 0 / 1174;peak 21.72 GiB of 22.355 | `preempt_tables.md` n4+n6 行 | 实测 |
| keep 3.5 only 1.17–1.21× / 1.22–1.34× | `preempt_section.md` 结论第 2 条(f2) | 实测，每格 3 次 |
| + block yield 1.18–1.47× / 1.40–2.02× | 同上(f1) | 实测，每格 3 次 |
| int8 + keep 8.5, no block yield 1.25–1.35× / 1.94–2.04× | 同上(g4) | 实测，每格 3 次 |
| 48 GB: vs whole-step 0.97–1.46× cold, 1.01–14.1× warm | `preempt_section.md` 结论第 3 条;`results/preempt_naive_48gb.json` | 每格 3 / 3 次，实测 |
| vs no yielding 1.71–1.79× / 1.49–2.30× | 同上 | 实测 |
| g3 runs ≈ 26% higher clock than B; not frequency-corrected | `preempt_section.md` 第 1 节脚注 1(1262 / 1243 vs 998 / 993 MHz) | 实测 |

## Takeaways

| 海报原文 | 出处 |
|---|---|
| 2.06× faster than mflux bf16 (both offloading the text encoder) | A′ / C′ 2.056× 取两位 |
| int8 + fusion alone 1.79× | A′ / B′ 1.785× 取两位 |
| non-inferior / on par | 同 Result 2 / 3 |
| 1.38–3.34× (cold to warm) | 同标题条(冷下界到热上界) |

## Negative results(SR、SmoothQuant 两条不在 `results/report/` 各节里，出处是 issue 帖)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| SR of dY: failed the original Gate 1 like naive | #8(SR 臂 15 簇,00:44:DINO [−2.20, +0.33]、CLIP-I [−2.99, +0.19] 不过);`docs/handoff/H2.md` | 实测 |
| forward-only int8 +0.0020 = W8A8G8 +0.0020, 3 seeds | #10 QX 00:59 表(can 种子 0–2,500 步均值配对 loss 差) | 实测，各 1 次 |
| SmoothQuant α = 0.5: +0.0020 → +0.0016;target ≤ +0.0007 | #10 QX 00:59、PI 01:01 | 实测，各 1 次 |
| group-wise g ≤ 256 slower than bf16: 0.41–0.80× (forward GEMM incl. quantization) | `speed_section.md` 第 4 节(256 0.65–0.80×、128 0.41–0.52×);`results/int8_group_cost.json` | 实测,kernel 级。#10 PI 00:18 的 0.39–0.87× 是另一种切法(含 dX),海报按速度节 |
| own flash-attention backward 1.00–1.01× | `speed_section.md` 第 4 节(N = 1536 1.014×、N = 8704 1.003×) | 实测 |
| LLM needs ≥ 17.67 GiB, only 15.1 left | `preempt_section.md` 第 3.3 节 | 实测 |
| normalized rates sum ≈ 1.05 | `preempt_section.md` 第 3.1 节(d1 三档 1.045–1.055) | 实测，每臂 4 次 |
| both kernels fill all GPU cores; a 1-core kernel pair runs concurrently (sum 2.00), not process time-slicing | `preempt_section.md` 3.1 节"原因"(QX6 `7df5b84`);#6 PI6 16:5x;`results/overlap_probe.json` `thread_SS` / `proc_SS` S 中位 1.998 / 2.001(真负载 `thread_DT` / `proc_DT` 1.030 / 1.029) | 实测，每格 3 窗口(K2f 11:5x) |
| ANE: cold TTFT 9% slower | `preempt_section.md` 第 3.2 节(1.093) | 实测，各 3 次 |
| SIGSTOP: ours 0.70–0.95×;94 / 325 samples over 24 GB | `preempt_section.md` 结论第 3 条(后者引自 #5 01:08) | 实测 |
