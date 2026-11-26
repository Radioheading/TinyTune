# 海报数字出处(`poster/poster.typ`)

一行一个数:海报原文 → 出处(报告节 / JSON 路径 / issue 帖)→ 分母、次数、实测 / 估算。
报告节都在 `results/report/`;JSON 都在 `results/`。海报用图在 `poster/fig/`,由 `poster/figures.sh` 按 300 dpi 出(`benchmark/report_figures.py --dpi 300`;`results/report/*.png` 字节不变)。海报只抄数，不新算;下面标"由 JSON 取整"的，是把 JSON 里的值按海报位数四舍五入。

## 标题条

| 海报原文 | 出处 | 分母 / 次数 / 性质 |
|---|---|---|
| 1.70× faster 500-step LoRA training than a strong mflux bf16 baseline (2 runs per arm); quality on par (pre-registered test) | `results/abl60.json` `ratios["S/F"].total_ratio` = 1.6993(取两位;M5 lead 17:2x 复核,#1 11-26 goal_tonight 第一节第 1 条);quality 见 Result 2 | S / F,每臂 2 段(种子 0 / 1),一个 S J F F J S 会话,实测;S 1220.5 / F 1192.0 MHz,等频 1.740× 是估算;quality 是另一组 h200 80 run(Result 2),不是这 2 段 |
| kernel fusion 1.23×, then int8 1.38× on top | 同上 `ratios["S/J"].total_ratio` = 1.2275、`ratios["J/F"].total_ratio` = 1.3844 | 实测;J / F 含只能并进 int8 的胶水,不是纯 int8 |
| 2 runs per arm | 同上 `arms.*.segments`(每臂 2 段) | — |
| 14× faster LLM first token: warm, request at 10% of a step, vs whole-step yield, 48 GB, 3 runs per cell, same session | `preempt_section.md` 第 2 节;`results/preempt_naive_48gb.json`(`ratios` 热 10% = 14.08 [12.96–15.27];`frequency_mix.0.1_hot.step` = ours 1023 / 整步 1114 MHz) | 实测,p50,每格 3 / 3 次;同一 trainer / Splash 按到达点交错;频率未锁,未做等频折算。**不是 v6 实测段的首字**(那段 B 0.57 / 0.52 s vs P 0.22 / 0.22 s,约 2.5×),两者不并排出现 |
| 1.52× faster whole agent workflow than the strong mflux baseline running in parallel (M5, 48 GB; 1.43× vs serial; 2 runs per arm, interleaved) | `inkling/work/K1/v6/summary_v6.json` `means`:B 696.198 s / P 458.011 s = 1.5200(配对 t1_B/t2_P 1.5175、t6_B/t5_P 1.5226);P / Q = 653.220 / 458.011 = 1.4262(配对 1.4289 / 1.4235);#1 M5 lead 04:3x 复核 | 实测,每臂 2 段,B P Q Q P B,11-26 03:30–04:32,powermode 2,48 GB、不限内存;B 1196 / P 1159 / Q 1169 MHz,未等频折算 |
| 1.43× vs the serial arm; serial waits 195 s | 同上:`means.Q.workflow_s − means.P.workflow_s` = 195.209 s;LoRA 训完 Q 578.470 / P 399.434 s,晚 179.036 s | 实测 |
| Busy share 34% incl. scripted pauses / 65% without | 同上 `means.Q.agent_llm_share` = 0.340(逐段 0.3528 / 0.3276)、`agent_llm_share_no_pause` = 0.649(0.6618 / 0.6362);split:LLM 107.335 s、工具 0.15 s、脚本停顿 150 s、脚本打字 57.7 s、其他 0.08 s | 实测拆分;30 s 停顿 / 5 cps 打字是脚本值,不是实测用户行为 |
| P / B arms: 33.3% / 34.4% (without pauses 58.3% / 53.7%) | 同上 `means.{P,B}.agent_llm_share` = 0.333 / 0.344,`_no_pause` = 0.583 / 0.537 | 实测,附表 |
| baseline summed peak 54.8 GiB > 48 GB (P 38.3 / Q 37.0 GiB) | 同上 `takes[].max_total_gib`:B 54.829 / 54.655,P 38.231 / 38.370,Q 37.056 / 36.911;#1 K1h 04:3x 把 B 分解为 Splash 18.40 + mflux 训练器 19.83 + 生图 16.60 | 实测;报告照写,片子不提 |
| median pause 136 s across 2,653 real turns | #1 观察员 03:5x(本机 472 个 Claude Code 会话,"agent 回合结束 → 用户下一条消息"间隔,只读时间戳;剔除 >30 min 的离开;p25 / p50 / p75 = 55 / 136 / 322 s,p90 699 s) | 实测;不是 LLM 占比,是用户停顿分布;v6 脚本 30 s 落在 p10–p25,所以 34% 偏保守 |
| non-inferior … (pre-registered, 80 runs) | `quality_section.md` 第 2 节 | Gate 1′,每臂 40 run 共 80,实测 |
| int8 inference on par with bf16 (32 prompts) | `inference_section.md` 第 2 节;`results/infer18/stats.json` | 32 prompt × 种子 0,实测 |
| 1.38–1.71× / 2.30–3.34× (cold / warm)(未改) | `preempt_section.md` 结论第 1 条、第 1 节主表 g3 行;`results/preempt_final_24gb.json` | g3 对 B(n0+n5),每格 6 / 6 次，实测 |
| 0 / 1174 samples over | `preempt_section.md` 第 1 节 n4+n6 行 | 实测 |
| 24 GB mode: LLM + training fit (separate config)(顶部副标题、Result 4 标题、Takeaway 4) | 措辞按观察员 05:1x("把 24 GB 那行写成独立能力")、#20 PI7 20:06;依据同上 0 / 1174(预算 22.355 GiB,n4+n6)。"per request / not both resident at once" 与 `preempt_section.md` 3.3(同时常驻放不下)一致 | 不含新数。**与 v6 的 1.52× 分开写**:v6 是 48 GB、不限内存,不是 24 GB |

## Setup / Metrics

| 海报原文 | 出处 | 备注 |
|---|---|---|
| Apple M5 Max, 48 GB | `README.md` | — |
| FLUX.2-klein-base-4B; 512², 500 steps | `README.md`;`results/f60_acca.json` `segments[].steps` = 500 | — |
| LoRA rank 16 on 60 layers, sigma grid 290;strong mflux baseline = bf16 linears and bf16 attention(Problem 段);mflux and ours both offload the text encoder (and VAE) after prompt encoding | `speed_section.md` 第 1 节"两组共用的设置";`quality_section.md` 第 3 节;offload 口径 #20 PI6 15:4x、`speed_section.md` 第 1 节 | M5 训练配置 |
| Splash 1.7.2, Qwen3.8-27B-4bit; ≈ 3.55k tokens, 96 output tokens | `preempt_section.md` 第 4 节"请求 trace" | — |
| 5 subjects; 25 prompts × 4 inference seeds = 100 images | `quality_section.md` 开头 | — |
| dinov2-base / CLIP ViT-B/16;identifier removed | `quality_section.md` 开头 | — |
| Lost image: per-image DINO < 0.3 | `quality_section.md` 第 2 节判据 | — |
| TTFT, cold / warm 定义 | `preempt_section.md` 第 4 节 | — |

## Limitations

| 海报原文 | 出处 | 备注 |
|---|---|---|
| speed from 2 runs per arm, no CI | `results/abl60.json`(每臂 2 段) | — |
| A first S I F F I S session (1.605×) was discarded: CPU rendering overlapped it | `results/ladder60_g1_noisy.json` `pattern` = SIFFIS,`ratios["S/F"].total_ratio` = 1.6048;作废原因 #19 PI7 19:0x(渲染吃 CPU) | 实测,作废 |
| Gate 1 (15 clusters) failed on DINO / CLIP-I, driven by one run | `quality_section.md` 第 2 节"为什么换判据"(DINO −0.35 δ [−1.42, +0.39],CLIP-I −0.09 δ [−1.15, +0.74];can 种子 2) | 实测;海报只写结论不写数 |
| Gate 1′ fixed before the new seeds | `quality_section.md` 第 2 节(PI2 01:28,未看 can 5–9 任何画质数) | — |
| dog × 2 seeds | `quality_section.md` 第 3 节 | — |
| 1 seed | `inference_section.md` 第 4 节 | — |

## Method

| 海报原文 | 出处 | 备注 |
|---|---|---|
| 100 GEMMs;weight per output channel;activation per token;forward / backward 公式;LoRA sees bf16 x, dY | `tinytune/quant.py` 模块 docstring;`results/sq/base_linears.json`(100 项) | 格式定义 |
| Memory: peak 19.9 GB (S) → 17.3 GB (+ kernel fusion) → 13.7 GB (+ int8); swap never grows | `results/abl60.json` `arms.{S,J,F}.max_peak_metal_gb` = 19.927 / 17.316 / 13.736;`segments[].swap_delta_mb` 6 段都 ≤ 0(−67、−34、0、−8、−67、−17) | 实测,每臂 2 段 |
| SwiGLU and q/k norm + RoPE within 1 bf16 ulp of an fp32 reference;LayerNorm + modulation, gated residual | `speed_section.md` 第 3 节"数值";`results/fused_ops.json` tests 字段 | 单测 |
| linear glue / proj unpack / LoRA reuses h: bit-identical | `speed_section.md` 第 3 节"数值"(#3 K2b 21:1x;`keep_lora_h.json` `first_loss_equal`) | — |
| Attention stays MLX SDPA in bf16, as in the baseline S | `results/ladder60.json` `arms.S.flags.bf16_attention` = true(I、F 同) | 配置 |
| keeps its first 8.5 GiB resident;pre-reads next chunk | `preempt_section.md` 第 1 节"各行配置"g3 / P3 | — |
| int8 lower trainer peak frees the 8.5 GiB | `preempt_section.md` 第 1 节 g3(PI3 05:0x) | — |
| footprint ≤ 22.355 GiB, sampled every 0.25 s, one sample over rejects | `preempt_section.md` 第 4 节"内存上限" | — |
| 示意图条长:B 6.38 s (n0, 3 runs), g3 3.63 s (6 runs) | `preempt_section.md` 第 1 节 TTFT 绝对值表,10% 冷 p50,n0+n5 / n4+n6 | 实测;条内分段未测，海报已注明 |

## Result 1 训练速度(倒序消融 S / J / F,`results/abl60.json`,#1 M5 lead 17:2x)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| 三根柱 S 438.7 s、J 357.4 s、F 258.2 s(Typst 画,不用 `speed_bars.png`) | `results/abl60.json` `arms.{S,J,F}.mean_total_s` = 438.72 / 357.41 / 258.18 | 500 步整段均值,每臂 2 段,实测 |
| 1.228× vs S、1.384× vs J | `ratios["S/J"]` = 1.2275、`ratios["J/F"]` = 1.3844 | 实测;J / F 含只能并进 int8 的胶水 |
| S / F 1.699×, equal clock 1.740× | `ratios["S/F"]` `.total_ratio` = 1.6993、`.equal_frequency_ratio` = 1.7399 | 等频是按 MHz 缩放的估算 |
| S / J 1.228×, 1.252× | `ratios["S/J"]` = 1.2275、1.2516 | 同上 |
| J / F 1.384×, 1.390× | `ratios["J/F"]` = 1.3844、1.3902 | 同上 |
| paired S / F 1.709× / 1.689× | `ratios["S/F"].paired_total_ratios` = 1.7093 / 1.6893 | 实测 |
| one S J F F J S session; seeds 0 / 1 | `pattern` = SJFFJS;`segments[].seed` | — |
| F / O attention bwd 1.056× whole, 1.067× steady, 1.076× equal clock; extra, not accumulated | `results/k4_own_attn_bwd_full.json` `ratios.O` = 1.0562 / 1.0666 / 1.0758(F O O F,每臂 2 段) | 实测;稳态与等频口径见报告 1.2 节 |
| same quality(F / O 行) | `results/attn_bwd_quality.json`(分支 `k4h/attn-bwd-quality` `06598d2`;lead 10:1x 从 `work/K4h/score/*/scores.json` 逐 run 复算):`gate1p.mean_pp` = −8.00 [−19.33, +0.00],`pass` = upper bound < 5 pp;DINO +0.0483 [−0.0172, +0.1422]、CLIP-I +0.0237 [−0.0104, +0.0633]、CLIP-T +0.00057 [−0.0073, +0.0075] | 实测,缩小版 3+3 对 × 25 张(25 prompts × 推理种子 0),CLIP ViT-B/16,498 步;can s7 F 离群 run(F 11/25 丢,**未剔除**),去掉后 −1.6 pp;只写"无退化 / 画质不变",不写 O 比 F 好 |
| 60 LoRA layers, sigma grid 290, no checkpointing, TE + VAE offloaded, bf16 attention;S = mflux with bf16 linears; J = S + element-wise fusion | `arms.S.name`、`arms.J.flags`;口径 #1 M5 lead 17:2x、11-26 goal_tonight 第一节第 1 条 | 配置 |
| the earlier S I F C C F I S session (1.676×) is a retest in the report appendix | `results/ladder60.json` `ratios["S/F"].total_ratio` = 1.6758;报告附录 B | 独立一次测量,不上海报头条 |
| Goal was ≥ 1.2× | `README.md` | — |
| vs mflux's default numerics (fp32 GEMM, fp32 attention), F's configuration (C′, separate session) 2.056× | `results/s60_abccba.json` `ratios.C.total_ratio` = 2.0555(A′ / C′;C′ 与 F 同配置,`results/abl60.json` 的 F 时间 258.18 s 对 s60 C′ 260.89 s = 0.990);定位按 #19 PI7 19:0x("对照行") | 跨会话,实测。2.320× 不上海报 |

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
| 图 `gate1p_paired.png`、`quality_delta.png` | `poster/fig/`(`poster/figures.sh`,300 dpi;与 `results/report/` 同一脚本同一输入,只改 dpi) | — |

## Result 3 推理(M5)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| 1024²: 1.50× / 1.67× | `inference_section.md` 第 1 节;`results/infer/t1024.json` | 实测,A Q O O Q A,每段 2 张;第一段 A 1069 MHz 偏慢(1.50× 用两段 A 均值),等频 1.51× 是估算 |
| 512²: 1.48× / 1.82× | 同上;`results/infer/t512.json` | 实测，每段 3 张;A 1203 / O 1170 MHz(差 2.8%),等频 1.44× 是估算 |
| 28 steps | `inference_section.md` 开头 | — |
| 1024² image edit 1.43× | `results/edit_speed.json` `ratio_A_over_O.median_total` = 1.4311(A 84.95 / O 59.36 s 中位;A×O 两两范围 1.417–1.466(`range_pairs`,不是同种子配对,#19 PI7 19:01);等频 1.418× 估算,海报不列) | 实测,A O O A + O A A O,每臂 4 张。A 首段与一次 CPU 渲染重叠,去掉后 1.428×(#19 PI7 19:0x),海报取两位不变 |
| reference image, 2304 tokens;A = mflux bf16 as shipped | `edit_speed.json` `setup.reference`、`setup.arms.A` | — |
| CLIP-T O − bf16 +0.0009 [−0.0004, +0.0024];lower bound > −0.005 | `inference_section.md` 第 2 节;`results/infer18/stats.json`(+0.00094 [−0.00043, +0.00238],由报告取整) | 32 prompt,配对 bootstrap 10⁴,实测 |
| CLIP-I gap −0.0018 [−0.0050, +0.0015] | 同上(−0.00179 [−0.00499, +0.00153]) | 实测 |
| DINO gap −0.0143 [−0.0348, +0.0010] | 同上(−0.01426 [−0.03480, +0.00104]) | 实测 |
| margins 0.0066 / 0.0212 | 同上(0.1 s,s = 0.0659 / 0.2118) | — |
| 图 `poster/fig/infer_montage.png`(300 dpi);prompts chosen after the verdict, worst cases | `inference_section.md` 第 2 节"并排图" | 描述 |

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
| Elastic memory: 1.30× faster per step, same kernels | `results/elastic_probe.json`(main `f52aae3`)`07_K5_p1_1_AB` / `07_K5_p1_2_BA` small / big `median_s` 0.8313 / 0.6403、0.8320 / 0.6410 → 配对 1.298 / 1.298,海报取 1.30×;以 JSON 为准(#19 PI7 19:01,1.297 作废) | 实测,两对,每段 50 步 |
| typing signal 2 s early: cold TTFT 2.46 s vs 3.50 s for g3;without it 4.47 s | 同上 `07_K5_p2_{1,2,3}` `cells` L2 [2.292, 2.463, 2.466]、g3 [3.129, 3.504, 3.505]、L0 [4.469, 4.472, 4.494] 中位 | 实测,每格 3 次,同一会话 |
| 0 / 2746 samples over budget | 同上(#19 PI7 19:01 定此数,不用 #6 的旧 2744)12 个 run 的 `run_budget.samples` 之和 2746、`over` 之和 0 | 实测 |
| separate session | 弹性探针与 g3 主表不同会话(g3 主表 10% 冷 3.63 s,这里同会话 g3 3.50 s) | — |
| 48 GB: vs whole-step 0.97–1.46× cold, 1.01–14.1× warm | `preempt_section.md` 结论第 3 条;`results/preempt_naive_48gb.json` | 每格 3 / 3 次，实测 |
| vs no yielding 1.71–1.79× / 1.49–2.30× | 同上 | 实测 |
| g3 runs ≈ 26% higher clock than B; not frequency-corrected | `preempt_section.md` 第 1 节脚注 1(1262 / 1243 vs 998 / 993 MHz) | 实测 |

## Takeaways

| 海报原文 | 出处 |
|---|---|
| 1.70× faster than a strong mflux bf16 baseline | S / F 1.699× 取两位 |
| kernel fusion 1.23×, then int8 1.38× on top | S / J 1.228×、J / F 1.384× 取两位 |
| peak memory 19.9 → 17.3 → 13.7 GB | 同 Method 1 |
| whole agent workflow 1.52× faster (1.43× vs serial), 48 GB | 同标题条(v6 B / P / Q,每臂 2 段) |
| non-inferior / on par | 同 Result 2 / 3 |
| 1.38–3.34× (cold to warm) | 同标题条(冷下界到热上界) |
| 24 GB mode: LLM + training fit (0 / 1174 samples over), separate config | 同标题条 |

## Negative results(SR、SmoothQuant 两条不在 `results/report/` 各节里,出处是 issue 帖;PI7 19:0x 定:照引帖,有 JSON 的一并写,不补新 JSON)

| 海报原文 | 出处 | 备注 |
|---|---|---|
| SR of dY: failed the original Gate 1 like naive | #8(SR 臂 15 簇,00:44:DINO [−2.20, +0.33]、CLIP-I [−2.99, +0.19] 不过);`docs/handoff/H2.md`。相关 JSON `results/sr_dy_cost.json` 只有 SR 的速度代价(512² 每步 64.12 → 66.78 ms),不含画质判决,海报不引其数 | 实测 |
| forward-only int8 +0.0020 = W8A8G8 +0.0020, 3 seeds | #10 QX 00:59 表(can 种子 0–2,500 步均值配对 loss 差) | 实测，各 1 次 |
| SmoothQuant α = 0.5: +0.0020 → +0.0016;target ≤ +0.0007 | #10 QX 00:59、PI 01:01。相关 JSON `results/sq/sq_layers_can.json` 是逐层相对误差(α = 0 / 0.5 / 0.7 / 0.85),不含 loss 差,海报不引其数 | 实测，各 1 次 |
| group-wise g ≤ 256 slower than bf16: 0.41–0.80× (forward GEMM incl. quantization) | `speed_section.md` 第 4 节(256 0.65–0.80×、128 0.41–0.52×);`results/int8_group_cost.json` | 实测,kernel 级。#10 PI 00:18 的 0.39–0.87× 是另一种切法(含 dX),海报按速度节 |
| 7-GEMM flash-attention backward (K1): parity with MLX (1.00–1.01×), not used | `speed_section.md` 第 4 节(N = 1536 1.014×、N = 8704 1.003×);`results/flash_attn_bwd.json`;"7-GEMM" 指 K1 版(#19 PI7 19:0x);海报正文的 fused S·dP 反向是另一个 kernel(`k4_own_attn_bwd_full.json`) | 实测 |
| Both resident at once does not fit (LLM ≥ 17.67 GiB, 15.1 left) → switch per request | `preempt_section.md` 第 3.3 节;措辞按 #20 PI7 20:06 | 实测,数未改 |
| normalized rates sum ≈ 1.05 | `preempt_section.md` 第 3.1 节(d1 三档 1.045–1.055) | 实测，每臂 4 次 |
| ANE: cold TTFT 9% slower | `preempt_section.md` 第 3.2 节(1.093) | 实测，各 3 次 |
| SIGSTOP: ours 0.70–0.95×;94 / 325 samples over 24 GB | `preempt_section.md` 结论第 3 条(后者引自 #5 01:08) | 实测 |
