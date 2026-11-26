# 复现表:报告里 h200 的每个数

一条命令重算全部，并和仓库里的文件比对(#7,PI4 09:4x):

```
benchmark/reproduce_report.sh OUT_DIR [GPU]   # 例:benchmark/reproduce_report.sh /tmp/repro 4
```
- 不给 GPU 时只跑 CPU 项(统计、表、图);给 GPU 时再跑推理 RMS 和 M4 转换器核查。
- 脚本最后用 `benchmark/compare_results.py` 逐个比对：先比字节;JSON 不逐字节相同时逐个比浮点数(容差 1e-6,忽略记录输出路径的 `args.out`)。全部对上时退出码为 0。
- 每项的日志在 `OUT_DIR/<项名>.log`。

**核对记录**
- QX7,2026-11-25 19:08 UTC,main `1251ccb` 加上本次改动(提交为 `7f0a6d5`;运行时工作区 HEAD 是 `0985e4f`,和 `1251ccb` 只差海报和 docs 文件)(#19 PI7 19:0x 第 2、3 条:`preempt_tables.md` 加弹性内存表,新增 `infer_table` 项和 `report/infer_tables.md`),只跑 CPU 部分,退出码 0,13 个文件全部逐字节相同(含新加的 `report/infer_tables.md`)。
- QX7,2026-11-25 19:03 UTC,main `4dcb49e` 加上本次改动(提交为 `0985e4f`;运行时共享工作区的 HEAD 还是 `ddbe3e5`,和 `4dcb49e` 只差 H27 的 `--dpi` 与海报文件;DA7 19:1x 在 `0985e4f` 的干净树上重跑,同样退出码 0、12 / 12 逐字节相同)(#19 PI7 19:0x:速度节头条换强基线阶梯 S / F,`speed_tables.md` 加阶梯表、作废第 1 组附录、F 60 层拆分表,s60 降为对照;`speed_bars.png` 改为 S / I / F 三柱 + A′ 淡色参考),只跑 CPU 部分,退出码 0,12 个文件全部逐字节相同。
- QX6,2026-11-25 15:39 UTC,main `b73070e` 加上本次改动(#19 PI6 15:4x 改头条口径:速度节头条改为两边都 offload 编码器的 `s60`,`speed_tables.md` 表序和措辞、`speed_bars.png` 都改了),只跑 CPU 部分,退出码 0,12 个文件全部逐字节相同。
- QX6,2026-11-25 15:17 UTC,main `c22a739` 加上本次改动(DA6 14:5x 备注 1:附加行的 commit 列改名为"JSON 的 commit 字段",`speed_tables.md` 一行表头变了),只跑 CPU 部分,退出码 0,12 个文件全部逐字节相同。
- QX6,2026-11-25 14:36 UTC,main `c51b90f` 加上本次改动(加入训练速度节的 `speed_table` / `fig_speed`,#19),h200 只跑 CPU 部分(不给 GPU;#19 预算 0 GPU,GPU 项的输入和脚本都没动),用时 6 s,退出码 0。12 个文件全部逐字节相同(含新加的 `report/speed_tables.md`、`report/speed_bars.png`)。GPU 部分的 7 个文件沿用 13:24 那次的结果。
- QX5,2026-11-25 13:24 UTC,main `711c07f` 加上本次改动(加入 #18 推理画质的 `infer18_score` / `infer18_stats`,PI5 13:2x #7),h200 GPU 4,全量一次用时 83 s,退出码 0。17 个文件全部对上:13 个逐字节相同(含 `infer18/scores.json`、`infer18/stats.json`),另 4 个 JSON 数值相同(最大差 0)。
- QX5,2026-11-25 12:58 UTC,main `5b1e041` 加上本次改动(加入 `preempt_table`;H25 12:29 `39289f6` 改过两份 `quality_table.md` 的结论 / 脚注文字，脚本从这两个文件读这段文字),h200 GPU 4,全量一次用时 75 s,退出码 0。15 个文件全部对上:11 个逐字节相同，另 4 个 JSON 数值相同(最大差 0)。
- QX4,2026-11-25 09:40 UTC,main `1bcb374` 加上本文件的 commit,h200 GPU 4,全量一次用时 70 s。14 个文件全部对上:10 个逐字节相同，另 4 个 JSON 数值相同(最大差 0)。

环境:
- 统计 / 表 / GPU 项:`~/inkling_dm/venv_ft`(torch 2.15.0+cu132,diffusers 0.44.0.dev0,numpy 2.5.5)。
- 画图:`~/miniconda3`(matplotlib 3.11.1,numpy 2.5.1,Pillow 12.3.0),因为 `venv_ft` 里没有 matplotlib。
- 硬件:NVIDIA H200,驱动 580.105.08。

输入目录:
- `G` = `~/inkling_dm/out/tinytune/gate1`:Gate 1 / 1′ 的各 run,`<主体>/<臂>_s<种子>/scores.json`,底座是 `<主体>/base/scores.json`。dog 的逐步 loss 在 `dog/<臂>_s<种子>/loss.jsonl`。
- `M` = `~/inkling_dm/out/tinytune/m4`:M5 的 6 个 LoRA,`{A,C,B2}_s{0,1}/`。每个目录有 relay 来的 zip、转换后的 `pytorch_lora_weights.safetensors`、DB4 打的 `scores.json`、逐步 loss CSV。
- `I` = `~/inkling_dm/out/tinytune/infer18`(只有给 GPU 时用):`m5_1024/{bf16,w8,w8a8}/p??_s0.png` 是 #18 的 M5 1024² 出图(A / Q / O 各 32 张，三份 sha256 清单在同目录);`h200_seed_s/bf16/` 是算种子距离 s 的 h200 bf16 图(种子 0 / 1)。
- 模型：`~/inkling_dm/models/flux2/FLUX.2-klein-base-4B`。

## 一表到底

"命令"列是 `reproduce_report.sh` 里的项名，完整参数见脚本。"commit"是这个文件最后一次改动的 main commit。"比对"列是 13:24 那次的实测结果(和 09:40 / 12:58 两次相同;`preempt_tables.md` 12:58 加入,`infer18/*` 13:24 加入)。

| 报告里的数 / 表 | 产出文件(`results/` 下) | 命令(脚本项名) | commit | 输入 | 比对 |
|---|---|---|---|---|---|
| Gate 1′ 判决:合并丢失率差 −1.0 pp [−2.25, +0.15],过;can / clock 分项;旧 15 簇判据(DINO / CLIP-I 不过,CLIP-T 过) | `gate1p/naive.json` | `naive`:`gate1p_stats.py gate1p --root G --cand w8a8g8` | `0425f13` | G | 逐字节 |
| 事后敏感度:阈值 0.25 / 0.35,每 run DINO 均值差 | `gate1p/sensitivity.json` | `sensitivity`:`-m benchmark.gate1p_sensitivity --root G --cand w8a8g8` | `0d9034d` | G | 逐字节 |
| FourTune 主表(5 个主体 × base / bf16 / naive,Δ 配对 t 区间)+ 次要丢失率差 + M4 dog 一节 | `report/quality_table.md` | `quality_table`:`-m benchmark.quality_table --root G --check report/runs.csv --m4 … --with_main --m4_note … --m4_conclusion …` | `39289f6` | G、M | 逐字节 |
| DB3 的逐 run 汇总 | `report/runs.csv` | 不是 h200 脚本的产物(DB3 交的)。`quality_table` 加 `--check` 时逐行复核 | `dfeb052` | G | 119 个 run 复核通过：均值误差 < 1e-6,丢失数相等 |
| M4 主表(dog,M5 的 A / C* / B′ 对 h200 bf16 / naive) | `m4/quality_table.md` | `m4_table`:`-m benchmark.quality_table --root G --m4 … --m4_note … --m4_conclusion …` | `39289f6` | G、M | 逐字节 |
| M4 判据 0–3(0 偏高不满足,1–3 满足) | `m4/stats.json` | `m4_stats`:`-m benchmark.m4_stats --h200_root G --scores …(B2 作 B 传入) --loss A/C 的 CSV` | `4e4c021` | G、M | 逐字节 |
| M4 loss:C − A +0.0019 / −0.0042,B′ − A′,h200 dog naive − none | `m4/loss.json` | `m4_loss`:`benchmark/m4_loss.py --m4 M --gate1 G/dog` | `e299a11` | G/dog、M | 逐字节 |
| M4 转换器核查(A_s1 对 A_s0) | `m4/convert_check_A_s1.json` | `convert_check`(GPU):`benchmark/m4_convert_check.py --run M/A_s1 --ref M/A_s0` | `d335ea9` | M、模型 | 逐字节 |
| 图:Gate 1′ 逐 run 丢失数配对 | `report/gate1p_paired.png` | `fig_paired`:`-m benchmark.report_figures paired --root G` | `ec4c1fe` | G | 逐字节 |
| 图:5 主体 × base / bf16 / naive 拼图 | `report/montage.png` | `fig_montage`:`-m benchmark.report_figures montage --root G` | `ec4c1fe` | G(图片) | 逐字节 |
| 图:主表 Δ + M5 dog 行 | `report/quality_delta.png` | `fig_delta`:`-m benchmark.report_figures delta --root G --m4 …` | `7ceabac` | G、M | 逐字节 |
| #18 单步 RMS 比(512²,bf16 / w8a8 / w8 / w8a8_keep) | `infer/h200_rms_512.json` | `rms512`(GPU):`benchmark/infer_rms.py --resolution 512 --bases bf16,w8a8,w8,w8a8_keep` | `88b490e` | 模型 | 数值相同(差 0) |
| 同上,1024² | `infer/h200_rms_1024.json` | `rms1024`(GPU) | `88b490e` | 模型 | 数值相同(差 0) |
| #18 逐层表(单层 / 累积)+ 尾部三个点 | `infer/h200_layer_rms_512.json` | `layer_rms`(GPU):`benchmark/infer_layer_rms.py` | `c976a1e` | 模型 | 数值相同(差 0) |
| #18 只量化单流 `to_qkv_mlp_proj`(整层 / qkv 列 / mlp 列) | `infer/h200_single_mlp_512.json` | `single_mlp`(GPU):`benchmark/infer_single_mlp.py` | `1bcb374` | 模型 | 数值相同(差 0) |
| 抢占一节全部表格(24 GB 终表 + 消融、48 GB 对 naive、负结果、弹性内存);24 / 48 GB 的 56 个倍数从逐请求 TTFT 重算并 assert 与 JSON 一致 | `report/preempt_tables.md` | `preempt_table`:`benchmark/preempt_table.py --out …`(CPU,只读 JSON) | 本次 | `results/preempt_{final_24gb,naive_48gb,share_negative}.json`、`results/elastic_probe.json`(M5 实测，原始数据在 M5) | 逐字节 |
| 训练速度一节全部表格(头条倒序消融 S / J / F,assert S / J × J / F = S / F;注意力反向 F / O 附加行;复测阶梯 S / I / F / C 与作废第 1 组;mflux 默认数值路径对照 s60;默认常驻脚注;旧 100 层附加行、分母选择、同进程分项、F 60 层与旧 int8 臂一步拆分、负结果);各 JSON 里存的倍数从逐段 / 逐相数据重算并 assert 一致 | `report/speed_tables.md` | `speed_table`:`benchmark/speed_table.py --out …`(CPU,只读 JSON) | 本次(11-26 头条改倒序消融) | `results/{abl60,k4_own_attn_bwd_full,ladder60,ladder60_g1_noisy,step_split60_F,f60_acca,s60_abccba,final_abccba,strict_acca,gate2_abba_recheck,mflux_baseline_512,m5_three_arm_512,fused_*,step_split*,…}.json`(M5 实测,原始数据在 M5) | 逐字节(14:36、15:17、15:39、19:03;11-26 头条改版后待重跑) |
| 图:头条倒序消融 S / J / F 的 500 步整段墙钟和倍数(A′ 淡色参考;A′ / C′、常驻 2.320× 在图注) | `report/speed_bars.png` | `fig_speed`:`-m benchmark.report_figures speed --root results` | 本次(11-26 头条改倒序消融) | `results/{abl60,s60_abccba,f60_acca}.json` | 逐字节(14:36、15:17、15:39、19:03;11-26 头条改版后待重跑) |
| 推理节新加的表:改图速度 O 对 A 1.431×(去掉与渲染重叠的 A 第 1 张为 1.428×)、1024² VAE 解码占比 A 1.56–1.63% / O 2.12–2.36%;JSON 里存的倍数和占比逐个 assert | `report/infer_tables.md` | `infer_table`:`benchmark/infer_table.py --out …`(CPU,只读 JSON) | 本次 | `results/edit_speed.json`、`results/infer/vae_share1024.json`(M5 实测,原始数据在 M5) | 逐字节 |
| #18 推理画质的逐图分数(CLIP-T、对 bf16 的 CLIP-I / DINO、种子距离)| `infer18/scores.json` | `infer18_score`(GPU):`-m benchmark.infer_quality score --root I/m5_1024 --prompts benchmark/infer_prompts_32.txt --seed_dir I/h200_seed_s/bf16` | `23ff9ad` | I、CLIP / DINO 模型 | 逐字节 |
| #18 推理画质判决:O 持平(dT、保真 gap 的 bootstrap CI,加种子判据) | `infer18/stats.json` | `infer18_stats`:`-m benchmark.infer_quality stats --scores …` | `23ff9ad` | 上一行 | 逐字节 |
| 判据对照表(新旧判据、为什么改、时间线) | `report/criteria_table.md` | **手写，没有生成脚本** | `ec4c1fe` | — | 只核了数：见下 |

## 没有逐字节复现的部分
- **`report/criteria_table.md` 是手写的**。我把表里的数和 JSON 核了一遍：
  - Gate 1′ 合并 −1.0 pp [−2.25, +0.15](`naive.json` 里是 −1.025),can −1.5 [−3.75, +0.55],clock −0.55 [−1.50, +0.45]:一致。
  - 旧判据 DINO −0.35 [−1.42, +0.39]、CLIP-I −0.09 [−1.15, +0.74](`old_15_cluster.*.normalized`):一致。
  - 敏感度 0.25:−0.80 [−2.05, +0.40];0.35:−0.70 [−1.825, +0.375];DINO 均值差 +0.0072 [−0.0038, +0.0181]:一致。
  - **严重失败 run 数**(bf16 can 5/20、clock 3/20;naive can 4/20、clock 3/20)和"为什么改"一节里引用的 issue 数字(H2 00:02 / 00:31、PI 01:01 等)**没有复核**。它们不在任何 JSON 里。
- **M4 的两段文字**(`--m4_note` 脚注、`--m4_conclusion` 结论)是 PI4 / H24 写的，作为参数传进脚本。复现时从仓库里的 `m4/quality_table.md` 取出原文。所以表里的数字可以复现，这两段文字只是原样回填。
- **上游**:`scores.json` 是 DreamBooth 打分(`dreambooth_score.py`)的产物;Gate 1 的训练和出图(`gate1.sh`)、M5 的训练和 relay 都不在本表范围内。本表从 `scores.json` / loss 文件 / 模型权重往下算。M4 的 `scores.json` 是 DB4 打的,H24 抽 A_s0 / C_s0 独立重打过，结果相同(#16 09:1x)。
- `report/infer_montage.png`(#18 并排图)不在脚本里:只作描述，按 PI5 13:2x(#7)不加。生成命令见 `README.md`。
- `speed_section.md` 是手写的，表里的数取自 `speed_tables.md`(排版、行名和保留位数有调整，数相同);正文里标"引自 #x"的数不在 JSON 里。速度 JSON 是 M5 上的汇总，从 M5 原始逐段文件重算不在 h200 上做。
- `workflow_section.md` 是手写的，数来自 M5 的 `inkling/work/K1/v6/summary_v6.json`(`tools/report_v6.py`,lead 04:3x 复核);v6 的 take 原始目录在 M5,不在 h200 上复现。
- `results/attn_bwd_quality.json`(注意力反向画质,缩小版)在 M5 上由 `benchmark/attn_bwd_quality.py` 从 `inkling/work/K4h/score/*/scores.json` 生成(分支 `k4h/attn-bwd-quality` `06598d2`),不在 h200 上复现;lead 10:1x 从原始 scores 逐 run 复算一致。
- `preempt_section.md` 是手写的，表里的数取自 `preempt_tables.md`(排版和行名有调整，数相同);正文里标"引自 #x"的数不在 JSON 里，由 DA5 11:40 对过原帖(#6)。抢占的 JSON 本身是 M5 上的汇总，从 M5 原始目录重算不在 h200 上做。
- 不在 PI4 列的范围内、也没跑的:`gate1p/e6b.json`、M5 侧速度数的原始逐段文件(#1;`results/` 里的汇总 JSON 已由 `speed_table` 复算)。

## 测试(全量 `pytest tests/`,h200,`venv_ft`,09:3x)
- **49 passed,0 failed**。能收集到的 7 个文件都过了:`test_emulation`、`test_gate1p_stats`、`test_gate_stats`、`test_infer_quality`、`test_mflux_lora`、`test_mflux_sigma`、`test_quant`。
- **7 个文件在 h200 上收集失败，缺的都是 Apple 专用包**,只能在 M5 上跑：
  - 缺 `mlx`:`test_flash_attn`、`test_fused`、`test_int8_gemm`、`test_memory`、`test_sched`、`test_smooth`。
  - 缺 `mflux`:`test_lora`。
