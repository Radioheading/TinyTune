# 报告(画质 / 推理 / 抢占 / 训练速度):文件索引

## 四节总表

结论句都是从各节原样摘出来的，不是新写的;数以各节和它们引用的 JSON 为准。

| 节 | 文件 | 结论(原句，出处) | 判决状态 |
|---|---|---|---|
| 画质(训练) | `quality_section.md` | "合并差 **−1.0 pp [−2.25, +0.15]**,**过**。"(第 2 节);"dog 2 个种子上,LoRA 画质与 bf16 持平。"(第 3 节) | Gate 1′ 过(判据 #8 PI2 01:28 写死);M4 判据 1–3 满足、0 偏高越界(PI4 09:4x 结案) |
| 推理 | `inference_section.md` | "M5 上的 int8 推理(O),1024² 下比 mflux bf16 快 1.50×、比 mflux 8-bit 快 1.67×;在 32 条 prompt 上，画质和 bf16 持平，对 bf16 图的保真不比 mflux 8-bit 差。"(第 2 节结论句) | O 判持平(判据 #18 H24 08:3x 写死);O′ 不做 |
| 抢占 | `preempt_section.md` | "g3(P2 + int8 训练 + Splash release 时保留 8.5 GiB)对 naive B(整步让出 + Splash 全释放),抢占 TTFT **冷 1.38–1.71×、热 2.30–3.34×**(请求到达点 95% → 10%),**0 / 1174 个内存采样超限**"(结论第 1 条) | 定稿(PI4 09:3x),DA5 11:40 独立核对一致,PI5 11:4x 结案 |
| 训练速度 | `speed_section.md` | "mflux 和我们都在编码完 prompt 后 offload 文本编码器 + VAE,mflux bf16 不开检查点(A′)对我们的 int8 `--fused --bf16-attention`(C′),500 步整段墙钟 **2.056×**"、"A′ / B′ = **1.785×**"(结论第 1 条);mflux 默认常驻的 2.320× 只作脚注 | 头条口径用户定(#19 PI6 15:4x;数来自 #1 M5 lead 03:3x,#4 DAc 03:40 逐项一致);DA6 14:5x 核过初稿、15:4x 核过改口径稿,都是 0 处不一致(#19) |

## 文件

全部只作描述;训练画质的判决只看 Gate 1′(#8 PI2 01:28 写死),推理画质的判决只看 #18 H24 08:3x 的判据,抢占只报 PI4 09:3x 定稿的口径。画质节每个 run 100 张图(25 prompt × 推理种子 0–3),各训练、出图 1 次,实测。h200 上能重算的文件和比对结果见 `REPRODUCE.md`。

| 文件 | 内容 | n | 生成 |
|---|---|---|---|
| `quality_table.md` | FourTune 式主表:5 主体(另附 M4 dog 节) × {base, bf16, naive} 的 DINO / CLIP-I / CLIP-T 均值,Δ 和配对 t 95% CI;次要是 Gate 1′ 丢失率差和阈值敏感度 | dog / cat / dog6 3 种子,can 25,clock 23 | `python -m benchmark.quality_table` |
| `quality_section.md` | 报告画质一节草稿(主表、Gate 1′ 判决、M4、推理画质结论、已知差异) | 见各节 | 手写,数来自本目录、`results/m4/` 和 `results/infer18/` |
| `inference_section.md` | 报告推理一节:速度(1024² / 512²,O 对 A / Q)、#18 推理画质判决(O 持平)、单步误差:16% 是诊断脚本 timestep 约定造成的,正确约定下 0.0211 vs h200 0.0209、已知限制 | 速度每臂 2–3 张 × 2 段;画质 32 prompt × 种子 0 × 3 臂 | 手写,数来自 `results/infer18/` 和 #18 原帖 |
| `quality_delta.png` | 主表 Δ(naive − bf16)的森林图;含 M5 dog 行(C* − A、B′ − A,2 种子) | 同上 | `python3 -m benchmark.report_figures delta` |
| `gate1p_paired.png` | Gate 1′ 逐 run 丢失数,按种子配对 | can 5–24,clock 3–22 | `report_figures paired` |
| `montage.png` | 5 主体 × {base, bf16, naive} 示例图(选图规则看图前写死) | 训练种子 0,prompt 0 / 5 / 10 | `report_figures montage` |
| `preempt_section.md` | 报告抢占一节(24 GB 主表 + 消融、48 GB 对 naive、负结果、方法) | 每格 3 次;g3 / B 每格 6 次 | 手写,表由 `python3 benchmark/preempt_table.py` 从 `results/preempt_*.json` 出 |
| `preempt_tables.md` | 抢占一节全部表格的脚本输出(24 GB / 48 GB 倍数从逐请求 TTFT 重算并 assert 与 JSON 一致;负结果表;decode / 训练重叠探针的 S、带宽、频率,从 `overlap_probe.json` 逐窗口重算并 assert) | 同上 | `python3 benchmark/preempt_table.py --out …`;`reproduce_report.sh` 逐字节比对 |
| `speed_section.md` | 报告训练速度一节(头条 500 步整段(两边都 offload 编码器)、mflux 默认常驻的脚注、旧 100 层附加行、分母选择、同进程分项、一步拆分、负结果、方法、限制) | 整段每臂 2 段;分项每项 1 组 | 手写,表由 `python3 benchmark/speed_table.py` 从 `results/*.json` 出 |
| `speed_tables.md` | 训练速度一节全部表格的脚本输出(各 JSON 里存的倍数从逐段 / 逐相数据重算并 assert 一致) | 同上 | `python3 benchmark/speed_table.py --out …`;`reproduce_report.sh` 逐字节比对 |
| `speed_bars.png` | 头条组(A′ / B′ / C′,两边都 offload 编码器)500 步整段墙钟(柱 = 2 段均值,点 = 各段)和对 mflux bf16 的倍数;常驻的 2.320× 写在图注 | 每臂 2 段 | `python3 -m benchmark.report_figures speed --root results` |
| `infer_montage.png` | #18 M5 1024² 并排图:A / Q / O × prompt 0 / 13 / 29 / 31,种子 0;选图在判决后按数据挑最低值 + 文字招牌(PI5 12:0x),只作描述 | 12 张 | `python3 -m benchmark.report_figures infer` |
| `criteria_table.md` | 新旧判据对照,为什么改、什么时候改 | — | 手写 |
| `runs.csv` | DB3 的逐 run 汇总,已逐行复核 | 119 run | DB3 |

M4(M5 训练的 LoRA)的 dog 表在 `results/m4/quality_table.md`;推理画质(#18)的逐图分数和判决在 `results/infer18/{scores,stats}.json`(`python -m benchmark.infer_quality score/stats`;`benchmark/reproduce_report.sh` 已覆盖这一步(QX5 `272bd05`),并排图 `infer_montage.png` 不在其中;图在 h200 `out/tinytune/infer18/m5_1024/`,种子距离用 `infer18/h200_seed_s/bf16`)。h200 上没有 CJK 字体，图内文字用英文。
