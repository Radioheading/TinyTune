# 报告(画质 / 推理 / 抢占 / 训练速度):文件索引

## 摘要(11-26 晚,新故事;英文正文见 `report.md`)

- **动机**:Mac 是用户天天用的机器;后台训 LoRA 不能让前台本地 LLM 变卡。没有 trainer 时 Splash(Qwen3.8-27B-4bit)decode 106.2 tok/s;训练和 LLM 直接并跑降到 26.0 tok/s;我们按 block 让出 83.5 tok/s(`e3_summary.json`)。
- **Novelty 原句**:"First native W8A8G8 training on a MacBook, with optimized kernels and millisecond-level preemption." native = 前向 / 反向 GEMM 真在 M5 MPP `matmul2d` 上跑 int8×int8→int32。不写"首个端侧 int8 训练"(PockEngine 在 DSP 上做过)。
- **三招各一个数**:
  - 原生 int8 训练:**1.79×**(整套系统 F+O 对 mflux bf16 S,500 步整段,dog 512²;配对 1.788 / 1.794;阶梯 S/F 1.678×、F/(F+O) 1.067×;峰值 19.93 / 13.74 / 13.20 GB)。频率句照观察员 21:3x 原文,不折算。
  - 优化 kernel:注意力反向比 MLX 0.32.4 快 **1.5–1.8×**、比 PyTorch MPS 快 **3.1–3.3×**(A B B A,两次)。
  - 毫秒级让出:Run together / Per-step preemption / Per-block preemption (ours):decode **83.5 vs 26.0 tok/s = 3.2×**;追问首字 **0.13 vs 0.27 s = 2.1×**;训练保持单跑 **90%**(0.901;per-step 0.925、run together 0.926)。
- **画质**:**持平**(只列均值):mflux bf16 0.5909 / 0.7843 / 0.3054;ours (F+O) 0.5986 / 0.7842 / 0.3065;no LoRA 0.2091 / 0.6480 / 0.3103(DINO / CLIP-I / CLIP-T)。不写 CI、不写丢失率。
- **1024²**:占位 `TBD (1024² S/(F+O), running)`。
- **附录**:workflow 1.52×(注明脚本 5 × 30 s 停顿、B 臂合计峰值 54.8 GiB > 48 GB);首字 14×(旧 trainer / 48 GB / 步内 10% / 热请求);h200 仿真 57 对;旧阶梯 1.676× / 旧消融 1.699×。
- **新文件**:`report.md`(英文正文)、`base_vs_lora.png`(三主体 base vs LoRA,`make_base_vs_lora.py` 生成)、`../m5_1127/`(汇总副本 + `PROVENANCE.md`)。旧 `*_section.md` 的数不改,只引用;旧摘要见文末。

## 各节总表

旧中文各节仍在,新故事以 `report.md` 为准。结论句都是从各节原样摘出来的，不是新写的;数以各节和它们引用的 JSON 为准。

| 节 | 文件 | 结论(原句，出处) | 判决状态 |
|---|---|---|---|
| Agent workflow(v6) | `workflow_section.md` | "整个 workflow **P / B = 1.520×**(B 696.2 s / P 458.0 s;配对 1.518 / 1.523)";"P / Q = **1.426×**(Q 653.2 s),即串行要多等 **195.2 s**";"B 臂各进程合计峰值 **54.8 GiB > 48 GB 物理内存**" | 实测,每臂 2 段,B P Q Q P B;lead 04:3x 从原始日志复核(#1) |
| 画质(训练) | `quality_section.md` | "合并差 **−1.0 pp [−2.25, +0.15]**,**过**。"(第 2 节);"dog 2 个种子上,LoRA 画质与 bf16 持平。"(第 3 节) | Gate 1′ 过(判据 #8 PI2 01:28 写死);M4 判据 1–3 满足、0 偏高越界(PI4 09:4x 结案) |
| 推理 | `inference_section.md` | "M5 上的 int8 推理(O),1024² 下比 mflux bf16 快 1.50×、比 mflux 8-bit 快 1.67×;在 32 条 prompt 上，画质和 bf16 持平，对 bf16 图的保真不比 mflux 8-bit 差。"(第 2 节结论句);改图(编辑模式 1024²):"A 84.95 s / O 59.36 s(中位),O 对 A **1.431×**"(第 1 节) | O 判持平(判据 #18 H24 08:3x 写死);O′ 不做 |
| 抢占 | `preempt_section.md` | "g3(P2 + int8 训练 + Splash release 时保留 8.5 GiB)对 naive B(整步让出 + Splash 全释放),抢占 TTFT **冷 1.38–1.71×、热 2.30–3.34×**(请求到达点 95% → 10%),**0 / 1174 个内存采样超限**"、"**LLM 和训练放进同一个 24 GB 预算(fits LLM + training in 24 GB;按请求切换内存,0 / 1174 采样超限)**:不是两者同时常驻(同时常驻放不下,见第 3.3 节),而是请求来时训练让出、Splash 恢复,答完再还给训练"(结论第 1 条);新增一行(对 g3,不改头条):"用户空闲时 trainer 进大内存档,同 kernel 下每步 1.30×(两对都是 1.298×);打字信号比请求早 2 s 时冷 TTFT 2.46 s,对 g3 3.50 s;不提前则是 4.47 s,比 g3 慢 0.97 s;0 / 2746 个预算采样超限"(结论第 3 条) | 定稿(PI4 09:3x),DA5 11:40 独立核对一致,PI5 11:4x 结案;弹性内存一行按 PI6 17:3x 写死的判法(#6),M5 lead 13:2x 判条件满足 |
| 训练速度 | `speed_section.md` | "强基线 S 对我们的最终配置 F,500 步整段墙钟 **1.699×**"(结论第 1 条,倒序消融 S J F F J S);"S / J = **1.228×**"(kernel 融合)、"J / F = **1.384×**"(int8 GEMM + 只能并进 int8 的胶水)(结论第 2 条);注意力反向在 F 上 **+1.056×**(稳态 +1.067×,附加行,不累计;画质不变,缩小版 3+3 对);复测阶梯 1.676×(S / I 1.161×、I / F 1.444×,附录 B);对照"mflux 默认数值路径"A′ / C′ 2.056×、A′ / B′ 1.785×,常驻 2.320× 只作脚注 | 头条口径 11-26 `goal_tonight.md` 第一节第 1 条;倒序消融 lead 17:2x 复核(#1);复测 PI6 17:4x 判定(M5 lead 12:4x 独立复算逐位一致);复测第 1 组作废(附录 A);DA7 19:1x 核过旧阶梯表内 0 处数值不一致 |

## 文件

全部只作描述;训练画质的判决只看 Gate 1′(#8 PI2 01:28 写死),推理画质的判决只看 #18 H24 08:3x 的判据,抢占只报 PI4 09:3x 定稿的口径。画质节每个 run 100 张图(25 prompt × 推理种子 0–3),各训练、出图 1 次,实测。h200 上能重算的文件和比对结果见 `REPRODUCE.md`。

| 文件 | 内容 | n | 生成 |
|---|---|---|---|
| `report.md` | 新故事英文正文:Abstract / 1 Introduction / 2 Related Work / 3 Design / 4 Evaluation / 5 Limitations / 附录 A–D / Sources 表 | 见各节 | DPk 手写;数来自 `results/m5_1127/`、`results/*.json` 和 #1 帖 |
| `base_vs_lora.png` | 三主体(monster / can / clock)上排 base、下排 + LoRA,同一 prompt、推理种子 0 | 每格 1 张 | `make_base_vs_lora.py`(PIL,只用 CPU) |
| `../m5_1127/` | 新故事引用的汇总副本:`e1_summary.json`、`e3_summary.json`、`tradeoff.png`、`quality_s_vs_fo.json`、`demo_v6_card.json`、`workflow_v6_summary.json`,原路径 / SHA-256 / #1 帖见 `PROVENANCE.md` | — | DPk 拷贝,原文件未改 |
| `workflow_section.md` | 报告 agent workflow 一节:v6 三臂(B mflux 强基线并行 / P ours 并行 / Q ours 串行)的 workflow 墙钟、LoRA 训完、插话首字、agent 段 LLM 占比(含 / 不含脚本停顿)、B 臂内存压力、方法与限制 | 每臂 2 段,同一个 replay 参考(38 次调用),B P Q Q P B | 手写,数来自 M5 `inkling/work/K1/v6/summary_v6.json`(`tools/report_v6.py`);lead 04:3x 复核(#1) |
| `quality_table.md` | FourTune 式主表:5 主体(另附 M4 dog 节) × {base, bf16, naive} 的 DINO / CLIP-I / CLIP-T 均值,Δ 和配对 t 95% CI;次要是 Gate 1′ 丢失率差和阈值敏感度 | dog / cat / dog6 3 种子,can 25,clock 23 | `python -m benchmark.quality_table` |
| `quality_section.md` | 报告画质一节草稿(主表、Gate 1′ 判决、M4、推理画质结论、已知差异) | 见各节 | 手写,数来自本目录、`results/m4/` 和 `results/infer18/` |
| `inference_section.md` | 报告推理一节:速度(1024² / 512²,O 对 A / Q;改图 1024² O 对 A)、#18 推理画质判决(O 持平)、单步误差:16% 是诊断脚本 timestep 约定造成的,正确约定下 0.0211 vs h200 0.0209、已知限制 | 速度每臂 2–3 张 × 2 段;画质 32 prompt × 种子 0 × 3 臂 | 手写,数来自 `results/infer18/` 和 #18 原帖 |
| `quality_delta.png` | 主表 Δ(naive − bf16)的森林图;含 M5 dog 行(C* − A、B′ − A,2 种子) | 同上 | `python3 -m benchmark.report_figures delta` |
| `gate1p_paired.png` | Gate 1′ 逐 run 丢失数,按种子配对 | can 5–24,clock 3–22 | `report_figures paired` |
| `montage.png` | 5 主体 × {base, bf16, naive} 示例图(选图规则看图前写死) | 训练种子 0,prompt 0 / 5 / 10 | `report_figures montage` |
| `preempt_section.md` | 报告抢占一节(24 GB 主表 + 消融、弹性内存一行、48 GB 对 naive、负结果、方法) | 每格 3 次;g3 / B 每格 6 次 | 手写,表由 `python3 benchmark/preempt_table.py` 从 `results/preempt_*.json`、`results/elastic_probe.json` 出 |
| `preempt_tables.md` | 抢占一节全部表格的脚本输出(24 GB / 48 GB 倍数从逐请求 TTFT 重算并 assert 与 JSON 一致;负结果表;弹性内存 P1 / P2 / 误报表和预算超限合计) | 同上 | `python3 benchmark/preempt_table.py --out …`;`reproduce_report.sh` 逐字节比对 |
| `speed_section.md` | 报告训练速度一节(头条倒序消融 S → J → F 500 步整段、注意力反向附加行、mflux 默认数值路径的对照、默认常驻的脚注、旧 100 层附加行、分母选择、同进程分项、F 60 层一步拆分、负结果、方法、限制、作废组附录 A、复测阶梯附录 B) | 整段每臂 2 段;分项每项 1 组 | 手写,表由 `python3 benchmark/speed_table.py` 从 `results/*.json` 出 |
| `speed_tables.md` | 训练速度一节全部表格的脚本输出(头条倒序消融 S J F F J S、注意力反向 F O O F、复测阶梯、s60 / f60、旧 100 层、分项、拆分、负结果;各 JSON 里存的倍数从逐段 / 逐相数据重算并 assert 一致,另 assert S / J × J / F = S / F) | 同上 | `python3 benchmark/speed_table.py --out …`;`reproduce_report.sh` 逐字节比对 |
| `speed_bars.png` | 头条倒序消融 S / J / F 500 步整段墙钟(柱 = 2 段均值,点 = 各段)和 S / J、S / F、J / F;s60 的 A′ 作淡色参考柱(另一组),A′ / C′ 和常驻的 2.320× 写在图注 | 每臂 2 段 | `python3 -m benchmark.report_figures speed --root results` |
| `infer_tables.md` | 推理一节新加的两张表的脚本输出:改图速度(A / O 中位、两两范围、等频,和去掉与渲染重叠的 A 第 1 张后的倍数)、1024² VAE 解码占比;JSON 里存的倍数和占比逐个 assert | 改图每臂 4 张;VAE 每臂 3 张 | `python3 benchmark/infer_table.py --out …`;`reproduce_report.sh` 逐字节比对 |
| `infer_montage.png` | #18 M5 1024² 并排图:A / Q / O × prompt 0 / 13 / 29 / 31,种子 0;选图在判决后按数据挑最低值 + 文字招牌(PI5 12:0x),只作描述 | 12 张 | `python3 -m benchmark.report_figures infer` |
| `criteria_table.md` | 新旧判据对照,为什么改、什么时候改 | — | 手写 |
| `runs.csv` | DB3 的逐 run 汇总,已逐行复核 | 119 run | DB3 |

M4(M5 训练的 LoRA)的 dog 表在 `results/m4/quality_table.md`;推理画质(#18)的逐图分数和判决在 `results/infer18/{scores,stats}.json`(`python -m benchmark.infer_quality score/stats`;`benchmark/reproduce_report.sh` 已覆盖这一步(QX5 `272bd05`),并排图 `infer_montage.png` 不在其中;图在 h200 `out/tinytune/infer18/m5_1024/`,种子距离用 `infer18/h200_seed_s/bf16`)。h200 上没有 CJK 字体，图内文字用英文。

## 旧口径(11-26 白天,已弃用)

以下摘要保留原文,只作历史;新故事见顶部和 `report.md`。

- **动机(填空隙)**:用户看页面 / 回话时 GPU 空着。本机 472 个会话、2,653 个"agent 回合结束 → 用户下一条消息"的真实间隔(剔除 >30 min 的离开):用户停顿 p10 18 s / p25 55 s / **p50 136 s** / p75 322 s / p90 699 s,均值 263 s(观察员 03:5x 实测,只读时间戳)。v6 脚本每次停顿固定 30 s,落在 p10–p25,比真实用户短,所以 Q 臂测出的占比偏保守。训练从 agent 开工就启动,按 block 让出填进这些空隙,大模型优先,训练从不抢它的时间。**Q 臂 agent 段(需求回车 → 最后一次脚本工具结束,315.3 s)的 LLM 占比:含脚本 5 × 30 s 停顿 34.0%(逐段 35.3% / 32.8%),不含停顿 64.9%(66.2% / 63.6%)**;两段均值拆分:LLM 107.3 s、工具 0.15 s、脚本停顿 150 s、脚本打字 57.7 s、其他 0.08 s。30 s 停顿和 5 字 / s 打字都是脚本值,不是实测。附表:P 33.3%(不含 58.3%)、B 34.4%(53.7%);整个 workflow 口径 B 21.5% / P 26.7% / Q 17.3%。每臂 2 段,同一个 replay 参考(38 次调用),B P Q Q P B 交错。
- **头条 3 个数**:LoRA 训练 **1.70×**(500 步整段实测;`results/abl60.json` S / F = 1.699× 取两位;倒序消融 S J F F J S 镜像交错,每臂 2 段;先 kernel 融合 1.228×、再 int8 + 胶水 1.384×;S 1220.5 / F 1192.0 MHz,未做等频折算,等频 1.740× 是估算;画质节判 int8 非劣,F 是最终配置,**trains natively in int8 (W8A8G8)**);训练时大模型首字快 **14×**(实测;48 GB,按 block 对整步让出、热请求、请求在步内 10% 到达;p50,每格 3 次;同一 trainer / Splash 按到达点交错;48 GB 这组频率未锁,10% 热格 ours 1023 vs 整步让出 1114 MHz,未做等频折算;`preempt_section.md` 第 2 节);整个 workflow **1.52×**(P / B,实测;B 696.2 / P 458.0 s,配对 1.518 / 1.523;对串行 Q 1.43×,Q 653.2 s,串行多等 195 s、LoRA 晚 179 s)。11-26 03:30–04:32,powermode 2,48 GB、不限内存,B P Q Q P B 每臂 2 段;平均 MHz B 1196 / P 1159 / Q 1169,未做等频折算。**B 臂各进程合计峰值 54.8 GiB > 48 GB 物理内存**(P 38.3 / Q 37.0 GiB;mflux 训练器本身 19.66 GB vs 我们 13.69 GB),B 的慢里有一部分是内存压力,详见 `workflow_section.md`。
- 一行副标题:**24 GB 模式:LLM + 训练放进同一个 24 GB 预算**(#6 弹性内存,另一组配置;按请求切换内存,不是同时常驻;0 / 1174 采样超限)。这与 v6 的 1.52× 无关:v6 是在 48 GB 上、不限内存测的。

倒序消融是 S → J(+ kernel 融合)→ F(+ int8);注意力反向是在 F 上的增量 +1.056×(稳态 +1.067×,F O O F),不进 1.699×、不累计;**画质不变**(缩小版 3+3 对 × 25 张,丢失率差 95% CI 上界 0 pp < 5 pp,第 1.2 节)。先前 S I F C C F I S 阶梯(1.676×)只作复测放附录 B。
