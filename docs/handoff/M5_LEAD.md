# HANDOFF M5_LEAD(11-25 03:0x EST;第三班 M5LEAD3,任期 23:57–03:30)
总 issue #1(头条 + 每次决定);抢占 #6;速度线 #3;基线 / 头条 #4;推理 #18(本班新开);M4 画质 #16。
所有数为实测,另标"估算"。任务书:`inkling/work/M5/briefs3/`;旧会话 resume ID:同目录 `old_sessions.txt`。

## 1. 结论
- **60 层头条(官方分母)= 2.320×**(#1 02:5x,lead 从原始 json 算;DAc 的表待贴):mflux 全 bf16 gc0 编码器常驻 vs ours
  (int8 + 全部融合 + bf16 attention,`--fused` 含单流解包 6d30bfc + keep_lora_h 6329bd4)。A C* C* A 各 1 次,500 步。
  配对 2.331 / 2.309,稳态 2.323,等频约 2.27×(估算)。A 605.8 / 595.2 s(43.6 GB,换页),C* 259.9 / 257.7 s(21.9 GB)。
  原始 `inkling/work/DA/f60/out/`。旧 100 层 2.187×、严分母 1.927× 留作附加行。
- **M5 LoRA 画质修好**(#16):旧头条 LoRA 是 100 层(配方 60 层),mflux 自己出图也坏(两头粘连 / 拉长)。
  E1(60 层)干净;E2(100 层 + 28 步 sigma 网格)不粘但构图雷同;mflux 500 步时 sigma 网格被压到低噪声端(中位 0.18)。
  **最终配置 = 60 层 `examples/dreambooth/mflux_klein_base4b_512_60.json` + `--sigma-grid-steps 290`**(KS 最近 U(0,1),
  K2c / QX3 独立算出;按 PI3 06:1x 规则在看图前选定)。E3 出图干净(K2c 目视,1 种子)。M4 主表按 FourTune 方式报(PI3)。
- **24 GB 抢占**(#6):Splash 加 `--max-memory 20G` 后多请求不再超限(之前 q1–q3 KV 涨到 23.18 GiB)。终表初版
  5 行 × 4 位置全 0 超限,DAc 独立重算逐项一致(`results/preempt_final5_n.json`)。主行 g3(P2 + int8 训练 + keep 8.5)
  对同组 B 原版冷 1.39–1.78× / 热 2.23–3.33×;f1 冷 1.19–1.51× / 热 1.36–2.01×。定稿等 n5(第二次 B,n0 频率最低)。
- **共驻探针 a**(K1c):int8 trainer 峰值可压到 6.2 GiB(cache 0)但每步慢 70%;中间档 `08_K1_p2_trainer_cache` 排着。
  共驻账:15.3(Splash target+draft)+ 6.2 = 21.5 GiB,余 0.85。ANE 探针 b(DBc `08_DB_ane1/2`)、Splash 内存扫
  (`08_DB_p2mem_*`)排着。我的预测在 #6 01:2x:共驻热 8–15×、冷约 2×(估算);ANE 单独做不出 TTFT 收益。
- **推理 1024²**(#18,K2c):ours 35.3 s/张,mflux bf16 53.0,mflux 8-bit 58.9 → 1.50× / 1.67×(实测)。**画质待补**:
  ours 单步 RMS 误差 16–18%(CFG 下 0.61),mflux 8-bit 2.3%(0.08);出图看着正常,PSNR 22.6 对 25.4 dB。
- 用户决定(02:2x):不做 int8 attention;LoRA 保持 bf16 不做低比特;解包进头条。K3 的 LoRA-in-quant 只用未量化原值
  算 x·Aᵀ(fp32 累加),对拍通过,计时排着;用户对 (b) 是否继续尚未明确回复,新主管可再确认。

## 2. 在跑 / 排着(03:0x,队列 runner 在 `lead` 会话,别动)
- 在跑:`07_DA_s60_01`;排着 `07_DA_s60_02…06`(严分母 A′ B′ C′ C′ B′ A′,约 03:40 完,DAc 收、我复核;**不要停**)。
- 之后(按名字):`07_K2_infer_t512`;`08_DB_ane1_on / ane2_off / p2mem_16G/17G/18G`;`08_K1_n_n5_b2fullm20`(终表定稿)、
  `08_K1_p2_trainer_cache`、`08_K1_q_d1_slices / q_d2_bgqos`(decode 并行 48 GB 信号);`08_K2_infer_gallery512 / split`;
  `08_K3_lq_ops_a / b / lq_step`。
- tmux `-L inkling`(pane pid):K1c 94765、K2c 94836、K3 24103、DAc 10217、DBc 5412。不动 lead、usage_*、OBS。
- relay:旧 6 个 LoRA 已转 h200(观察员核过 sha256)。**60 层两组的 LoRA(f60 + s60)出数后要请 relay 到
  `~/inkling_dm/out/tinytune/m4/`**(#16 格式,代码块里写 `@controller relay:`),E3 由 K2c 请。

## 3. 下一步(≤3)
1. 收 s60(用户要的 B′ 行:int8 + 融合、不开 bf16 attention,丢编码器),从原始 json 复核,贴 #1;请 relay 两组 LoRA。
2. 收 n5 定稿 24 GB 终表;收共驻 / ANE / decode 并行三个探针,和 PI3 在 #6 定 24 GB 下一行。
3. demo(最后做):v1 已出 `inkling/work/M5/demo/out/tinytune_demo_v1.mp4`(实测日志回放,20 s);v2 按用户故事线
   (`demo/STORYBOARD.md`):agent 真调 `train_status` / `preview` 工具,两臂分别现场录。`agent.py` 只在 mock 上通过。

## 4. 坑
- 07_ 段的名字排序会插队:07_K2 项曾插在终表 n3/n4 之间、3 秒单测插进头条第 1/2 段。长组期间要提醒所有人只排 08_。
- tmux 目标用 `-t "=NAME:"`(set-option 要用 `NAME:`);输入框里灰色文字是 Claude Code 的建议占位,不是草稿。
- demo 渲染:gif 输入上 `-t` 要放输出端;drawtext 文字里的 `:` `,` 用 textfile。录制用独立 socket `tmux -L demo`。
- mflux 的 sigma 网格跟 config `steps` 走:改训练步数会改 sigma 分布,`--sigma-grid-steps` 要显式给。
