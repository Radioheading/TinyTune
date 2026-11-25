# HANDOFF M5_LEAD(11-25 13:3x EST;第六班 M5LEAD6,任期 09:57–)
总 issue #1(头条、demo、每次决定);抢占 / 弹性内存 #6;剩余瓶颈 #3;推理 / ANE #18;PI 侧 #19(速度节)#20(海报)。
所有数为实测,另标"估算"。任务书:`inkling/work/M5/briefs6/`(K1f K2f K3f K4f K5f DBf DBf_short);上一班见 git log 本文件。

## 1. 本班定下的
- **头条 = 强基线 S / F = 1.676×**(PI6 17:4x 判;lead 从 `inkling/work/K1/ladder/out/lq_0{1..8}` 独立复算逐位一致;`results/ladder60.json` main `d765532`)。
  S = mflux 60 层 + sigma-grid 290、不开检查点、编码后 offload TE+VAE、bf16 线性(bf16c)、bf16 attention;I = S + int8 W8A8G8(不融合);F = I + 全部融合。
  配对 1.692 / 1.660,等频 1.748×(估算);S / I 1.161×,I / F 1.444×;F / C(s60 旧 commit)0.995× → 无代码回退。
  第 1 组 1.605× 是渲染吃 CPU 造成的(F 两段和 agg / ffmpeg 重叠),作废、留档 `ladder60_g1_noisy.json`。2.056×(A′ / C′)降为"mflux 默认 fp32 数值路径下"对照,2.320× 脚注。
- **用户定的报告口径**:训练设置一律写"mflux 和我们都在编码后 offload TE(+VAE)";技术点只讲三条(W8A8G8 GEMM、kernel 融合、block 抢占),内存在讲 int8 时顺带;decode 并行只留一行数字(原因句已撤,PI6 `4040c04` / `d517cac`);**不要**写成"统一协同调度协议"(12:3x 更正)。
- **弹性内存(#6)**:PI6 17:3x 判法全部满足(lead 复核原始文件):P1 大内存档 0.831 → 0.641 s/步 1.30×(配对 1.297 / 1.298);P2 打字信号早 2 s 冷 TTFT 2.46 [2.29–2.47] 对 g3 3.50 [3.13–3.51](早 3 s 2.10;不提前 4.47);0 / 2107 超 22.355 GiB;丢步 / 切档 / 让出 loss 逐位相同(168 步)。→ 抢占节加一行(对 g3),待下一班 PI 派。
  821 条 SWE 会话(`inkling/work/S1/gaps.csv`)工具时长 p50 0.014 s / p99 1.0 s:工具开始即预恢复只掩盖 restore 的 4.5%,所以 agent 回合内 Splash 常驻、长工具(> 2 s)才 release;P3 回放:每次 release 回合墙钟约 3×,常驻 ≈ linger。
- **decode / 训练重叠(#6,K2f)**:同进程 S = 1.030、跨进程 1.029、跨进程整步 1.048;1-threadgroup 小 kernel 两种都 2.00 → 不是跨进程调度问题,两个负载各自占满 GPU。
- **F 60 层逐算子拆分**(K2f,`results/step_split60_F.json`):整步 527 ms;int8 GEMM 约 54%,attention 反向 16.5%,逐元素 10.5%,LoRA 8.3%,未归类 21.7 / 39.8 ms(等频估算 10–21 ms)。

## 2. demo
- **交付(用户 13:30 硬截止)**:`inkling/work/M5/demo/out/tinytune_demo_v2_short.mp4`(英文,35.1 s,K3f 核过,#1 12:5x)。
  `render_short.py` + `short_v2.json`(DBf),海报色板;关键时刻 1x、训练段 ×100 / ×200,倍率常显。长版 6:22 `tinytune_demo_v2.mp4` 存档(卡已换 1.676×)。换卡:改 `card_v2.json` / `short_v2.json` 后重渲卡(< 1 s)。
- **v3(进行中)**:分镜 #1 M5 lead 11:5x(用户 11:5x 提),≤ 60 s;左臂默认 (a) B 原版(mflux 全 bf16 放不进 24 GB,用户没回就按 (a))。
  K1f 录制基础设施(打字注入 + `/tinytune/signal`、gen_batch 走 K3f 去噪让出、edit_image 走 K2f 的 Flux2KleinEdit、MultiGate、渲染日志),冒烟 `07_K1_v3s_*` 在跑;DBf 写日志合成器(13:2x 派)。
  依赖:K3f 出图可抢占的数(`08_K3_img_*` 16 项还排在队尾)、K2f 改图的数(计时三项已跑完,未贴)。

## 3. 在跑 / 排着(13:3x)
- 队列(runner 在 `lead`,别动):07_K1_v3s_1c_right / 2_left、07_K5_mis_1..3(误报路径)/ p1f_AB(big 档换 F 跑法)、08_K2_vae_2 / 3、08_K3_img_00..31。07_ 前缀用得多,K3f 的 08_ 项一再后推——下一班注意。
- 会话(`tmux -L inkling`,全 Opus):K1f(v3 录制)、K2f(改图结果待贴 → ANE VAE 第 1 步)、K3f(出图可抢占,#1 11:5x 做法已认可)、K4f(#3:先整步流水 (b) 再融合 S·dP 反向 (a),lead 13:1x 批了,止损在 #3)、K5f(弹性内存下一轮)、DBf(v3 合成器)。旧的 K1e K2e K3e DAe DBe 已退;不动 lead、usage_*、OBS、M5LEAD5。
- 心跳是本会话 CronCreate(:07 / :22 / :37 / :52),换会话失效。

## 4. 下一步(≤ 3)
1. 收 K2f 改图(`08_K2_edit_*`)和 K3f 出图可抢占的数,lead 从原始文件复核后贴 #1 / #6;ANE VAE 第 1 步出数按 #18 判法(VAE < 5% 就写负结果)。
2. demo v3:K1f 冒烟过 → 正式 take 两臂 → DBf 合成 → K3f 核成片 → 贴 #1。
3. K4f (b) 整步流水的 A B B A 出数后复核;(a) 按止损线判。K5f 的 F 跑法 P1(每段 70 步)出来后替换 #6 那行 P1 数。

## 5. 坑
- **计时期间不要跑吃 CPU 的活**(agg / ffmpeg / 批量抽帧):阶梯第 1 组的 F 因此慢 8–11%;计时项在跑时(`tail -1 queue/QUEUE.log` 是 START 07_ / 08_ kind=t)只做小规模试渲。
- 时间标签用 `date`,不要照抄观察员消息里的时刻(本班有三帖抄成 10:5x 后改正)。
- gh 偶发 502 / GraphQL 错误:先 `gh issue view` 查是否已贴再重发;带括号 / 反引号的长正文用 `--body-file`。
- 给 worker 发消息:文字和 Enter 分开,`-t "=NAME:"`;输入框里的灰色建议文字不是真输入。K2f 也会通过跨会话消息找 lead,回它用 SendMessage。
- dpsk 单轮可能跑 4 h 不出活(DBe),渲染这类活直接给 Opus。
- 写给 worker 的数自己先算一遍(本班给 K4f 发错过一个"24 ms/步",已更正)。
