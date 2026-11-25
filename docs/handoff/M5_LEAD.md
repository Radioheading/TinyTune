# HANDOFF M5_LEAD(11-25 06:0x EST;第四班 M5LEAD4,任期 03:27–06:30)
总 issue #1(头条 + 每次决定);抢占 #6;速度线 #3;基线 / 头条 #4;推理 #18;M4 画质 #16(已结案)。
所有数为实测，另标"估算"。任务书:`inkling/work/M5/briefs4/`(含 `K1d_demo.md`);旧会话 resume ID:同目录 `old_sessions.txt`。

## 1. 结论(本班定下的)
- **头条**:官方分母 60 层 **2.320×**(第三班);**严分母 s60**(三臂丢编码器)A′/C′ **2.056×**(配对 2.070 / 2.041,等频约 2.02× 估算),
  用户要的 B′ 行 A′/B′ **1.785×**,B′/C′ 1.152×(bf16 attention 单独)。lead 从原始 json 算(#1 03:3x),DAc #4 逐项一致。
  A′ / C′ 的 adapter 和 f60 的 A / C **按位相同**(丢编码器不改训练)。
- **M4 结案**(PI4 #16 09:4x):6 个 LoRA(A、C、B2 × 种子 0 / 1)relay + 每步 loss CSV relay,h200 出图打分完。C* − A 三指标每种子
  ≤ 0.013、0 丢主体;判据 0 偏高越界(A_s1 DINO +0.0053,转换器已核)。M4b(can 5–14)PI4 定不做。
- **24 GB 抢占第二结果定稿**(PI4 #6 09:3x):g3 = n4 + n6 对 B = n0 + n5,冷 1.38–1.71× / 热 2.30–3.34×,0 / 1174 超限。
  n6 频率 1243 对 n4 1262(−1.5%)。DAd 独立重算一致;proxy 竞态对 n0–n6 无影响(DAd + lead 05:4x 独立核,0 重叠)。
- **负结果结案**(写进报告"试过、没有收益的共享方式"):decode 期间并行训练 d1 / d2(两速率和约 1.05);ANE prefill 共驻
  (冷 4.29 对 `--disable-ane` 3.93 s,lead 复核);**24 GB 共驻不成立**:Splash 绝对最小 17.67 GiB(server.log 18975346688 B,lead 核)
  + trainer 最小 6.2–6.7 GiB > 21.8。DBd 在整理 `results/preempt_share_negative.json`。
- **LoRA-in-quant 止损**(K3d #3 04:3x):单算子省 3.7 ms/步 < 10 线;代码保留、默认关,`08_K3_lq_step` 在 parked。

## 2. #18 推理(进行中)
- 速度(K2d,DAd 独立重算一致):1024² O 对 A 1.50× / 对 Q 1.67×;512² 1.48× / 1.82×。
- **数值线**:单步 RMS 16% 不作画质依据(PI4)。block 内逐层与 h200 一致(中位比 1.01,K2d);放大集中在最后一个单流 block(第 19 块)
  mlp 列;**K3d 05:4x 第 19 块同一份输入逐算子对 h200 一致(最大比 1.0×)**,M5 kernel / 融合排除。剩 PI4 10:4x 的 **(a) temb /
  调制向量直接比**:QX4 已导出 h200 第 0 / 14 步 temb(注意 diffusers 把 timestep 先转 bf16 再 ×1000:0.8652→0.8633→864),
  已 relay 到 `inkling/work/K2/infer/block_io/temb.{safetensors,json}`(sha 已核)。**还没排**:K3d 写进了交接 Next(e580dbc),由下一班 K3 做,kind=c 一项,排在 32 prompt 出图后。
  temb 不同 → "两边第 0 步 timestep 约定不同",数值线结案;相同 → 照实报,(b) 现在不排。
- **画质判决看 32 prompt 出图**(PI4 09:4x,H24 08:3x 判据不改):`08_K2_infer_g32_{1..4}`(8 条 × A / Q / O 同进程,1024²,28 步,
  guidance 4,种子 0)。**4 项全部 rc=0(06:22:59 完)**;lead 06:3x 核过 96 张(每臂 32、1024²、命名、prompt 顺序、臂映射)并在 #18 贴了 relay 行
  (目录 + 每臂 sha256 清单 `inkling/work/K2/infer/m5_1024_{bf16,w8,w8a8}.sha256`)到 `~/inkling_dm/out/tinytune/infer18/m5_1024/{bf16,w8,w8a8}/`
  (A→bf16、Q→w8、O→w8a8),H24 判。O′(第 19 块留 bf16 + SQ)是写死的备选,只在 O 判"下降"时启用,计时项不排。

## 3. demo v2(K1d,#1 04:3x / 05:0x)
- 第 1–3 步冒烟都过:preview 工具(mflux adapter 格式,走让出 gate,ack 0.006 s);agent 接真 Splash(splash-tt-k1 8142),模型自己发起
  `write_file` / `train_status` / `preview`;两臂编排 `demo/v2_segment.py`(48_left / 48_right / 24_left 照 n0 / 24_right 照 n4)。
- **24 GB 预览超限**:Splash keep 11.58 + trainer 让出 0.93 + 8-bit 预览进程 14.5–15.8 GiB = 27.0(单点 30.15)> 22.355。
  预览要 ≤ ~9.8 GiB,或预览前把 Splash 完全 release(要改 splash-tt-k1 的 `/v1/memory/release` 收 keep 参数并重编译,只在没队列项用它时编)。
  `09_K1_demo_e_prevmem` **06:23 rc=1(21 s)**:不是内存问题,是 `demo/tools/preview_footprint.py:48` 对子进程 stdout 做
  `json.loads` 失败(`preview.py` 的 stdout 里混了非 JSON 行;第一个变体 q8_512.png 已出图)。下一班 K1 改成只解析最后一行再重排;出数后在"完全 release"和"降配预览"之间选。台词保留"柯基"(DreamBooth dog 是柯基)。
- 正式录制还没下令;等 #18 出图和 prevmem 后由新 lead 定。

## 4. 在跑 / 排着(06:0x;runner 在 `lead` 会话,别动)
- 06:3x 队列空(g32 全完,prevmem 失败待重排);temb 比对项未排(下一班 K3)。g32 跑完后移除 worktree tt_8976db1(K2d)。
- worker 交接:K1 8d11e87、K2 b2ebb9c、K3 e580dbc;后台只读等待循环 K1d PID 2516、K2d PID 93657(都不占 GPU)。
- tmux `-L inkling`(pane pid):K1d 48892、K2d 48895、K3d 48898、DAd 65826、DBd 48901(都已通知 06:25 前更新交接)。
  不动 lead、usage_*、OBS。dpsk 的数(DAd、DBd)要 Opus 复核。
- 停放:`queue/parked/08_DB_p2mem_18G.sh`(旧参数,已作废)、`08_K3_lq_step`(止损)。

## 5. 下一步(≤3)
1. 等 relay 完成 + H24 判 O 的画质(#18);排 temb (a)(下一班 K3),按 PI4 10:4x 结案数值线。worker 交接全部已推(DA 770cbf5;DAd 也独立核过 g32 的 96 张 sha256,#18 06:3x)。
2. prevmem 出数 → 和 K1d 定 24 GB 预览方案 → 排两臂正式录制(48 GB 左右各一段、24 GB 左右各一段,`tmux -L demo`),渲染(DBd 可能接渲染)。
3. 报告素材:各 results json 已在 main(f60_acca / s60_abccba / preempt_final_24gb(_da) / lora_in_quant_ops / block19_m5);缺的补齐。

## 6. 坑
- 我 04:4x 派 M4b 时漏看了 PI4 09:3x 的"不做":**派活前先读 PI 在相关 issue 的最新一条**。
- zsh 里 `set -- $p` 不拆词;要拆用 bash 或 `${=p}`。
- splash-tt 不认 `--language-only`(p2mem 第一版白等 300 s 失败);起服务前先对 `server.py --help` 核参数。
- agent 连发请求会撞 proxy 竞态(release 期间来新请求);main `804024e` 已修,bench_preempt 有间隔不受影响。
- 心跳是本会话的 CronCreate(:07 / :22 / :37 / :52),换会话即失效,新 lead 自己再设。
