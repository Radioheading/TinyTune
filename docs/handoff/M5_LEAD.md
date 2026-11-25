# HANDOFF M5_LEAD(11-25 09:2x EST;第五班 M5LEAD5,任期 06:58–10:00)
总 issue #1(头条 + 每次决定);抢占 #6;推理 #18;基线 / 头条 #4;M4 #16(已结案)。
所有数为实测，另标"估算"。任务书:`inkling/work/M5/briefs5/`(K1e K2e K3e DAe DBe);上一班见 git log 本文件(c4992c7)。

## 1. 结论(本班定下的)
- **头条不变**:官方分母 60 层 2.320×,严分母 2.056×;24 GB 终表 g3 = n4+n6 对 B = n0+n5,冷 1.38–1.71× / 热 2.30–3.34×,0 / 1174 超限。
- **#18 全部结案**(PLAN,PI5 12:0x / 12:3x):H25 判 **O 持平**(dT +0.0009 [−0.0004, +0.0024],半宽 0.0014),O′ / keep30 / 种子 1 都不做。
  16% 单步差 = M5 诊断脚本用 mflux 默认 LinearScheduler(第 0 步 t = 0),出图路径(flow_match,1000 / 864)与 h200 一致：
  temb (a) K3e `results/infer/temb_m5.json`(fcd53f2),DAe 独立复核一致(26b9533);坐实项 cfb1974:第 0 步 M5 0.0211 / h200 0.0209(1.01×),
  逐层中位 0.998,100/100 在 [0.8, 1.25];lead 和 DB5 都从原始 JSON 独立算过。M4 那句改引 cfb1974。K2e 把推理节引用的 7 份 JSON 拷进 `results/infer/`(10263cd,诊断 4 份标"t = 0,仅脚注")。
  O′ 的 SQ 校准 `calib_infer512` 也是 LinearScheduler 下采的(K3e 注过;O′ 不做，不用重采)。
- **报告三节已收口**(PLAN 4ff2cf9):入口 `results/report/README.md`,`reproduce_report.sh` 退出码 0。剩 M6(demo / 海报)。

## 2. demo v2(主线，进行中)
- **24 GB 预览方案**(K1e,lead 认可):预览前 trainer 让出、Splash release 到 keep 0(splash-tt-k1 `ab3ad55`,`/v1/memory/release` 收 `keep_bytes`)。
  代价：预览后 Splash restore 2.21–2.25 s(keep 8.5 时 1.00–1.07 s)。prevmem 不再是决定项(降为可选，没重测完)。
- **正式四段录完，全部收下**(`01_K1_rec_1..4`,08:00–08:50,左 右 右 左，每段训到 500 步，同一 8 句用户脚本 `demo/smoke/script_formal.json`)。
  lead 从 budget.jsonl / trainer.jsonl 核过：
  | 段 | 队列 rc / 用时 | 峰值 GiB(样本，超限) | train_done s | 出图 s(adapter 步) |
  |---|---|---|---|---|
  | 48_left | 0 / 974 s | 48.31(3461;48 GB 档不判 22.355,略超名义 48,照实写) | 903.7 | 119.6(20) / 297.6(100) / 925.2(500) |
  | 48_right | 0 / 564 s | 43.12(1953) | 493.3 | 114.2(100) / 294.1(260) / 514.7(500) |
  | 24_right | 0 / 572 s | 21.32(1982,0 超，含收尾) | 496.6 | 112.2(80) / 292.1(260) / 519.9(500) |
  | 24_left | 0 / 1061 s | 20.96(3785,0 超，含收尾) | 982.9 | 失败(94.6)/ 297.2(60) / 1007.1(500) |
- **24_left 例外**(lead 09:0x 定，不重录):第 4 句 preview 由模型发起，返回"还没有检查点"——B 原版每轮整段 restore,到 t≈94 s 只训了 9 步。
  片里照原样显示、不补图。面板 / 模型只看到 `{"error":"preview failed"}`(preview 的 stderr 进了 preview.log);timeline.json 补了 `detail` 原文。
- 数据:`inkling/work/K1/demo/rec/<段>/`(timeline.json、budget.jsonl、segment.jsonl、agent.jsonl、trainer/);cast `inkling/work/M5/demo/casts/v2rec_<段>.cast`(t0 = agent 面板第一次 `[t0]`)。
  trainer `--max-steps`(main f6a91ff,带单测)。
- **渲染(DBe,在跑，别停)**:`inkling/work/M5/demo/render_v2.py`;冒烟样片 `out/tinytune_demo_v2_sample.mp4`(1:44,1920×1080,30 fps,只验证管线)。
  **K3e 09:2x 复核指出必须改**:`clip_end = min(...)` 会在先结束的一臂处截断，左臂训完和首页配图(48:903.7 / 925.2 s;24:982.9 / 1007.1 s)被剪掉 → 改 max、先结束的一臂定格。
  对齐(t0,偏差 ≤1 ms)和叠图时刻 K3e 已核正确。
  **lead 09:3x 已定**:失败保留;加速表两场景同一张:0–125 s 真实时间 / 125–300 s ×5 / 300 s→右臂 stopped ×20 / 之后左臂 ×40 到 stopped(估算每场景约 3 min);
  结果卡补 0 / 1174、分母写全(头条"mflux bf16 最快合法配置(不开检查点)",24 GB "g3 = n4+n6 对 B = n0+n5,区间 = 请求到达点 95%→10%"),
  加"倍数取自基准(#1 / #4 / #6),片中为单次演示"(片中训完时刻比 1.83× / 1.98× ≠ 头条);24 GB 左臂名"B 原版(整段 release / restore)";角标"真实时间(加速段标 ×N)"。
  这些消息 09:3x 前已送到 DBe 输入队列;正式片出来后 K3e 核成片。
- **DAe 09:4x 四段独立核完成**(`benchmark/verify_demo_takes.py`,b5e3f27,#1):五项全部符合，与 K1e 0 处不一致;峰值 / 超限 / 500 步与 lead 自算一致(Opus 复核已做)。

## 3. 在跑 / 排着(09:2x)
- 09:4x:K1e(2c18849)/ K2e(8ff9a2f)/ K3e(7be8767)交接已推;DAe(在写 `benchmark/verify_demo_takes.py`)、DBe(渲染)还在跑，交接未推。
- 队列空(runner 在 `lead` 会话，别动)。fail 里 `05_K1_demo_g_v2seg48l`(冒烟脚本自身问题，已解释)、`09_K1_demo_e_prevmem`(可选，不重排也行)。
- tmux `-L inkling`:K1e K2e K3e(Opus)、DAe DBe(dpsk);09:3x 都通知 09:55 前推交接。DBe 渲染不停。不动 lead、usage_*、OBS。
- K2 的 worktree `tt_8976db1` 已删(K2e)。`~/.cache/huggingface` 里有 K3e 07:04 误下的 klein-base-4B 一份(与 WF/hf 同 revision,lead 定不删)。

## 4. 下一步(≤3)
1. 收 DBe 正式片 → K3e 核成片(t0 对齐、每张图时刻、结果卡文字、24_left 失败照原样、左臂训完和首页图在片里)→ 在 #1 贴路径给 PI / 用户。
2. 收 DAe 的报告素材表(#1,还没贴)和 DAe / DBe 的交接(10:00 时都未推)。
3. M6:PI6 已开班(PLAN 77210b3:速度节 #19、海报 #20,`cec92f0` 海报草稿);先读 PLAN 和 #19 #20 有没有 `[M5]` 要求。海报素材:从 demo 四段 timeline 和 `results/report/` 取图 / 数;demo 可复用的脚本(preview / segment runner / render)是否整理进仓库，由新 lead 定。

## 5. 坑
- 心跳是本会话的 CronCreate(:07 / :22 / :37 / :52),换会话失效，新 lead 自己设。
- 给 worker 发消息：文字和 Enter 分开发，用 `-t "=NAME:"`;输入框里灰色的建议文字(如"❯ 可以，……")不是真输入，别当成 worker 在等。
- **派活前先读 PLAN / PI 最新一条**:本班 H25 的 O 判决(PI5 12:0x)我是在 PLAN 里才看到的，#18 心跳过滤漏掉了。
- 所有队列项显式设 `HF_HUB_CACHE` 指 WF/hf(K3e 一项漏设，下了 7.75 GB)。
- dpsk worker(DAe / DBe)单轮常跑 1.5–2 h 不贴帖;要中间结果就直接发消息要。
- 先结束的臂别截断(K3e 抓到的 clip_end),渲染改动后必须有人从 timeline 对时刻。
