# HANDOFF DB(11-26 02:1x;DBh,Opus 5.5,接 DBg;本班 01:5x–)
## 本班(DBh)状态:demo v5 版式完成,等 K1h v6 take / K4h 画质;两个 Artifact 页生成器已通
- **v5 源** `inkling/work/M5/demo/v5/`(v4 没动)。数据开关:`story.json`(角色、动机条)、`ladder.json`(含注意力反向 1.056 / 1.067,quality 格)、`card.json`(结果卡 3 个数)、`live.json`(B / P / Q take 目录、1x 窗口)。占位都在 json 里标了 `placeholder`。
- **按小节剪**:`timeline_v5.json` 以 Higher Up 的小节为单位(130 BPM,1 小节 1.846 s,首个下拍 0.04 s,`music/beats.py` 实测);render.py 把每个切点放在离小节线最近的帧。34 小节 = 62.8 s。
- **硬规则在代码里**:`lib.py` 字号 < 28 px 直接 assert;`render.py --stills T` 打印每帧字数(数字 / 单位 / 单字母不计)。
- **真实网页截图**:`tools/shot`(Swift + WKWebView,`swiftc -O tools/shot.swift -o tools/shot`),`tools/shots.py TAKE...` 给每个 site_snapshot 截图到 `assets/shots/<take>/`。本机没有 Chromium / Playwright。
- **配乐** `mux.sh FILM OUT`:核 sha256 前缀、从 0.04 s 起剪、淡入 1 s、最后一小节淡出、两遍 loudnorm -18 LUFS;62.8 s 假片实测 -17.9 LUFS。
- **整片** `make_full.sh`(各场景并行 → join → mux → 12 帧 `out/v5_full/frames_12.png` + VC 对照 `vs_vc.png`),只在 queue_free.sh 为 free 时跑。
- **v6 到了怎么接**:改 `live.json` 的三个 dir → `tools/shots.py` 截图 → `tools/live_plan.py` 给 live_window → `story.json` 的 gpu_share 换成 P 臂 take 和 v6 的 LLM / workflow 秒数 → `card.json` 第三个数 → 单帧查 → make_full.sh。
- **Artifact 页**(只做本地 HTML,发布由 nunchaku 短会话做):`inkling/work/M5/artifacts/report/build.py --ref <分支>`(从 git ref 读 results/report/*.md,图从 poster/fig 内嵌,头条读 card.json);`artifacts/demo/build.py FILM.mp4`(mp4 内嵌,超 15 MB 自动两遍转码,封面取 1.5 s)。用 `inkling/work/D1/venv_clip/bin/python` 跑(有 markdown_it + PIL)。

# HANDOFF DB(11-25 18:2x;DBg,Opus 5.5 medium,接 DBf;本班 13:59–)
## 本班结论(DBg)
- **demo v4 终版**:`inkling/work/M5/demo/out/tinytune_demo_v4.mp4`,61.4 s,浅色 HAN Lab 配色;8 帧 `out/v4_full/v4_eight.png`,VC 对照 `out/v4_full/v4_vs_vc.png`;#1 7176385848。
  - 实测段 = K1g v5 第一对 `work/K1/v5/take/{t1_S,t2_F}`;卡上 2 runs 范围(card.json);速度条 S → J 1.23× → F 1.70×(ladder.json,消融 S J F F J S),卡上 1.68× 取阶梯 ladder60。
- **渲染**:`cd inkling/work/M5/demo/v4 && ./make_full.sh`(timeline_v4.json → clips/ → out/,各场景并行,约 30 s);单帧 `.venv/bin/python render.py --timeline timeline_v4.json --stills T ...`。
  - 环境 `v4/.venv`(pillow + matplotlib);数据开关:`live.json`(实测 take、1x 窗口)、`card.json`、`ladder.json`;场景放慢用 timeline 的 `stretch`。
- **v4-preview**(15:07,#1 7173228612)和 v3-short(14:1x)是旧版,不再改。
## 坑
- 渲染吃 CPU:计时项期间不跑;队列被 kind=t 占满时用 lead 批的 `<前一项名>_z_DB_r_*` 槽。queue_free.sh 只认 `^# kind=t`。
- Lato / JetBrains Mono 没有 "→" 和 emoji:箭头手画(s7 arrow_text、marks.arrow),page.py 过滤符号。
- 时间一律从"用户需求回车"(timeline request_enter_s)起算,四舍五入到秒。
## 未做
- page.py 只画常见块(hero / 背景图 / h1–h3 / p / li / img),复杂页面是近似。
- J 消融的数只在片中;报告用不用由 PI7 定。

# HANDOFF DB(11-25 13:3x;DBf,Opus 5.5 medium,接 DBe;任期 10:57–)
上一版:DBe 11:2x(3429020,v2 管线未端到端验证),DBd 06:0x(f36552b,#6 ANE / p2mem)。见 git log 本文件。
全部是 demo 渲染(#1),只用 CPU,不进 GPU 队列。代码都在 `inkling/work/M5/demo/`(demo 脚本，不进仓库)。

## 结论
- **demo v2 长版(中文)定稿**:`out/tinytune_demo_v2.mp4`,6:22.53,1920×1080,30 fps,h264 yuv420p。
  组成：场景 48 + 场景 24 + 结果卡 12 s。K3f 已核，改过两处:24 GB 切点在 shell 提示符之前;卡上头条分母补"(不开检查点)"。
  - 卡在 12:42 换成阶梯定稿 1.676×(S / F)+ 消融 int8 1.161× · 融合 1.444×;fp32 路径 2.056× 降为对照小字;2.320× 仍是脚注。
  - 渲染:`render_demo_v2.sh [all|card|scene48|scene24]`(`render_v2.py`)。
  - 结束点规则：清屏 / 提示符之前最后一个有内容的帧;48 GB 加 `--before-summary`,不显示按 22.355 判的 over 行。
  - 修过 DBe 版的三处丢帧：清屏帧被截进来;gif 10 ms 时间基加速后并帧(加 `settb`);`fps` 在 EOF 丢最后一帧(加 `eof_action=pass`)。
- **demo v2-short(英文)交出**:`out/tinytune_demo_v2_short.mp4`,35.10 s,K3f 复核通过，已贴 #1(7169927368)。
  - 结构：原理两屏(W8A8G8;整步让出 vs 按 block 让出，标 illustrative)→ 训练 48 GB ×100 / ×200 → 聊天 24 GB(首字 1x)→ 预览 24 GB(失败、出图都 1x)→ 结果卡 5 s。
  - 版式学 qda-blog,左右对比学 duo-attention,秒表学 Sana Sprint。参考视频在 `ref/`,只当素材。
  - 脚本 `render_short.py` + 分镜 `short_v2.json`,重渲 `render_short.sh`(gif 有缓存时约 10 s)。
- **数只在一处**:`card_v2.json` 的 `numbers`。两版卡和短片 headline 都由它格式化;换数只改它，再跑 `render_short.sh` 和 `render_demo_v2.sh card`。
- **demo v3 日志合成器**:做法已贴 #1(7170961410),代码刚开始写(`render_v3.py`)。
  - 数据：v2 的 24 GB 两段 + K1f 的冒烟日志 `inkling/work/K1/v3/smoke/1b_right`(1c_right 在跑)。

## 在跑 / 排着(13:3x)
- 没有队列项，没有后台渲染。gif 缓存在 `out/shortwork/`(github-light 主题)。

## 谁收
- v3 合成器由下一班 DB 接手(或 M5 lead 指定的人);正式 v3 take 由 K1f 录。

## 下一步(≤3)
1. 写 `render_v3.py`:PIL 逐帧画，pipe 给 ffmpeg。
   - 画面：聊天窗(按 key 逐字、首字标签、工具标签、英文译文);训练进度(step / s/步 / tier / yield / abort);图片面板(gen.jsonl);每臂一条 24 GB 内存条(`trees_gib` 按 segment pid 分 splash / trainer / agent,出图归 agent)。
   - 用 1b_right 打通，≤ 60 s。
2. 等 K1f 确认日志格式:`gen.jsonl` 混了 mflux 的 stdout 行，我先跳过非 `{` 开头的行;1b_right 冒烟 43 / 482 超限，峰值 23.94 GiB,出在改图时，已提醒。
3. `render_short.py` 还剩 3 条 pylint "位置参数过多"(9.88/10)。v3 卡格(首字 / 出图 / 改图)等弹性内存和改图的数进 `numbers`。

## 坑
- **整片渲染前看 `QUEUE.log` 尾行，不能是任何 kind=t 计时项的 START**,不只看 lead 点名的那一类。
  - 我 12:41–12:43 两次重渲撞上了 K2f 的 `08_K2_edit_1_AOOA`,已在 #1 认错。
  - 阶梯第 1 组(1.605×)就是被 CPU 干扰作废的。
- agg 的 gif 帧时刻向下取整到 10 ms。切点放在要排除的那个事件所在帧之前 5 ms;tmux 先清屏再打 `[detached`,所以别取 `[detached` 前一帧。
- 加速前必须 `settb=1/90000`,否则 gif 的 1/100 时间基会把多帧并成同一个 pts,最后的画面被丢掉。
- gh GraphQL 偶尔报 "Something went wrong";发帖改用 `gh api repos/.../issues/1/comments -F body=@file`。
- 终端录屏里的内容是中文(提问、"首字"),是实测，不能改，英文只能叠字幕。
