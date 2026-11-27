# HANDOFF DB(11-27 14:5x;DBn,Opus 5.5,接 DBm;demo v6 按用户 14:2x 重排，已定稿)

## 结论
- **demo v6 定稿**(观察员 14:5x #1 7226914805 审过，交用户;三处小修后观察员定稿)。成片 `inkling/work/M5/demo/out/tinytune_demo_v6.mp4`,53.5 s(29 小节),-17.9 LUFS(LRA 8.4 LU),1920×1080 30 fps。12 帧 `v6/out/v6_full/frames_12.png`、QDA 并排 `vs_qda.png`(10 对)、三处小修抽帧 `fixes_1450.png`。帖：重排 #1 7226679487,小修 #1 7226939165。
- **备份**:03:50 版 `out/tinytune_demo_v6_0350.mp4`(`v6/` 下改到的文件 `*.bak_0350`:card.json、timeline_v6.json、style.json、lib.py、render.py、make_full.sh、contact.py、scenes/*.py、tools/vs_qda.py;旧帧 `v6/out/v6_full/{frames_12,vs_qda}_0350.png`);14:35 重排版 `out/tinytune_demo_v6_1435.mp4`(`scenes/{s2_race,s3_int8}.py.bak_1435`)。回 03:50 版：把 `*.bak_0350` 拷回原名再跑 `./make_full.sh`。

## 14:35 重排(用户 14:2x:"demo 有点割裂;侧重 LoRA training speed illustration,preemption 不用放那么久;开头聊天换成订机票这类问题";brief `inkling/work/M5/briefs13/DBn.md`)
- 一条主线：训练快 → 显存小 → LLM 照样快 → 效果。`timeline_v6.json`:s1_open 3 / s2_race 14 / s3_int8 2 / s4_kernels 2 / s5_yield 2 / s7_lora 4 / s8_end 2 小节。s1_title、s2_hook、s2b_novel、s6_live 不再进片(文件留着)。
- **s1_open**(新):TinyTune + "Train a LoRA *efficiently in the background.* / Keep using your *local LLM.*" + 聊天窗 "Is my flight tomorrow on time?" / "Checking your booking now…" + "LoRA training" 进度条。**示意**,`card.json` `setting.source` 注明;没找到带这句的海报源文件，用的是 brief 原句。
- **s2_race**(新，全片最长 25.9 s):左 mflux BF16、右 TinyTune,e1 实测回放 ×20(`card.json` `race`):时钟 = setup + 累加 `step_times_s`(`e1/out/20_M5L_e1_1_S_s0.json`、`20_M5L_e1_3_FO_s0.json`),各停在 `total_s` 433.6 / 242.6 s(显示一位小数);GPU memory 19.9 / 13.2 GB(`peak_metal_bytes`)。训完各出一张图，结尾数字卡 1.79× faster / 34% less GPU memory(433.607 / 242.551 = 1.788;1 − 13.197/19.927 = 33.8%)。**图不是 e1 计时 run 的**(e1 是 dog512、没存 LoRA):用 K4h clock seed 3 同配方的 LoRA,`K4h/gen/clock/S_s3/p02_s0.png` vs `O_s3/p02_s0.png`("a sks clock on the beach",gen seed 0),source 里写明。
- 三招各 2 小节:int8 图动画压缩、**不放数字卡**;kernels 不变(图标题删 "time" 守 15 词);抢占屏卡改为 **129 ms first token / 2.1× faster than per-step preemption**(`yield.film_1127`:e3 ours ttft_hot 0.1289 s,step 0.2731 s → 2.12×)。片里不再有 3.2× decode 和 24 ms。s7 去掉缩略图旁的主体名(守 15 词)。
- `scenes/common.py`:`STAT_SPECS` = race / kernels / yield.film_1127(数字卡宽取三者最宽)。
- **配乐**:`style.json` music_offset_s 0.04 → 9.2708(曲子第 5 小节进，1 s 淡入):drop 落在赛跑开场(片中 5.54 s),间奏落在切到 kernels(35.08 s),下一段 build 落在署名(49.85 s);混音后逐小节 RMS 核过。
- 每屏字数:14 / 赛跑 12–13(结束 15)/ 9 / 15 / 14 / 14 / 13;最小字号 28 px。

## 14:51 三处小修(观察员 14:5x #1 7226914805)
1. 赛跑段训完前不再是空灰框，改成浅灰 "training…"(40 px),训完淡出、图淡入。
2. 中间列标签 step / GPU memory / same prompt 36 px 灰 → 46 px 深色粗体(`LABEL_PX`),计时图标放大。
3. int8 屏 forward → backward 先淡出(x / y、"forward"、箭头)再淡入(dX / dY、"backward"),各 0.3 s,不再叠字;方框常驻(`node_names` 与 `nodes` 拆开)。

## 重渲
`cd inkling/work/M5/demo/v6 && SCENES="<屏>" ./make_full.sh`(queue_free.sh 为 free 时，整片约 20 s),再 `.venv/bin/python tools/vs_qda.py ../out/tinytune_demo_v6.mp4 out/v6_full/vs_qda.png`。12 帧时刻 2.5 4.8 7.5 12.5 18.6 24 29.5 33.5 37 40.5 46.5 52。
- `artifacts/demo/build.py` 读的 int8 / kernels / yield 的 big / label / small 都还在 card.json(原值未删),能跑;但 demo 页的说法和新片不一致(片里抢占用 129 ms / 2.1×),重建前先对齐。Artifact 页没重建、没发布。

# HANDOFF DB(11-27 03:3x;DBm,Opus 5.5,接 DBl;demo v6 按观察员 03:0x 改五处，学 QDA demo)

## 第二轮(03:2x–03:3x,观察员 03:3x #1 7213461944 + lead 改的第 2、4、5 处，brief `inkling/work/M5/briefs12/DBm_r2.md`)
- **整片已重渲**:`out/tinytune_demo_v6.mp4`,59.07 s,-17.9 LUFS(03:28)。12 帧 / VC 对照 / `vs_qda.png`(10 对)在 `v6/out/v6_full/`;和 03:07 版的前后对比 `before_after_DBm2.png`。**等观察员审。**
- **03:07 版备份**:`out/tinytune_demo_v6_0307.mp4`;改到的文件存了 `*.bak_0307`(card.json、timeline_v6.json、style.json、lib.py、live.json,以及 scenes/ 下 common、s2_hook、s2b_novel、s3_int8、s4_kernels、s5_yield、s6_live、s7_lora);旧帧 `v6/out/v6_full/{frames_12,vs_vc,vs_qda}_0307.png`。
- 改动:
  1. **开头屏**:4 小节、两拍。前 2 小节是两行标题 + "Local LLM" 聊天窗 + "Background LoRA training · step 142 / 500";第 3 小节线起，聊天窗淡出，三张数字卡依次进来。novelty 缩到 2 小节，鼓点仍在 bar 8(14.77 s)。
  2. 1024² 不改，片中是 30.0 / 20.1 / 62.6。
  3. **kernel 屏**:图标题 "Attention backward time per layer (ms)",后面手画 ↓,40 px;卡内底部 28 px "bars scaled per column";"3.1–3.3× vs PyTorch" 从数字卡挪到图下右侧(`card.json` kernels.chart_note)。页标题改成 "Fused kernels."。
  4. **抢占屏**:开头就有训练块(playhead 从第 4 块起);请求箭头 0.1 s 开始淡入;加 time 轴;request 和 LLM 之间标 "median wait 24 ms"(yield.wait,n = 20,DBm 复算中位 24.1 ms,范围 18–192 ms);图例去掉,"LLM" 写进红块。
  5. **实测屏**:页头右侧 28 px "example request · median over 20 requests: 3.2×"(yield.live_note)。窗上 tok/s 是单次请求按 token 时间算的：第 1 轮最终 22 / 69,第 2 轮 26 / 89(44.5 s 那帧左窗还在出字，显示 27)。两条车道的 "training" 标签去掉了。
  6. **三张数字卡同尺寸**:457 × 164,同一位置(`common.STAT_W` 取三张里最宽的)。文字为 1.79× faster / full system vs mflux BF16;1.5–1.8× / vs MLX attention backward;3.2× faster decode / vs run together。
  7. **LoRA 屏**:Prompt: “a sks [object] on the beach”,下面 28 px "sks = the learned subject";参考缩略图 128 px;图 300 px、列间距 80。
- **每屏字数**:7 / 17(两拍各 17)/ 13 / 15 / **22** / 15 / **17** / **18** / 13。超出 15 的都是 lead / 观察员指定的文字。最小字号 28 px。
- **card.json**:新增 `hook.headline2`、`kernels.chart_note`、`yield.wait`、`yield.live_note`;`kernels.label` 改为空串，比较对象写在 `small`。`artifacts/demo/build.py` 读 big / label / small 仍能跑，但重建时 kernel 那格的 label 会是空的、3.1–3.3× 不会出现，要么在 template 里补，要么让它也读 `chart_note`。
- 重渲:`cd inkling/work/M5/demo/v6 && SCENES="<屏>" ./make_full.sh`,然后 `.venv/bin/python tools/vs_qda.py ../out/tinytune_demo_v6.mp4 out/v6_full/vs_qda.png`。12 帧时刻改成了 2.5 6.5 10 13 18.5 21 27.5 30.2 34.5 44.5 54 58(见 make_full.sh)。

## 本班(DBm)结论
- **demo v6 按观察员 03:0x(#1 7212932276)改了五处，整片已重渲;等观察员用 codex 对着 QDA demo 逐帧审，审过才交用户。**
  - 成片 `inkling/work/M5/demo/out/tinytune_demo_v6.mp4`,59.07 s,-17.9 LUFS(LRA 8.5 LU),1920×1080 30 fps。12 帧 `v6/out/v6_full/frames_12.png`;VC 对照 `vs_vc.png`;**QDA 并排** `vs_qda.png`(9 对，脚本 `v6/tools/vs_qda.py FILM OUT`);前后对比 `before_after_DBm.png`(上 02:40 版，下新版)。
  - QDA 笔记 `v6/QDA_NOTES.md`(字号、边距、每屏元素、转场);QDA 抽帧在 `v6/qda_frames/`。
  - **旧版备份(观察员 02:5x 判过通过的 02:40 版)**:成片 `out/tinytune_demo_v6_0240.mp4`;`v6/` 下改过的文件都有 `*.bak_0240`(card.json、style.json、lib.py、render.py、timeline_v6.json、live.json、make_full.sh、contact.py、scenes/*.py);旧 12 帧 / VC 对照 `v6/out/v6_full/{frames_12,vs_vc}_0240.png`。
- **版式(三招屏、实测屏统一)**:一行页头 = 左边 kicker 胶囊 + 76 px 标题(Lato 700,原 64 px / 900),中线 y = 150;数字卡在同一行右对齐到 x = 1800,大数(80 px)和标题同一基线，说明 36 px、小字 32 px 叠在下面;图放进一张居中白卡(x 120–1800,y 340–985)。淡入 0.4 s / 上移 10 px,淡出 0.3 s 不移动(学 QDA)。常量都在 `scenes/common.py`(`HEAD_MID`、`BODY`、`stat_card`、`fade_in`、`scene_alpha`)。
- 五处:
  1. **s2_hook**:左边聊天窗用 e3 实测一轮(block_yield 臂第 0 问，答案前 11 个 token 到 "logic," 加 "…",按记录时间 1× 回放),下面 "LoRA training · step 142 / 500"(示意，不是测量值);右边一张卡竖排三个数 1.79× faster / 19.9 → 13.2 GB GPU memory / 0.13 s LLM first token。为守 15 词删掉第二行 "Keep using your local LLM."(5 词)。
  2. **三张卡都是"数字 + 说明"**,说明 36 px;"GPU memory" 写明是显存。
  3. **s4 选 A**:列标 "512×512 image" / "1024×1024 image",表格左上角写 "ms per layer"。用 "per layer" 不用 "per transformer block":测的是单次 (1,24,N,128) bf16 attention 反向，不是整个 block。为守 15 词，标题改成 "Fused attention backward."(原 "Fused kernels + our attention backward.");完整轴标题 8 词放不下。没选 B:357 s 是 abl60 J 臂，和 e1 拼一条阶梯不合规。
  4. **数字卡与标题同高、右对齐**,三屏统一(大数基线 = 标题基线)。
  5. 字号整体放大、每屏一张卡、居中;s1 / s2b / s7 也按 QDA 居中排。
- 每屏字数:7 / 15 / 13 / 15 / 15 / 15 / 14(聊天原文另计)/ 13 / 13。最小字号 28 px(只剩 s6 的 "first token"、"+9 s"、步数);改过的部分都 ≥ 30 px。数字都没动。
- **card.json**:`hook` 改了格式(`headline`、`chat`、`bar`、`stats`,去掉 `chips`);int8 / kernels / yield 没变。`artifacts/demo/build.py` 只读后三者，不用改。Artifact 页没重建，没发布。
## 下一步
1. 等观察员审。要改:`cd inkling/work/M5/demo/v6 && SCENES="<屏>" ./make_full.sh`(queue_free.sh 为 free 时，约 17 s),再 `.venv/bin/python tools/vs_qda.py ../out/tinytune_demo_v6.mp4 out/v6_full/vs_qda.png`。
2. 想恢复 "Keep using your local LLM." 的话：把 s2_hook 拉到 4 小节、s2b 缩到 3 → 2 小节(鼓点仍在 bar 8),分两拍出字;或让观察员定删哪几个词。
3. 回到 02:40 版：把 `*.bak_0240` 拷回原名，再跑 `./make_full.sh`。

# HANDOFF DB(11-27 02:4x;DBl,Opus 5.5,接 DBk;demo v6 改四处)
## 本班(DBl)结论
- **demo v6 按观察员 02:4x(#1 7212609484)改了四处，已重渲。交付帖 #1 7212717876;等观察员看 12 帧，看过之前不交给用户。**
  - 成片 `inkling/work/M5/demo/out/tinytune_demo_v6.mp4`,59.07 s,-17.9 LUFS。12 帧 `v6/out/v6_full/frames_12.png`,VC 对照在同目录的 `vs_vc.png`。前后对比 `v6/out/v6_full/before_after_DBl.png`,上行是 23:54 版，下行是新版。
  - **旧版备份**:成片 `out/tinytune_demo_v6_2354.mp4`;改过的文件都留了 `*.bak_2354`,包括 `v6/{card.json,timeline_v6.json,style.json,lib.py}` 和 `v6/scenes/{s2_hook,s3_int8,s4_kernels,s5_yield,s7_lora,s8_end,common}.py`;旧的 12 帧和 VC 对照是 `v6/out/v6_full/*_2354.png`。
- 四处改动:
  1. **s2_hook**:第一行改成 "Train a LoRA *efficiently in the background.*"。窗口下面加了三张小卡:1.79× faster / 19.9 → 13.2 GB / LLM first token 0.13 s。数字和出处在 `card.json` 新增的 `hook.chips` 和 `hook.source`。为了守住 15 词，删掉了窗口里的 "LoRA training" 标签。
  2. **stat_card**(`scenes/common.py`):大字和右边的文字块(标签在上、小字在下)按大写字母区间垂直居中。卡宽按内容计算，大字 76 px。新加了 `number_block` 和 `cap_mid` 两个函数，hook 的小卡也用 cap_mid 对齐。
  3. **三屏卡片统一放在右上角**:右边缘 x = 1824,y = 30–150,常量是 `STAT_*`。s3、s4、s5 删掉了各自的 `CARD` 常量，`stat_card(g, big, label, detail)` 不再接收 box 参数。
  4. **s7_lora**:网格本身水平居中(`X0 = (1920 - (3*SIDE + 2*GAP)) // 2`),行标签放在网格左侧外面。
- 每屏字数:7 / 15 / 13 / 15 / 14 / 15 / 14 / 13 / 13。最小字号 28 px。片里其他数字都没动。
- **card.json 格式**:只新增了 `hook` 对象，int8 / kernels / yield 没变，所以 `artifacts/demo/build.py` 不用改。Artifact 页没有重建，也没有发布。
## 下一步
1. 等观察员看 12 帧。如果要改，改完重渲:`cd inkling/work/M5/demo/v6 && SCENES="<改到的屏>" ./make_full.sh`,只在 queue_free.sh 为 free 时跑，约 15 s。
2. 观察员通过后，由 lead 决定是否交用户、是否重建 Artifact demo 页。

# HANDOFF DB(11-26 23:5x;DBk,Opus 5.5,接 DBj;本班 23:0x–)
## 本班(DBk)结论
- **报告正文重写**:`m5-report-1127` `2064fa9`,只改 `results/report/report.md`(#1 7209572485)。按 `docs/writing_style.md` 写成连贯段落;引言 5 段，Figure 1 用 `results/m5_1127/tradeoff.png`;Related Work 一段 5 句。正文 3425 词(含表格和图注)。
  - 两处事实:QQLinear 用观察员 22:5x 的原句;让出 = 丢掉这一步，答完后从头重算同一步，查旗点在前向结束后和反向每个 block 后，前向内部不查。20 次让出 / 8 前向后 / 12 反向后 / 0.22–0.48 s / 中位 0.27 s,从 `e3/take/{4,5}_ours/trainer/trainer.jsonl` 的 `abort` 事件复算过。
  - 阶梯：e1 的 S/F 1.678、F/(F+O) 1.067 和 abl60 的 S/J 1.228、J/F 1.384 分开写，不相乘。没用 559 GB/s 和 ≈1.03(找不到出处)。0.47 s 改成 0.48 s。摘要没写代码链接(仓库是 private)。1024² 仍是 TBD。
  - 已请 DPk 核数(#1 7209574414);**正文文字只由 DB 改**,DPk 只贴"节 / 原句 / 应为 / 出处"。
- **demo v6 int8 屏 = 1.79×**(#1 7210195579):`inkling/work/M5/demo/v6/card.json` 的 int8 格 = `1.79×` / `faster` / `full system vs mflux bf16`,这屏 15 词。"same quality" 放不下(放进去是 17 词),A / B 两种写法请观察员 / lead 定。成片 `demo/out/tinytune_demo_v6.mp4` 59.07 s、-17.9 LUFS;12 帧 `v6/out/v6_full/frames_12.png`;旧版 `out/tinytune_demo_v6_int8_170.mp4`。**观察员还没看，看过之前不交用户**;s5 / s6 用词在 20:3x / 20:5x 改过，也请一起看。
- **demo Artifact 本地页**:`inkling/work/M5/artifacts/demo/build.py` 改成读 v6 card.json 的 int8 / kernels / yield 三个对象(`TILES`),副标题用 `SUBTITLE` 常量。`template.html` 删掉了旧的 workflow 和"resumes"说法，改成丢步重算。输出 `artifacts/demo/demo.html`(5.58 MB),**没有发布**。
## 坑
- 队列项里别以 `ffmpeg -i X | grep` 结尾：没有输出文件时 ffmpeg 返回 1,在 `pipefail` 下整项记成 rc=1。末尾要加 `|| true`。
- 字数统计把图里的标签(frozen base / forward / backward / 图例)都算进去。改卡片之前先跑 `render.py --stills` 数字数。
## 下一步
1. 等观察员看 12 帧，按结论定 int8 屏用 A 还是 B。
2. 按 DPk 的核数帖改 report.md;lead 出 1024² 的数后填 §4.5,并在 Sources 加一行。

# HANDOFF DB(11-26 21:2x;DBj,Opus 5.5,接 DBi;demo v6;任期到 21:50)
## 现状(先看这里)
- **demo v6 成片**:`inkling/work/M5/demo/out/tinytune_demo_v6.mp4`,59.07 s(32 小节),1920×1080 30 fps,4.2 MB,Higher Up -17.9 LUFS;12 帧 `inkling/work/M5/demo/v6/out/v6_full/frames_12.png`、VC 对照 `vs_vc.png`。最后一次渲染 20:5x(#1 7207630073)。
- **观察员 20:3x 逐帧看过 20:1x 版，版式通过**(#1 7207204481);之后只改了 s5 / s6 的用词(20:3x "train + LLM at once",20:5x 按用户 20:4x 统一成 "Run together"),这两版改动观察员还没单独复看。
- **唯一待定:int8 屏 1.70× 还是 1.79×(e1 整套)**,等用户。海报头条用 1.79×、阶梯 int8 级用 1.70×;若片中改 1.79×,建议小字写 "full system vs bf16"(15 词以内)。
- **Artifact 页(demo 页 / 报告页)本班没做**。v5 的生成器在 `inkling/work/M5/artifacts/{demo,report}/build.py`(用法见下面 DBh 节);demo 页 `build.py ../../demo/out/tinytune_demo_v6.mp4` 需先把 `artifacts/demo` 里读 `demo/v5/card.json` 的地方改成 v6 的格式(v6 的 card.json 是 int8 / kernels / yield 三个对象，不再是 tiles 列表)。发布由 nunchaku 短会话做。
- 没有在跑的渲染、没有队列项。

## card.json 各格(改数只改这里)
| 格 | 片中 | 出处 |
|---|---|---|
| int8(s3) | **1.70×** faster training / same quality | S/F 消融 500 步(lead 11-25 17:2x);**待用户定是否换 e1 的 1.79×** |
| kernels(s4) | **1.5–1.8×** faster than MLX / 3.1–3.3× vs PyTorch;条形图 ms 为 A B B A 两次均值(512²:2.10 / 3.71 / 7.02;1024²:20.06 / 30.01 / 62.58) | 观察员 18:1x(#1 7205398794),`14_OBS_attn4_*` |
| yield(s5) | **3.2×** faster decode / vs run together · first token 0.13 s | lead 20:1x(#1 7207029776,`e3/e3_summary.json`):decode 中位 83.5 vs 26.0 tok/s,追问首字中位 0.129 s;用户 20:4x 定说法(观察员 20:5x #1 7207609122)。14× 已弃用(F+O 下只有 2.1×,只进报告 / 海报) |

## 实测段(s6)
- `live.json`:source `data/live_e3.json`(= `inkling/work/M5/e3/live_e3.json` 拷贝，正式 e3,take 1–4,第 1、2 轮);左 `concurrent` 标题 "Run together",右 `block_yield` 标题 "TinyTune";两轮间 5.0 s 处剪掉空闲(车道标 "+9 s"),其余 1×。窗上首字 / tok/s 由 token 时间戳直接算(左 20–27 tok/s,右 69–89 tok/s)。
- 数据格式 `v6/LIVE_FORMAT.md`(#1 7206069226)。

## 时间线与字数
- `timeline_v6.json`:标题 2 / 开头一句 3 / novelty 3 / int8 4 / kernel 4 / 让出 4 / 实测 7 / base vs LoRA 4 / 署名 1 = 32 小节;鼓点 14.8 s 切到第一招。
- 每屏字数(数字 / 单位不算):7 / 12 / 13 / 13 / 14 / 15 / 14(+ 聊天原文另计)/ 13 / 13;字号全部 ≥ 28 px(assert)。

## 重渲命令(只在 `inkling/work/M5/demo/queue_free.sh` 为 free 时;kind=c 在跑也算 free;否则排 `22_DBj_r_<名>.sh` kind=c)
- 单帧:`cd inkling/work/M5/demo/v6 && .venv/bin/python render.py --stills T ...`(打印字数，聊天原文另列 `[+ footage]`);草图 `still_sheet.py OUT T...`。
- 改了某屏:`SCENES=s3_int8 ./make_full.sh`(约 35 s,重渲该屏后拼整片、配乐、出 12 帧 + VC 对照)。全片 `./make_full.sh`。
- 场景名:s1_title s2_hook s2b_novel s3_int8 s4_kernels s5_yield s6_live s7_lora s8_end。

## 下一步
1. 用户定 int8 格 → 改 `card.json` → `SCENES=s3_int8 ./make_full.sh` → 12 帧贴 #1 → 观察员复看(含 s5 / s6 用词改动)→ 给用户。
2. Artifact demo 页按 v6 改生成器后重建(本地 HTML,不发布)。

# HANDOFF DB(11-26 15:1x;DBi 补)
- 观察员 08:5x 四条已改并重渲(#1 7202423972):setting 用 t2_P 终版截图、进度条 6% 且不显示步数;注意力反向那行 "same quality";workflow 图打印两段均值(`live.json` chart_mean_s);首字弹框移到浏览器右上。
- 报告页生成器把 `workload_section.md` 改成了分支上实际的 `workflow_section.md`;现在从 `6afad62` 生成，有 5 节，没有 TBD。
- 待定:setting 页的终版截图里已有 LoRA 首屏图(当时训练刚开始),是否换成中途快照，等观察员定。

# HANDOFF DB(11-26 05:2x;DBi,Opus 5.5,接 DBh)
## 本班(DBi)状态:demo v5 整片已渲，接上 v6 数和观察员 05:1x;等观察员逐帧看、等 K4i 画质格
- 成片 `inkling/work/M5/demo/out/tinytune_demo_v5.mp4`(62.77 s,4.20 MB,-17.9 LUFS);12 帧 `v5/out/v5_full/frames_12.png`、`vs_vc.png`;#1 7195932211。
- 数据开关已换:`card.json`(1.52×;14× 小字 "vs whole-step yield";副标题 "24 GB mode: LLM + training fit (see report).")、`story.json` gpu_share(Q 臂 34%,2 runs,画 t3_Q)、`live.json`(t1_B / t2_P / t3_Q,去掉占位;`final_scan_ranges` [[0,12],[58,63]],跳过相册坏图;字幕 "hero + beach scene by the LoRA")。
- 动机标题按观察员 03:5x 写 "Your LLM idles while you read and reply.",用户还没定。
- `tools/shots.py` 修了：原来没把 `--reveal` / `--scan 40` 传给 shot。
- 剩下:K4i 画质出来后改 `ladder.json` 的 quality 格 → 排 `11_z_DB_r_<名>.sh`(kind=c,`SCENES=s4_fusion ./make_full.sh`)→ 重跑 `artifacts/demo/build.py`。DPh 推了 workload 节以后，重跑 `artifacts/report/build.py --ref origin/m5-final-1126`。
- 坑：队列项里别用 printf 写 `&&`(v5b 就是这样失败的);改数据要在项开跑前改完。

# HANDOFF DB(11-26 04:2x;DBh,Opus 5.5,接 DBg;本班 01:5x–04:4x)
## 结论(先看这里)
- **demo v5 全部场景已写完,数据部分接上了一半;还没有渲过整片。** 源码在 `inkling/work/M5/demo/v5/`(v4 没动)。目前只做过单帧试渲:最新的 12 帧草稿 `v5/stills/draft12.png` 是 02:0x 的,修过观察员意见的 6 帧在 `v5/stills/fix5.png`。
- **两个 Artifact 页的生成器已通,只做本地 HTML、没有发布**。报告页 `inkling/work/M5/artifacts/report/report.html`(1.50 MB,02:0x 从 `m5-final-1126` @ 86eebb5 生成),要等 DPh 改完重建;demo 页只用 v4 片子试过(`artifacts/demo/demo_test_v4.html`,4.48 MB),v5 成片出来后重建。
- **下一班第一件事**:v6 计时 6 段跑完(`queue/done/11_K1_v6_6_B`),且 `queue_free.sh` 显示 free 之后,按下面"接 v6 的步骤"做,然后 `make_full.sh`,把 12 帧和 VC 对照贴 #1。对照表草稿是 `v5/CHECKLIST.md`。

## v5 管线(`inkling/work/M5/demo/v5/`)
- 渲染用 `.venv/bin/python`(链接到 v4 的 venv)。
  - 单帧:`render.py --stills T...`,输出到 `stills/`,同时打印每帧字数。
  - 单场景:`render.py --scenes NAME`。
  - 整片:`./make_full.sh`,流程是各场景并行渲 → `out/silent_v5.mp4` → `mux.sh` 混音 → `../out/tinytune_demo_v5.mp4` → 12 帧 `out/v5_full/frames_12.png` + VC 对照 `vs_vc.png`。**只在 queue_free.sh 为 free 时跑。**
- **时间线按小节**:`timeline_v5.json` 以 Higher Up 的小节为单位(130 BPM,1 小节 = 1.846 s)。`music/beats.py` 测出首个下拍在 0.04 s;渐强 3.7 s,鼓点进入 14.8 s,回落 44.4 s,再起 59.1 s。场景依次是标题 2 / setting 3 / 动机 3 / W8A8G8 5 / 融合 4 / 抢占 5 / 实测 8 / 结果卡 3 / 署名 1,共 34 小节 = 62.8 s。render.py 把每个切点放在离小节线最近的帧。
- **配乐** `mux.sh FILM OUT`:先核 sha256 前缀 a976c314;从 0.04 s 起剪,淡入 1 s,最后一小节淡出;两遍 loudnorm 到 -18 LUFS,结果写进 `*.loudness.txt`。在 62.8 s 假片上实测(1 次)为 -17.9 LUFS,LRA 8.5 LU;成片还没量。
- **硬规则写在代码里**:任何字号 < 28 px 会 assert 失败;`--stills` 打印每帧字数(数字、单位、单字母符号不算)。02:0x–02:2x 单帧的字数:标题 14、setting 14、动机 20–21、W8A8G8 13–18、融合 19–21、抢占 15–21、实测(v5 占位数据)12–19、结果卡 16–20、署名 13。**超过"约 15"的帧还没删到位**,贴对照表时要如实写。
- **网页截图** `tools/shot`(Swift + WKWebView,改过源码要 `swiftc -O tools/shot.swift -o tools/shot`;本机没有 Chromium / Playwright):
  - `--reveal`:把 IntersectionObserver 换成"立即可见"的替身,并把过渡时长设为 0。离屏 WebKit 不跑 CSS 过渡,不这样做的话淡入的段落会是空白。只改截图环境,不改 agent 的文件。
  - `--scan STEP`:视口保持 1280×800,按步长往下滚、每步截一张。不能把视口拉成整页高度,因为站点用了 `min-height: 100vh`。
  - 有超时(等待时间 + 20 s,扫描再加 120 s),路径消失不会卡住。
  - `tools/shots.py TAKE...` 给每个 site_snapshot 截一张,最终网站再扫一遍,输出到 `assets/shots/<take>/{NNN,final}.png` 和 `scan/f_NNN.png`(40 px 一张)。
- 小工具:
  - `tools/live_plan.py`:列两臂的插话,给出 live_window(从最后一个键减 1 s 开始,因为气泡发出后才显示)。
  - `tools/gpu_share.py QTAKE...`:动机页的占比,见下面"占位"。

## 接 v6 的步骤(计时项跑完、free 后再做)
1. `live.json` 已经指向 `work/K1/v6/take/{t1_B,t2_P,t3_Q}`(B P Q Q P B 的第一组),`live_window` = [89.5, 95.5],`race_s` = 9.5。如果 lead 指定用别的组,改这三个 dir,再跑 `tools/live_plan.py`。
2. `.venv/bin/python tools/shots.py <三个 take>`(批量截图,算重活,只在 free 时跑)。
3. 看 P 臂最终网站的扫描帧 `assets/shots/t2_P/scan/`,决定 `live.json` 的 `final_scroll_max`(片尾滚到多深)和 `final_caption`。原因:网站相册引用了 `img/photos/06–08.jpg`,但文件不存在,是坏图;三张场景图里只有 gen_1 是 LoRA 画的,另外两张是训练照片(ref2 的 index.html 和 t2_P 一样,我只读了文件,03:2x #1 7186561730)。滚到相册之前停下;字幕可写 "hero and scene art by the LoRA"。
4. 动机页:`tools/gpu_share.py <Q 的两段 take>` 输出 llm_s / span_s / runs / share_pct,填进 `story.json` 的 `gpu_share`;`timeline` 改成其中一段 Q 的 timeline.json,去掉 `placeholder`。
5. `card.json` 第三格:等 lead 复核 v6 的 workflow 倍数(B / P 均值)后填,去掉 `placeholder`;同一个数也会进 demo 页和报告页的头条(两边都读这个文件)。
6. 单帧检查 40.6–55.4 s(实测段),然后 `make_full.sh`。

## 占位,等哪项数据
| 占位 | 现在 | 等什么 |
|---|---|---|
| 动机页占比 | 31%,v5 冒烟 130 / 426 s,1 次 | Q 臂 2 段均值(按观察员 03:2x 的口径),画面注明 "30 s pauses, scripted" 和次数;措辞 lead / 观察员已同意,最终由用户看片决定 |
| 结果卡第三个数 "?×" | 占位 | lead 复核后的 v6 workflow 倍数。已跑完的两段(各 1 次,实测,未复核):B 700 s,P 462 s,原始文件 `work/K1/v6/take/{t1_B,t2_P}/timeline.json` |
| 融合表注意力反向那行的画质格 | "pending" | K4h 的 Gate 1′(O vs F),结论写进 `ladder.json` 的 `attn_bwd.quality` |
| 实测段 | 已接 v6 第一组,截图还没做 | 截图(第 2 步)、lead 复核数 |
| setting 页网站截图 | `stills/shot_test.png`(v5 的闹钟站) | 换成 `assets/shots/t2_P/final.png`,改 `story.json` 的 `site_shot` |

已从 take 读到的 v6 数(各 1 次,实测,从需求回车起算,未经 lead 复核):
- t1_B:workflow 700 s,网站做完 420 s,LoRA 训完 626 s,LLM 184.7 s,峰值 19.66 GB。
- t2_P:workflow 462 s,网站做完 354 s,LoRA 训完 403 s,LLM 131.2 s,峰值 13.69 GB。
- 第一句插话的首字:B 0.45 s,P 0.25 s。

## 观察员意见完成情况
- 02:2x 五条(#1 7185296605,我的回帖 7185318031):
  1. 注意力反向那行改成增量胶囊 "+1.056× on top",旁边 "1.067× steady",不画累计条,也不乘累计数。已改。
  2. 结果卡 24 GB 副标题提前到 0.7 s 淡入。已改。
  3. 两边插话气泡改成发出后显示整句;v6 两臂的文字已核,逐字相同。已改。
  4. W8A8G8 页 + 号和 y 附近的黑点是流动点的拖尾,现在在路径最后 10% 淡出。已改。
  5. 动机页占比标次数。已改;数字等 Q 臂。
- 03:2x 占比口径(7186407805):代码已按 Q 臂 agent 阶段改好,`gpu_share.py` 另外给出去掉用户停顿后的占比,报告用。数字未填。
- 03:2x 整页截图(7186414020):`--reveal` / `--scan` 已做,try1 整站扫描 `v5/stills/scan_try1d_sheet.png`;片尾滚动的代码已接,回帖 7186516403。

## 两个 Artifact 页(`inkling/work/M5/artifacts/`;只做本地 HTML,发布由 nunchaku 短会话做)
- 两个生成器都用 `inkling/work/D1/venv_clip/bin/python` 跑(这个 venv 有 markdown_it 和 PIL)。
- **报告页** `report/build.py --ref m5-final-1126`:
  - 用 `git show` 从这个 ref 读 `results/report/{workload,speed,quality,preempt,inference}_section.md`,ref 上没有的节跳过。
  - 图从 `poster/fig` 内嵌(没有再找 `results/report`),插在各节第二个 h2 之前;大图转成 1600 px 的 JPEG。
  - 头条 3 个数读 `demo/v5/card.json`。模板是 `report/template.html`。
  - DPh 定稿后重跑一次,检查 workload 节有没有生成。
  - 本地预览:前面加 `<meta charset=utf-8>` 再用 `tools/shot` 截图。发布时外壳会自动加 charset。
- **demo 页** `demo/build.py FILM.mp4`:
  - mp4 以 base64 内嵌;如果加上页面会超过 15 MB,就自动两遍转码。
  - 封面取片子 1.5 s 处;头条读 card.json;页面有配乐署名。
  - v5 成片出来后:`build.py ../../demo/out/tinytune_demo_v5.mp4`。

## 坑
- 共用 checkout `/Users/Shared/dev/scratch/tinytune` 04:1x 停在 K4h 的分支 `k4h/attn-bwd-quality` 上。我建了 `/Users/Shared/dev/scratch/tt_DBh`(main 的 worktree)提交本文件,别在共用 checkout 上切分支。
- 一条命令里如果有被安全检查拦下的 `rm`,整条都不会执行,同一条里的改文件也一样。改文件和删除要分开跑。
- K1h 会给 take 目录改名(ref_P → ref_P.try1)。截图批量跑之前先确认目录还在。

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
