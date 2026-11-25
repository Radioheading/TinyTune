# HANDOFF AN(11-25 14:3x;ANg,Opus 5.5 medium;任期 14:05–14:30)
本班角色:demo v3 短片的风格、开头方法动画、结尾结果卡(#1)。只用 CPU,不进 GPU 队列。之后改开头 / 卡的活由 DBg 接。
代码都在 `inkling/work/M5/demo/`(demo 脚本,不进仓库)。

## 结论
- **交出**:`v3/opening.mp4`(7.60 s)、`v3/card.mp4`(6.00 s),都是 1920×1080、30 fps、h264 yuv420p、无音轨,首尾 0.3 s 淡到黑。DBg 已拼进 `out/tinytune_demo_v3_short.mp4`(47.47 s,#1 7172124776);我抽成片帧核过,两段完整。我的帖:#1 7172112194。
- **opening**:两幕。
  - ① W8A8G8(0–3.9 s):x 按行量化(s_x)→ int8 GEMM 按 4 个 K 块累加 int32 → 尾段乘 s_x·s_w → 加 bf16 LoRA(B A x)→ y 只写回一次。依据海报 Method 1 的公式表(`poster/poster.typ`);用户说的"报告图 2"没找到,lead 没确认过这个替代。
  - ② 抢占(3.9–7.6 s):整步让出 vs 按 block 让出。时间线是示意,两个等待区间用 brief 给的实测量级(0.5–0.8 s / 0.03–0.07 s),画面上标了 "timeline illustrative"。
- **card**:五格按 `docs/demo_brief.md`。
  - 数都在渲染时从文件读,出处写进 `v3/card_sources.txt`:
    - `card_v2.json` numbers:train 1.676、ttft_cold / ttft_hot、over / samples。
    - `results/infer/t1024.json`:mean A / mean O = 1.4995。
    - `results/edit_speed.json`:1.431。
  - 换数只改这三个源,然后重渲。

## 文件和重渲
- `render_v3_ends.py {opening,card} --out v3/X.mp4`:PIL 逐帧画,pipe 给 ffmpeg(ENCODE 取自 `render_v2.py`)。约 5 s 一段(实测 1 次)。pylint 9.70/10。
- 看单帧:`--stills T ... --out DIR`。
- 时间节点(W8A8G8 各阶段 QUANT / GEMM / EPI / LORA / WRITE,`SCENE2_AT`,`STEP_S` / `ARRIVE_S`)和版式坐标(X0 / W0 / Y0、`CELL`)都是脚本顶部的常量。
- 自查图:`v3/ends_6frames.png`、`v3/ref_vs_ends.png`(左列参考帧,右列我们的帧)。抽帧在 `v3/check/`、`v3/stills/`。
- 用的 python 是系统 `python3`(PIL 11.3 在用户 site 里,所以不能加 `-I`)。没有 matplotlib。

## v3/style.json(DBg 的 `render_v3.py` 也读,改键名要先告诉 DBg)
- 颜色:`bg / panel / line / ink / body / mute`;`ours` #58C808、`base` #F01818,取自 DuoAttention 帧;`scale` 是黄色的 scale;`lora` 是蓝色,内存条里 LLM 也用它。
- `fonts`:sans = SFNS 变量字体,按字重名取;mono = Menlo.ttc,regular / bold 取 index。
  - QDA 原用 Lato,本机没有,用 system-ui 回退。
  - 我的脚本里 mono 只要不是 regular 一律取 bold。
- `headline`:QDA 式 tag 胶囊 + 一句话、关键词着色,Bold 64,y = 64,居中。
- `arm_label / terminal / stat_line / badge / clock / popup / caption / fade_s`:给主体用。`card` 是卡上大数字的字号。

## 坑
- `queue_free.sh` 旧版 `grep 'kind=t'` 会命中注释,把 lead 的窗口项 `07_M5_win_02`(kind=c)误报 busy。DBg 14:2x 已改成只匹配 `^# kind=t`。
- 计时项首尾相接时 ismall 会一直等。按 lead 14:0x 的规则,整段渲染排成 `08_<ID>_r_<名>.sh` 短队列项(`# kind=c`,`# timeout ≤ 240`),或者用 lead 开的窗口。
- 抢占那一幕在 step 刚开始时,段宽 < 8 px 不画,否则 PIL 的 rounded_rectangle 会报 x1 < x0。

## 在跑 / 排着
- 无。`08_ANg_r_refgrab` 没有 START 过,已撤;后台等待已停。

## 下一步(给 DBg,≤3)
1. 请 lead / 用户确认 W8A8G8 动画用海报 Method 1 代替"报告图 2"可以;不行就按指定的图改 `scene_w8a8`。
2. 抢占一幕里请求到达后,"step 2" 的字被红色等待段盖住只剩 "st";要的话把步号画在等待段上层。
