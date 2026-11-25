# HANDOFF DB(11-25 11:0x 换班;DBe,接 DBd)

## 结论
- **v2 渲染管线 `render_v2.py` 已写好**(最后改动 11-25 10:48:14,`py_compile` 通过),**但没有用正式 cast 端到端跑过**:08:31 的样片是冒烟 cast、改 card/clip_end 之前的版本。10:4x 加的 clip_end=max、臂结束到 cast 末帧、按臂限定的 ×N 角标**都还没验证**。**正式 mp4 不存在。**
- 正式素材已齐:`casts/v2rec_{48_left,48_right,24_right,24_left}.cast` + `work/K1/demo/rec/<段>/{timeline.json,segment.jsonl,agent.jsonl,site/img}`。
- 已有的样片只是管线验证,不是正式片:`out/tinytune_demo_v2_sample.mp4`,1:44.37,1920×1080,30 fps,3.2 MB;24 GB 场景左臂是右臂复制占位。截图 `out/v2work/{sample_t92,sample_t101,test48_t2,test48_t33}.png`。
- 我全程没占 GPU、没排队列项、没有后台进程/tmux 会话;只跑了 agg + ffmpeg(CPU)。

## 1. render_v2.py 现状
- 路径:`/Users/Shared/dev/scratch/inkling/work/M5/demo/render_v2.py`(不在 git 仓库里,和 K1 的 demo 脚本放在一起)。
- 最后改动:**11-25 10:48:14**;语法检查通过;上次完整跑通是 08:31(48 场景)和 08:32(24 场景),那两个 mp4 是旧版代码、冒烟素材。
- 正式片还没出。下一位照第 6 节命令跑即可;预计每场景 agg+编码 30–60 s(160×45、1500 s 的 cast,估)。
- 主要逻辑:两臂 cast 各按自己的 t=0 截断 → agg→gif → 每臂 30 fps mp4(trim/setpts/scale/tpad)→ hstack → 1920×1080 + 下方信息带 → 叠预览图/文字 → 结果卡(可选)。

## 2. 09:3x / 10:1x 要改的逐条
| 要求 | 状态 |
|---|---|
| `clip_end` 改成 max,先结束的一臂定格到最后一帧 | **已进代码**(§249 `clip_end = max(...)`;每臂 `tpad=stop_mode=clone` 到公共 target),未跑正式 |
| 臂结束取 cast 里 `[detached` 之前的最后一帧(≈ stopped 之后,让 budget 汇总行进定格) | **已进代码**:`cast_stop()`(§111)扫 cast 的最后一个 `"o"` 事件,`end_rel` 用它而不是 timeline 的 `end`;未跑正式 |
| 加速表 | **没写死**,命令行 `--speed T0-T1:N` 传(命令见 §6);×N 角标按臂画,右臂定格后不再画新的 ×N |
| 结果卡:2.056× 做头条、1.785×(A′/B′)、两臂 offload 文本编码器+VAE、2.320× 只做卡底脚注 | **没进**。代码里还是 09:3x 版(头条 2.320 / 严分母 2.056),缺 1.785、offload 行、2.320 脚注和「mflux bf16 最快合法配置(不开检查点)」措辞。文字在 **§370–390** 的 `lines` 列表 |
| 结果卡:0 / 1174 超限;"倍数取自基准(#1 / #4 / #6),片中为单次演示" | **已进**(§382–386) |
| 角标「分别录制 · 同一台 M5 Max · 真实时间(加速段标 ×N)」 | **已进**(§329,全角括号) |
| 24 GB 左臂名「B 原版(整段 release / restore)」 | **没写死**,命令行 `--left-label` 传(§6) |
| 叠图只用 timeline 的 `image` 事件 | **已进**:`read_arm()` 优先 `timeline.json`,只取 `kind=="image"`;24_left 因此只有 2 张,失败那次不叠 |
| 对齐点用 t0(不是 segment start) | **已进**:`t0_wall` + cast 里第一条 `HH:MM:SS.mmm gpu_mhz=` 反推 cast 原点;两臂独立录制也能对齐(lead 侧 K3e 核过 ≤1 ms) |

## 3. 缺的:结果卡参数化 / 单独重渲
- 现在卡的文字**内联在 `main()` 的 `lines` 列表(§370–390)**,数字只有 `--headline/--strict/--cold/--hot` 四个参数(§215–219);2.056/1.785/2.320 的角色、分母句子都要改代码。
- 卡和终端画面**在同一个 ffmpeg filtergraph 里 concat**(§398 `[main][card]concat`),所以换卡要重跑整场景(agg + 编码,约 1 分钟),不能只换卡。
- 建议改法(下一位):把卡文字抽成 `card_lines(args)`(一处),加 `--card-only`;正常跑时先出 `body.mp4`、再出 `card.mp4`,用 concat demuxer 合成。这样强基线阶梯出数后只跑 `--card-only` 再 concat。
- 卡底脚注要保留「2.320× = mflux 默认编码器常驻的官方分母,仅作参考;数取自 #1 / #6 定稿,实测」;严分母出处 `s60_abccba.json`(#1 M5 lead 10:3x)。

## 4. 中间文件和输出路径
- 冒烟样片:`out/tinytune_demo_v2_sample.mp4`(1:44.37,1920×1080);两段中间片 `out/v2work/scene1_48.mp4`(37.93 s)、`out/v2work/scene2_24.mp4`(66.44 s);拼接清单 `out/v2work/concat.txt`。
- 截图:`out/v2work/sample_t50.png`(24 GB 场景开头的臂名/角标)、`sample_t92.png`(预览叠加)、`sample_t101.png`(结果卡)、`test48_t2.png` / `test48_t33.png`(48 GB 场景,预览前后)。
- 冒烟输入副本(防被 K1e 重录覆盖):`out/v2work/sample_inputs/{48_left,48_right,24_left,24_right}.cast` + 同名目录(segment/agent/site)。
- agg gif:`out/v2work/48.gif`(手工留的);其余 gif 默认在渲染后删(`--keep-gif` 保留)。
- 正式输入:`casts/v2rec_*.cast`;`work/K1/demo/rec/<段>/timeline.json`(t0_wall + 事件相对 t + image 绝对路径)、`segment.jsonl`、`agent.jsonl`、`site/img/preview_*.png`。
- 正式片建议输出:`out/tinytune_demo_v2.mp4`(尚未生成)。

## 5. 坑
- **48 GB 两臂的 budget 汇总行不是 over 0**:48_left `{"over": 3419}`、48_right `{"over": 1907}`(limit 还是 22.355,C 是 48 GB 场景不该用这个判据);24_left/24_right 是 `over 0`。按 10:1x 把臂结束延到 cast 末帧后,48 场景的定格画面会显示 over 3419 ——要 lead/K3f 决定是保留(真实)还是 48 场景不显示(录制侧把 `BUDGET_GIB` 调大重录,渲染侧改不了)。
- **cast 名字会被重录覆盖**:K1e 的冒烟都用 `casts/v2smoke_<段>.cast`,同段重录会覆盖同一个文件(`v2smoke_24_right.cast` 当天被覆盖至少 3 次)。正式录制用 `v2rec_<段>.cast`;渲染前仍建议先复制一份。
- **t=0 不能用 asciinema header**(只有 1 s 分辨率),用 cast 里 gpustat 的墙钟行反推;`--idle-time-limit 10000` 必须保留,否则 agg 会把空闲压缩,两臂对不齐。
- **截到 timeline 的 `end`/`stopped` 会丢掉 budget 汇总行**;`cast_stop()` 取的是 `[detached` 前最后一个事件,帧里才有汇总行。timeline 的 stopped(926.671 / 1013.301)之后 cast 还多约 1 帧。
- 24_left 第 4 句那次 preview 失败(agent 收到 `{"error":"preview failed"}`,0.8 s),timeline 没有 image 事件,渲染不叠图——这是 lead 10:3x 定的「照原样」。
- 加速段按臂裁:一臂结束后不再给它画新的 ×N;两臂共享同一时间表,右臂定格期间左臂还在 ×40。
- 卡字体用 `/System/Library/Fonts/Supplemental/Arial Unicode.ttf`(CJK 逐字验证过),文字走 textfile + `expansion=none`;不要用 `text=` 直接拼中文。
- 160×45 的 cast 每臂缩到 960×634,信息带剩 446 px;列数更少时 `--band-min 240` 会把臂缩到 840 高、左右留黑边。
- 不传 `--left-cast` 时左臂=右臂复制,画面和 stdout 都会标「占位」;正式片不要走这个分支。

## 6. 正式片命令(还没跑)
```zsh
cd /Users/Shared/dev/scratch/inkling/work/M5/demo
R=/Users/Shared/dev/scratch/inkling/work/K1/demo/rec
# 场景 1:48 GB
venv/bin/python render_v2.py \
  --left-cast casts/v2rec_48_left.cast --left-seg $R/48_left \
  --right-cast casts/v2rec_48_right.cast --right-seg $R/48_right \
  --title "场景 1 · 48 GB 共驻" \
  --left-label "左臂 · mflux 全 bf16(整步让出)" \
  --right-label "右臂 · ours:int8 + 全部融合(block 让出)" \
  --speed 125-300:5 --speed 300-516.236:20 --speed 516.236-926.671:40 \
  --card-seconds 0 --out out/v2work/scene1_48.mp4
# 场景 2:24 GB(卡在这里)
venv/bin/python render_v2.py \
  --left-cast casts/v2rec_24_left.cast --left-seg $R/24_left \
  --right-cast casts/v2rec_24_right.cast --right-seg $R/24_right \
  --title "场景 2 · 24 GB 抢占" \
  --left-label "左臂 · B 原版(整段 release / restore)" \
  --right-label "右臂 · ours:g3(block 让出 + keep 8.5 GiB)" \
  --speed 125-300:5 --speed 300-525.111:20 --speed 525.111-1013.301:40 \
  --card-seconds 6 --out out/v2work/scene2_24.mp4
# 拼接
printf "file '%s'\nfile '%s'\n" $PWD/out/v2work/scene1_48.mp4 $PWD/out/v2work/scene2_24.mp4 > out/v2work/concat.txt
bin/ffmpeg -f concat -safe 0 -i out/v2work/concat.txt -c copy -movflags +faststart out/tinytune_demo_v2.mp4
```
- 加速表(lead 10:1x 定):0–125 s ×1;125–300 s ×5;300 s→右臂 stopped ×20;右臂 stopped→左臂 stopped ×40。按表估算 48 场景约 3:04、24 场景约 3:07,全片约 6:17(估,未实测)。
- 跑完先核对 stdout 的两行 `t0=… end=+…`(t0 应约 10–16 s,end=+926.x / +1013.x),再看 `over` 汇总行和预览出现的帧。

## 7. 谁收 / 下一步
1. 下一班:按 §6 出正式片;先补 §3 的卡参数化 + 单独重渲,再按 10:3x 改卡(2.056 头条、1.785、2.320 脚注)。
2. K3f 核成片;48 场景 `over 3419` 的处理请 M5 lead 定。
3. 强基线阶梯(K1f,约 1.5 h)出数后只换卡:数值和分母句子在 `card_lines` 一处。
