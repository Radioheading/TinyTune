# TinyTune 今晚定稿(11-26)

**目标**:今晚把数据、demo、报告全部定稿。最终交付是两个 Artifact(报告一个、demo 一个),发在 **nunchaku partners 账号**下。

## 账号与分工
- 先读 `docs/handoff/M5_LEAD.md`、`docs/handoff/PI.md`、`docs/demo_brief.md`。
- M5(`ssh mbp`,`tmux -L inkling`):一个 Opus 主管 + 一个 Opus 设计/剪辑,用 **yixing 账号**启动(`CLAUDE_CONFIG_DIR=$HOME/.claude-yixing claude`),从已 trust 的 `/Users/Shared/dev/scratch/inkling` 启动。录制、排队、核数等力工交给 `~/bin/claude-dpsk`。h200 只在需要时起人。
- 最终发布 Artifact 由一个 **nunchaku 账号**(`CLAUDE_CONFIG_DIR=~/.claude-xingyang`)的短会话完成,只做发布;nunchaku ≥ 96% 就停下等用户。
- 进度贴 #1;会话每 ~3 h 轮换。

## 一、数据定稿
1. **训练头条只留一个数**:用"先融合后 int8"那组消融(`10_K4_abl_*`,S J F F J S,500 步):S → +kernel 融合 1.23× → +int8 GEMM 1.70×(J/F 1.38×)。先前 S I F 那组 1.676× 作为复测放附录。demo 结果卡、报告、海报全部统一。
2. **注意力反向**(fused S·dP)进 kernel 融合那张表:500 步整段 1.056×,稳态 1.067×。今晚按 Gate 1′ 口径补一组画质(DINO / CLIP-I / CLIP-T 与 F 对比);有数就直接写进表,不加"未验证"之类的标注。
3. **v5 workload 实测**:同一份 agent 脚本,三臂:mflux 基线(并行)、ours 并行、ours 串行(agent 先做完再训 LoRA)。按 ABBA 交错;记录整个 workflow 墙钟、大模型占 GPU 的时间及占比、LoRA 训完时刻、插话首字延迟。

## 二、demo v5(约 60 s)
- **开头一句 setting**:在本地做一个关于某个卡通角色的网页,既要 coding agent 写网页,也要 LoRA 生成这个角色的图。用户只说一句话,agent 自己决定开训 LoRA。角色用 DreamBooth 的卡通玩具主体(CC-BY 4.0),不用受版权保护的动画角色。
- **动机(必须进片)**:agent 干活时,大模型只占 GPU 约 30%(v5 冒烟实测 130 / 426 s),其余时间在等工具执行和用户。所以训练一开始就开,填进这些空隙;串行要多等多少,用第一节第 3 条的实测说。
- **抢占讲清方向**:大模型优先。训练按 block 跑,大模型一来请求,训练在当前 block 结束时(几毫秒内)让出;大模型空下来,训练接着跑。训练从不抢大模型的时间,只吃空隙。
- **W8A8G8 页**(用户逐条意见):
  - 颜色只表示精度,配一个图例(例如红 = int8,绿 = bf16 的 LoRA),不再让颜色表达别的意思。
  - 不出现 s_x、s_w。公式简化成 "y = int8 GEMM(x, W) + LoRA(x)",或者干脆不放公式。
  - 措辞:"trains natively in int8 (W8A8G8)"。
  - "1.38× on top of kernel fusion" 那张卡不能出框;"frozen base"、"LoRA branch" 字号放大;黄色箭头错位要修。
- **kernel 融合页**:融合项和注意力反向放在同一张表里;"+kernel fusion"、"+int8 GEMM" 下面的小字删掉或放大。
- **全片小字大删**:1080p 下最小字号 ≥ 28 px,一屏不超过约 15 个词。
- **网页要好看**:完整的角色主题站(首屏、角色画廊、场景插图,配色跟着角色,带动效)。agent 工作量对齐本机真实会话的平均值(约 38 次大模型调用,开 thinking);LoRA 照常 500 步。
- **结尾加生图**:用训好的 LoRA 生成角色图,放进网页首屏。
- **结果卡只留 3 个数**:LoRA 训练 1.70×(画质不变)、训练时大模型首字快 14×、整个 workflow 快多少(用 v5 实测)。"fits LLM + training in 24 GB" 作为一行副标题。
- **配乐**:用 QDA 视频同一个音源 "Higher Up"(Shane Ivers,silvermansound.com,CC BY 4.0,130 BPM,A 小调,195 s),已放在 M5 `/Users/Shared/dev/scratch/inkling/work/M5/demo/music/higher-up.mp3`(sha256 a976c314…)。剪一段对齐场景切换(按 130 BPM 的小节卡点),开头淡入、结尾淡出,音量压在 -18 LUFS 左右不盖画面;片尾或页面上署名 "Music: Higher Up by Shane Ivers – silvermansound.com"。
- **验收**:导出 12 帧拼图逐帧检查(无出框、无错位、字看得清),再和 VC-Attention 参考对比;渲染前先确认队列里不是计时项。

## 三、报告
- 同步上面所有改动:动机写"填空隙";消融先融合后 int8;W8A8G8 用 "natively in int8";kernel 融合表含注意力反向;头条 3 个数。
- 所有数字标明实测还是估算、次数、ABBA/交错、频率/功率;没测的写"没测"。

## 四、纪律
- 不碰 `~/src/splash` 原件和 8000 端口,不碰 h200 的 GPU 0–3 和 `~/.cache/huggingface`;只按自己的 PID 杀进程;计时项(kind=t)期间不跑重活。
- 不对外发布;仓库保持私有;发邮件或消息前等用户明确说"发"。
