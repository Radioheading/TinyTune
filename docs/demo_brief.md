# Demo brief v2(用户 11-25 14:5x 看完 v3-short 后的要求;做 demo 的会话先读这份,逐条自查)

**首要参考:VC-Attention 宣传片**(用户自己做的,58.5 s):`inkling/work/M5/demo/ref/vc_attn/vc-attn-demo-v15.mp4`,源码 `ref/vc_attn/vc-attn-demo-v15-src/`(HTML 动画 + build.py 渲帧 + 混音,README 里有管线)。**学它的版式、节奏和动画方式,不要直接复用它的 HTML / 管线**。其次参考 ref/ 里的 DuoAttention / HART / QDA / DFlash / Sana Sprint。

## 收拢后的故事(约 60 s,一个场景讲到底)
**场景:小店主让 coding agent 给自己的手工产品(复古闹钟,表盘上有黄色的 3,和报告里的 clock 主体一致)做商品网页。** agent 一边写网页代码,一边在后台用 6 张产品照训练 LoRA,训完把生成的产品图放进页面。**截止 11-25 18:00。**用户在训练期间照常和 agent 对话改网页。

1. **Title(约 3 s)**:TinyTune 标题卡(项目名 + 一句话副标题,如 "Fast low-bit LoRA training on a Mac, while your local LLM keeps working")。
2. **Motivation(约 6 s,要画饼)**:Mac 上本地 LoRA 训练需求多(个性化、隐私:自己的宠物 / 产品 / 风格);但训练时这台 Mac 还在干别的活,本地 LLM 不能停(写代码、做网页、干自己的事)。用简洁的图标 / 画面讲清,不要长句。
3. **方法 1:W8A8G8 训练 dataflow(约 8 s)**:动画讲清前向和反向怎么流:冻结底座的前向 GEMM 和反向 dX GEMM 都是 int8,LoRA 支路 bf16,只有 LoRA 拿梯度。**公式用 KaTeX/MathJax 渲染的 LaTeX**,不要用下划线写法,例如 $y=(\hat{x}\hat{W}^{\top})\,s_x s_w + xA^{\top}B^{\top}$、$dX = (\widehat{dY\,s_w})\,\hat{W}\,s_g$。
4. **方法 2:kernel 融合(约 5 s)**:不要上一版那种看不懂的动画,**直接放速度 bar 阶梯**:mflux bf16(开满免费设置)→ + int8 GEMM(1.16\times)→ + kernel fusion(1.44\times)→ 合计 1.68\times。
5. **方法 3:按 block 让出(约 8 s,要有 motivation、动画放慢)**:先一句话说为什么——"训练时你还要和 agent 写代码";再用时间线动画对比整步让出 vs 按 block 让出,请求来了各等多久。
6. **实测(约 25–30 s)**:左 mflux bf16、右 TinyTune。
   - 画面主体是**网页 + 聊天气泡**,不是原始日志:让人一眼看出"在训练产品 LoRA""用户在和 agent 说话"。终端日志最多作为小角落。
   - 训练进度大字显示(步数、s/step),**大胆加速**到 500 步;500 步时两边都出一张产品图,直接看出谁先训完。
   - 用户提问 → 首字出现这一刻 **1x 实时**,首字秒数大字高亮。
   - **速度和内存要 highlight**(大号数字或高亮框,比如峰值 35 GB vs 14 GB)。
   - 去掉 "Preview the LoRA mid-training" 和 "Final image while baseline trains" 两段。
7. **结果卡(约 5 s)**:乘号一律用 \times(LaTeX 渲染或 ×),不要字母 x。建议内容:1.68\times faster LoRA training(same quality);replies while training up to 3.3\times faster;1.5\times image generation / 1.4\times image editing;peak memory 35 GB → 14 GB。**"0 / 1174 samples over the 24 GB budget" 不要放**;24 GB 就直接写一句 "fits LLM + training in 24 GB"。

## 验收
- 交付前抽 8 帧拼图,和 VC-Attention 成片对应帧并排贴 #1;观察员逐帧看过才给用户。
- 渲染 / CPU 重活开跑前查队列当前项 kind,计时项期间不跑。

## 实测段怎么体现抢占和速度(用户 14:5x 追问后补)
- **抢占在故事里的样子**:agent 自己在做网页,是一个多轮工具循环(写文件、跑构建/截图、看结果再改),每一轮都要调用本地 LLM;用户中途还会插话 steer("header 大一点"、"加个联系表单")。每一次 LLM 调用都会打断训练。
  - 基线:每次调用都要等当前整步训完(或整段 release/restore),agent 每一轮都慢一点,累积下来网页做得明显更慢。
  - 我们:按 block 让出,agent 几乎不等。
- **画面上用两条进度条讲清**:"Website built"(agent 完成的轮数/页面完成度)和 "LoRA trained"(步数),左右两边同时跑。我们这边两条都先到头。终点:网页里放上训好的产品图。
- **速度要看得见**:画面上方放同一个墙钟时刻;在同一时刻对比两边(例如我们已训完、出了清晰的产品图,基线还在半路、图还没出来),而不是只报 s/step。
- **需要实测的新数**:同一个 agent 工具循环(固定的 N 轮脚本 + 2–3 次用户插话)和训练同时跑,两边分别记录"网页完成时间"和"LoRA 完成时间"。这个数也进结果卡。

## 用户看完 v4-preview 的意见(11-25 15:3x)
- **视觉**:不要紫色;浅色背景,终端也用浅色;配色用 MIT HAN Lab 的(MIT 红为主色);字体学 QDA 博客视频;版式保持 v4 现在的样子。
- **开头先讲 setting**:同一台 Mac 上同时有两个 workload——diffusion LoRA 训练 + coding agent(本地 LLM),两者都要用,否则后面看得云里雾里。
- **每个 method 都 show speedup 和 memory**:W8A8G8、kernel 融合、按 block 抢占各自配一个小的速度 / 内存数字。
- **workload 设计要下功夫**(K1g 的实测按这个改):
  - LoRA 训练:500 步 512²,我们约 4.4 min、mflux 强基线约 7.3 min——画面上要能看出"训一个 LoRA 要多久"。
  - LLM 要真的重度思考:Qwen3.8-27B 开 thinking,agent 每轮先想再写(每轮几百到上千 token),约 30 轮,让 LLM 的总工作量和训练时长相当,两者大量重叠。
  - 报整个 workflow 的墙钟:从用户发需求到"网页做完 + 产品图放进页面",左右各多久;同时报 LoRA 训完时间和 LLM 平均首字 / 每轮时间。

## v5 故事(用户 + 同学 11-25 17:0x 的意见,18:00 交 v4 之后再做)
- 用户只对 agent 说一句:"以某个卡通角色为主题做一个网页"。**agent 自己决定并启动 LoRA 训练**(调 `train_lora` 工具),训练期间 agent 继续不停地发指令、写代码、看效果,最后用训好的角色 LoRA 生成配图放进网页。
- 角色用 DreamBooth 数据集里的卡通玩具类主体(如 monster_toy、wolf_plushie、robot_toy 等,CC-BY 4.0),不用受版权保护的动画角色。
- 网页要做得好看:完整的主题站(hero、角色画廊、几个场景插图、配色跟角色走、简单动效),不要现在这种朴素的商品页。
- 其余(浅色 HAN Lab 配色、setting、method 的速度/内存、两条进度条、1x 关键时刻、结果卡)沿用 v4。
- **去掉"只剩 LoRA 在训"的长尾**:agent 的活要和训练一样长、一直交错到最后(网页分几轮迭代:先搭骨架和样式,训练过半时用中途的 LoRA 出草图放进页面,训完再换成终版图),让两条进度条差不多同时到头。
- **时间分配(用户 17:1x 更正)**:整片约 60 s 不变;**前面的 setting / method 部分放慢**(现在太赶,观众来不及看),**实测段压短**(只留关键时刻 + 快速带过的训练)。粗分:title + setting 约 10 s,三个 method 各约 8–10 s,实测约 15–20 s,结果卡约 5 s。

## 11-26 用户补充
- **开头的 setting 一句话说清**:在本地做一个关于某个角色的网页,既需要 coding agent(写网页),也需要 LoRA(生成这个角色的图)。
- **为什么一开始就开训,而不是 agent 做完再训**:agent 干活时有大量空隙(等工具执行、用户看页面和打字、调用之间),按 block 让出的训练正好填进这些空隙;串行做(先 agent 后 LoRA)会把这些空隙浪费掉,总时间更长,LoRA 出图也更晚。可在实测里加一个"串行"对照臂(同一 agent 脚本先跑完,再单独训 LoRA),直接量出并行省了多少。
- **kernel 融合那一桌**加上自写的注意力反向(fused S·dP):500 步整段再快 1.056×(稳态 1.067×),作为附加结果;画质未验,进片前要补检查或标注。
