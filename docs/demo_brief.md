# Demo brief v2(用户 11-25 14:5x 看完 v3-short 后的要求;做 demo 的会话先读这份,逐条自查)

**首要参考:VC-Attention 宣传片**(用户自己做的,58.5 s):`inkling/work/M5/demo/ref/vc_attn/vc-attn-demo-v15.mp4`,源码 `ref/vc_attn/vc-attn-demo-v15-src/`(HTML 动画 + build.py 渲帧 + 混音,README 里有管线)。**照它的版式、节奏、动画方式做,直接复用它的管线**。其次参考 ref/ 里的 DuoAttention / HART / QDA / DFlash / Sana Sprint。

## 收拢后的故事(约 60 s,一个场景讲到底)
**场景:用户让 coding agent 给自家柯基做一个个性化网页。** agent 一边写网页代码,一边在后台用 5 张照片训练柯基 LoRA,训完把生成的柯基图放进网页。用户在训练期间照常和 agent 对话改网页。

1. **Title(约 3 s)**:TinyTune 标题卡(项目名 + 一句话副标题,如 "Fast low-bit LoRA training on a Mac, while your local LLM keeps working")。
2. **Motivation(约 6 s,要画饼)**:Mac 上本地 LoRA 训练需求多(个性化、隐私:自己的宠物 / 产品 / 风格);但训练时这台 Mac 还在干别的活,本地 LLM 不能停(写代码、做网页、干自己的事)。用简洁的图标 / 画面讲清,不要长句。
3. **方法 1:W8A8G8 训练 dataflow(约 8 s)**:动画讲清前向和反向怎么流:冻结底座的前向 GEMM 和反向 dX GEMM 都是 int8,LoRA 支路 bf16,只有 LoRA 拿梯度。**公式用 KaTeX/MathJax 渲染的 LaTeX**,不要用下划线写法,例如 $y=(\hat{x}\hat{W}^{\top})\,s_x s_w + xA^{\top}B^{\top}$、$dX = (\widehat{dY\,s_w})\,\hat{W}\,s_g$。
4. **方法 2:kernel 融合(约 5 s)**:不要上一版那种看不懂的动画,**直接放速度 bar 阶梯**:mflux bf16(开满免费设置)→ + int8 GEMM(1.16\times)→ + kernel fusion(1.44\times)→ 合计 1.68\times。
5. **方法 3:按 block 让出(约 8 s,要有 motivation、动画放慢)**:先一句话说为什么——"训练时你还要和 agent 写代码";再用时间线动画对比整步让出 vs 按 block 让出,请求来了各等多久。
6. **实测(约 25–30 s)**:左 mflux bf16、右 TinyTune。
   - 画面主体是**网页 + 聊天气泡**,不是原始日志:让人一眼看出"在训练柯基 LoRA""用户在和 agent 说话"。终端日志最多作为小角落。
   - 训练进度大字显示(步数、s/step),**大胆加速**到 500 步;500 步时两边都出一张柯基图,直接看出谁先训完。
   - 用户提问 → 首字出现这一刻 **1x 实时**,首字秒数大字高亮。
   - **速度和内存要 highlight**(大号数字或高亮框,比如峰值 35 GB vs 14 GB)。
   - 去掉 "Preview the LoRA mid-training" 和 "Final image while baseline trains" 两段。
7. **结果卡(约 5 s)**:乘号一律用 \times(LaTeX 渲染或 ×),不要字母 x。建议内容:1.68\times faster LoRA training(same quality);replies while training up to 3.3\times faster;1.5\times image generation / 1.4\times image editing;peak memory 35 GB → 14 GB。**"0 / 1174 samples over the 24 GB budget" 不要放**;24 GB 如要提,只说一句 "fits LLM + training in 24 GB",或干脆不提。

## 验收
- 交付前抽 8 帧拼图,和 VC-Attention 成片对应帧并排贴 #1;观察员逐帧看过才给用户。
- 渲染 / CPU 重活开跑前查队列当前项 kind,计时项期间不跑。
