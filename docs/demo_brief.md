# Demo brief(用户要求汇总,观察员 11-25 14:2x 写;做 demo 的会话必须先读这份,交付前逐条自查)

## 目标
30–60 s 英文短片,MIT HAN Lab demo 风格。参考(已下载在 `inkling/work/M5/demo/ref/`,先抽帧逐帧对照):
- z-lab DFlash README 的 mp4、HAN Lab DuoAttention 项目页 demo(左右对比版式)、HART demo、QDA 博客视频(字体与 headline 版式照它)、NVlabs Sana Sprint 视频。

## 结构
1. **开头 6–8 s 方法动画**(不要静态图):
   - W8A8G8:激活按行量化 → int8 GEMM 按 K 块累加 → 尾段乘回 scale、加 LoRA 输出 → 写回一次(照报告/文章图 2 的动画)。
   - 按 block 抢占:整步让出 vs 按 block 让出两条时间线,用户请求到达后各要等多久。
2. **主体:黑底终端左右分屏实录**:左 mflux bf16(强基线),右 TinyTune;全屏、大字号等宽字体,只保留要看的区域。
3. 每段只放一句**大号英文 headline**(如 "1.7x faster LoRA training"、"Instant replies while training");其余小字基本不要。
4. **节奏**:训练过程可加速(右上角标倍率,如 8x);**关键时刻 1x 实时**:用户提问到首字出现、预览/出图出现的那一下。
5. 生成的预览图和最终图要**弹出显示**。
6. **全英文**,包括终端里的 prompt 和 agent 回答(录制脚本用英文)。
7. **结尾深色结果卡、大数字**:1.7x LoRA training(强基线 S/F)、first token 1.4–1.7x cold / 2.3–3.3x warm(24 GB)、1.5x image generation、1.4x image editing、0 / 1174 over the 24 GB budget。

## 术语(画面上如需解释,用一句话)
- **cold TTFT**:会话的第一条请求,LLM 要从头处理整段 prompt(约 3.5k token);**warm**:后续轮,前缀已在 LLM 缓存里,只处理新 token。warm 时等待几乎全是"训练让出 + 恢复"的开销。

## 验收(交付前必须做)
- 抽 6 帧拼成一张图,和参考视频的帧并排,贴 #1;风格、字号、黑底终端、方法动画、1x 时刻、英文都对上才交。
- 任何渲染 / CPU 重活开跑前查队列当前项的 kind,计时项(kind=t)期间不跑。
