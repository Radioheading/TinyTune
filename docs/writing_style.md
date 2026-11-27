# TinyTune 报告写作指南(用户 11-26 23:0x:照 DuoAttention / Offsite-Tuning 的写法)

参考原文:DuoAttention(arXiv 2410.10819)、Offsite-Tuning(arXiv 2302.04870)。两篇都是**连贯的学术段落**,用 "However / Moreover / In this paper / Based on this insight" 衔接,**不是一句一断的短句**。每段都带具体数字。不要 AI 腔(seamlessly / leverage / unlock / 破折号串句 / 三连排比)。课程报告:正文约 6 页,Related Work 一小段。

## 摘要的套路(两篇一致)
1. 背景一句:"X is essential/important for Y."
2. 问题:"However, ..." 再加一句 "Moreover, ..." 或 "Existing methods either A or B."
3. "In this paper, we propose/identify **TinyTune**, a ... that ..."
4. 怎么做的,1–2 句。
5. 结果:"TinyTune achieves N× ... and M× ... with comparable quality." 可加一句 "Notably, ..."
6. "Code is available at ..."

DuoAttention 原句示例:"Deploying long-context large language models (LLMs) is essential but poses significant computational and memory challenges. ... Existing KV cache pruning methods either damage the long-context capabilities of LLMs or offer only limited efficiency improvements. In this paper, we identify that only a fraction of attention heads ... Based on this insight, we introduce DuoAttention, a framework that ..."
Offsite-Tuning 原句示例:"Transfer learning is important for foundation models to adapt to downstream tasks. However, many foundation models are proprietary ... Moreover, fine-tuning large foundation models is computation-intensive and impractical for most downstream users. In this paper, we propose Offsite-Tuning, a privacy-preserving and efficient transfer learning framework that ..."

## 引言的套路(4–5 段 + Figure 1)
1. 大背景，带一个具体数字(DuoAttention:"summarizing the entire Harry Potter series could involve analyzing approximately one million tokens")。
2. "A critical issue in ... is ..." 把问题落到数字上(DuoAttention:"1 million tokens would require at least 137 GB of memory, exceeding the capacity of a single 80GB GPU")。
3. 现有方法按类别各一句，说清各自缺什么(以 "These limitations emphasize the need for ..." 收尾)。
4. "In this paper, we introduce a key observation that ... (Figure 1)." 然后 "Based on this insight, we propose ..."
5. 方法概述(指向 Figure 2),最后一段结果数字。可以不写 bullet 贡献列表(两篇都没有长列表)。
Figure 1 是引言里的 teaser 图(我们用：边训练边聊天的左右对比，或三种调度的 decode / 首字图)。

## TinyTune 可用的"观察"(引言第 4 段)
- 观察 1:M5 GPU 有 int8 矩阵单元(MPP `matmul2d`),但 Mac 上现有的低比特训练只量化权重、仍用 bf16 算，省内存不省时间。
- 观察 2:LLM decode 把内存带宽吃满(559 GB/s),和训练同时跑只是平分 GPU(两边速度相加 ≈ 1.03),所以只能分时，不能指望重叠。
- 观察 3:一个训练步约 0.5 s,按步让出太粗;按 block 让出能把首字等待减半。

## 摘要示例(照上面套路写的 TinyTune 版本，数字都来自 #1 已复核的帖子)
> Fine-tuning diffusion models with LoRA on personal devices enables private, personalized image generation. However, a MacBook is also where users run their local LLM all day, and the two workloads compete for the same GPU: running a LoRA trainer next to the LLM cuts its decode speed from 106 to 26 tokens/s. Moreover, existing low-bit training on Apple GPUs only quantizes the weights and still computes in bf16, which saves memory but not time. In this paper, we propose TinyTune, a system that trains LoRA natively in int8 on a MacBook while keeping the local LLM responsive. TinyTune runs both the forward and backward GEMMs of the frozen base model as int8×int8→int32 on the M5 matrix units (W8A8G8), fuses the element-wise operators and the LoRA branch into these kernels, and computes the attention backward in a single fused kernel. To protect the LLM, TinyTune splits each training step into blocks and yields the GPU within one block when a request arrives. On an Apple M5 Max, TinyTune trains a FLUX.2-klein-4B DreamBooth LoRA 1.79× faster than mflux in bf16 with the same quality, and its attention backward is 1.5–1.8× faster than MLX. With training in the background, the LLM decodes 3.2× faster than when both jobs run together, and its first token arrives 2.1× sooner than with step-level yielding.
