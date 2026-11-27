# 报告事实核对:融合内容与两个指南数字

核对对象:`origin/main` `4e2e8d9`(2026-11-26 23:04 EST,即 `docs/writing_style.md` 的 commit);观察员 22:3x = #1 7209284250。本文件只记事实和出处,不改 `report.md`。

## 1. 观察员 22:3x 的融合内容 vs code

**结论:五项说法都与 `origin/main` `4e2e8d9` 一致。一处措辞要收紧:默认 `--fused` 下,LoRA 的前向输出 / 反向 dX 是由 MLX matmul 算好后作为 `addend` 交给 int8 GEMM、在 GEMM epilogue 里相加;把 rank-16 乘积本身放进 epilogue 的是 `--lora-epilogue`,它默认关,`results/abl60.json` 的 F 臂也记 `lora_epilogue: False`。所以可以写 "LoRA branch folded into the int8 GEMM",不要写成 rank-16 matmul 在 epilogue 里算。**

| 观察员说法 | code 位置(origin/main 4e2e8d9) | 核对 |
|---|---|---|
| `_lora_int8_linear` | `tinytune/lora.py:626`(docstring 631–645) | 存在。返回 int8 乘积的 bf16 结果加 `scale * (x @ A) @ B`;docstring 原文:"the GEMM epilogues add the LoRA output (forward) and the LoRA dX (backward)"。 |
| `set_fused_lora_linears` | `tinytune/lora.py:747`;由 `set_fusions` 在 `tinytune/lora.py:887–893` 调用 | 存在。把每个 base 是 `Int8BaseLinear` 的 block `LoRALinear` 换成 `FusedLoRAInt8Linear`(`:719`)。`--fused` 打开(`benchmark/int8_baseline.py:61`)。 |
| `set_keep_lora_h` | `tinytune/lora.py:776`;`int8_baseline.py:67–68` | 存在。保留前向 `h = x @ A` 给反向 `dB`,`--fused` 默认开,`--no-keep-lora-h` 关。docstring:同一 matmul、同一输入,梯度逐位相同。 |
| 单流 proj 原地解包 | `tinytune/lora.py:391` `FusedUnpackParallelSelfAttention`;`tinytune/ops/fused.py:414` `unpack_single_proj`;`int8_baseline.py:62–64` | 存在。`--fused` 默认开(`--no-unpack-proj` 关)。docstring:不复制 split 视图,q / k / v 和 SwiGLU 一趟出;"same values as without it"。 |
| `--lora-epilogue` 默认关 | `int8_baseline.py:108`(`store_true`);`:66` 传入 `args.lora_epilogue`;docstring 18–20 | 存在。只把 rank-16 乘积 `h @ B` / `d_h @ A.T` 放进 GEMM epilogue;不开时这两项仍由 MLX matmul 算,结果作为 `addend` 在 epilogue 相加。`results/abl60.json` F 臂 `lora_epilogue: False`。 |
| "这些只能跟 int8 走,算在 J→F 1.38×,不单独拆" | `results/abl60.json` arms:J = `bf16c` + `fused_elementwise`;F = `int8` + `fused` + `lora_epilogue: False`、`unpack_proj: True`、`keep_lora_h: True` | 正确。J 没有 int8,LoRA-int8 融合开不了;J→F 1.3844× 含 int8 GEMM + 这三项胶水 + 单流解包,不是纯 int8。 |

补充:`--fused` 的实际开关顺序是 `set_fusions`(逐元素 + `set_fused_lora_linears`)→ 单流 proj 解包 → `set_lora_epilogue` → `set_keep_lora_h`。最终 F+O 系统用的是 `--fused --bf16-attention --own-attn-bwd`,不带 `--lora-epilogue`。

## 2. 四个倍数的原始出处

| 数 | 值 | 原始出处 | 备注 |
|---|---|---|---|
| S/J(逐元素融合) | **1.2275**(报告两位 1.228×) | `results/abl60.json` `ratios["S/J"].total_ratio`; #1 7176334782(lead 17:2x) | 500 步整段,S J F F J S,每臂 2 段。 |
| J/F(int8 + 胶水) | **1.3844**(1.384×) | 同文件 `ratios["J/F"].total_ratio`; #1 7176334782 | 同上;F 臂 flags 见上表。 |
| keep_lora_h | **1.021×** | `results/keep_lora_h.json` `step.ratio_Q_over_P.measured` | QPPQ,同进程 60 s 热 + 10 步;equal_freq 1.009×;`first_loss_equal: true`;单测 `test_keep_lora_h_bit_identical`。**不是 500 步整段,是旧 100 层配置的分项。** |
| 单流 proj 原地解包 | **1.089×**,不是 1.090× | `results/unpack_proj.json` `step.ratios.M.measured = 0.9186`(M/P;M 未解包、P 解包)→ P/M = 1.0886;`results/report/speed_section.md:187`、`speed_tables.md:122` 印 1.089× | PMMP,同进程 60 s 热 + 10 步;equal_freq 1.055×;旧 100 层配置。观察员的 1.090× 是三位小数四舍五入;要逐数对,建议写 1.089× 或 "1.09×"。 |

**用法提醒**:1.021× / 1.089× 是旧 100 层配置的同进程分项(旧 `speed_section.md` 第 3 节),不是 500 步整段;它们与 1.699× / 1.79× 不同组,不能相乘或相加。报告的 J→F 1.384× 已经把这三项算进去了。

## 3. `docs/writing_style.md` 观察 2 的两个数

- **559 GB/s:找到。** #6 K2f 11:5x(issuecomment-7168531455):负载 D = 80 层、每层 2 个 4-bit(group 64)GEMV,batch 1,26.4e9 参数 / 14.86 GB,过一遍 = 1 token;单跑 37.6–37.7 tok/s,**有效带宽 559–560 GB/s**。PI6 16:5x(#6 issuecomment-7168552922)复述为 "4-bit GEMV decode 单跑有效带宽 559–560 GB/s"。`results/overlap_probe.json` 可复算:`runs.thread_DT.workloads.a.bytes_per_iter = 14,863,564,800` × `runs.thread_DT.segments[0].rates.a.rate = 37.7196` = 560.6 GB/s。
  - **限定**:这是合成的 decode-like GEMV 负载,不是 Splash 本体的实测。写 "a decode-like GEMV saturates memory bandwidth at ~559 GB/s" 比 "Splash decode uses 559 GB/s" 准确。
- **两边速度相加 ≈ 1.03:找到。** 同一帖 #6 issuecomment-7168531455 的表:同进程(two threads / two streams)D + T 的 S 中位 **1.030 [0.975, 1.031]**,跨进程 **1.029 [1.019, 1.036]**;`results/overlap_probe.json` `table.thread_DT.S.median = 1.0301`、`table.proc_DT.S.median = 1.0289`。PI6 16:5x(#6 issuecomment-7168552922)引用同样的数。可写 "two real workloads run at a summed speed of ~1.03× the solo speed"。

## 4. 给 DBk 的措辞建议

- 融合一节建议顺序:逐元素(S→J 1.23×)→ LoRA 并进 int8 的三项(LoRA addend、keep h、单流解包,J→F 1.38×)→ 自写注意力反向。不要把 1.021× / 1.089× 乘进 1.79×。
- `--lora-epilogue` 默认关,不在最终系统;如提,写明 "off by default, not used in the final system"。
- 单流解包如引具体数,用 **1.089×**(1.090× 是四舍五入);keep h 用 **1.021×**,并注明是旧 100 层分项、不是整段。
- 559 GB/s 是 synthetic GEMV;1.03 是同进程 1.030 / 跨进程 1.029。
