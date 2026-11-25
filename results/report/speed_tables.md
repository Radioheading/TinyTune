### 头条(`s60_abccba.json`,A′ B′ C′ C′ B′ A′,每段 1 个进程、500 步、段前空闲 60 s;三臂都在编码完 prompt 后 offload 文本编码器 + VAE)

| 段 | 臂 | 种子 | 整段墙钟 s | 500 步之和 s | 稳态 s/步(后 460 步中位) | MHz | 峰值 metal GB | swap 增量 MB |
|---|---|---|---|---|---|---|---|---|
| s60_01_bf16drop_s0 | A′ mflux bf16 gc0 | 0 | 537.48 | 531.5 | 1.068 | 1136 | 35.4 | -193 |
| s60_02_int8fuseddrop_s0 | B′ int8 `--fused` | 0 | 302.59 | 295.8 | 0.597 | 1142 | 15.5 | -8 |
| s60_03_int8fusedattndrop_s0 | C′ int8 `--fused --bf16-attention` | 0 | 259.67 | 253.1 | 0.511 | 1177 | 13.7 | -42 |
| s60_04_int8fusedattndrop_s1 | C′ int8 `--fused --bf16-attention` | 1 | 262.11 | 256.2 | 0.514 | 1162 | 13.7 | -84 |
| s60_05_int8fuseddrop_s1 | B′ int8 `--fused` | 1 | 298.32 | 292.4 | 0.588 | 1188 | 15.5 | -75 |
| s60_06_bf16drop_s1 | A′ mflux bf16 gc0 | 1 | 535.06 | 529.4 | 1.054 | 1164 | 35.4 | -34 |

| 对比 | 整段(实测) | 配对 种子 0 / 1 | 500 步之和 | 稳态 | 平均 MHz 分母 / 分子 | 频率比 | 等频(估算) |
|---|---|---|---|---|---|---|---|
| **A′ / C′** | **2.056×** | 2.070 / 2.041 | 2.083× | 2.070× | 1150.0 / 1169.5 | 1.0170 | 2.021× |
| **A′ / B′** | **1.785×** | 1.776 / 1.794 | 1.804× | 1.791× | 1150.0 / 1165.0 | 1.0130 | 1.762× |
| B′ / C′(bf16 attention 单独) | **1.152×** | 1.165 / 1.138 | 1.155× | 1.156× | 1165.0 / 1169.5 | 1.0039 | 1.147× |

配置:s60 strict, 60-layer config + --sigma-grid-steps 290 (#4 01:3x);生成器 commit `754ca6a`。

### 脚注:mflux 默认常驻(`f60_acca.json`,A C* C* A,两臂都不 offload 编码器,A 换页)

| 段 | 臂 | 种子 | 整段墙钟 s | 500 步之和 s | 稳态 s/步(后 460 步中位) | MHz | 峰值 metal GB | swap 增量 MB |
|---|---|---|---|---|---|---|---|---|
| f60_01_bf16res_s0 | A mflux bf16 gc0,编码器常驻 | 0 | 605.80 | 599.8 | 1.188 | 1177 | 43.6 | +1228 |
| f60_02_int8fusedattn_s0 | C* int8 `--fused --bf16-attention`,编码器常驻 | 0 | 259.87 | 253.3 | 0.511 | 1173 | 21.9 | -25 |
| f60_03_int8fusedattn_s1 | C* int8 `--fused --bf16-attention`,编码器常驻 | 1 | 257.74 | 251.8 | 0.508 | 1194 | 21.9 | -50 |
| f60_04_bf16res_s1 | A mflux bf16 gc0,编码器常驻 | 1 | 595.22 | 589.4 | 1.179 | 1141 | 43.6 | +2000 |

| 对比 | 整段(实测) | 配对 种子 0 / 1 | 500 步之和 | 稳态 | 平均 MHz 分母 / 分子 | 频率比 | 等频(估算) |
|---|---|---|---|---|---|---|---|
| A / C\* | **2.320×** | 2.331 / 2.309 | 2.355× | 2.323× | 1159.0 / 1183.5 | 1.0211 | 2.272× |

配置:f60 official, 60-layer config + --sigma-grid-steps 290 (#4 01:3x);生成器 commit `754ca6a`。

跨组参考(不同时段、不同项,不是 A B B A):A 整段均值 / A′ 整段均值 = 600.51 / 536.27 = 1.120×;C* / C′ = 258.80 / 260.89 s。

### 附加行:旧 100 层配置(同样 500 步整段,每臂 2 段;"常驻" = 两臂都不 offload 编码器,"offload" = 都 offload)

| 文件(模式,JSON 的 commit 字段) | 对比 | 整段(实测) | 配对 种子 0 / 1 | 稳态 | 频率比 | 等频(估算) | 分母臂整段均值 s | 分子臂整段均值 s |
|---|---|---|---|---|---|---|---|---|
| `gate2_abba_recheck`(ABBA,`3095788`) | 常驻:A / int8 gc0 不融合 | 1.445× | 1.464 / 1.427 | 1.443× | 1.0645 | 1.358× | 624.92 | 432.41 |
| `final_abccba`(ABCCBA,`346e117`) | 常驻:A / int8 `--fused` | 1.907× | 1.875 / 1.940 | 1.913× | 1.0060 | 1.896× | 627.07 | 328.80 |
| `final_abccba`(ABCCBA,`346e117`) | 常驻:A / int8 `--fused --bf16-attention` | 2.187× | 2.143 / 2.231 | 2.197× | 1.0253 | 2.133× | 627.07 | 286.69 |
| `final_abccba`(ABCCBA,`346e117`) | 常驻:`--fused` / `--fused --bf16-attention` | 1.147× | 1.143 / 1.151 | 1.149× | 1.0192 | 1.125× | 328.80 | 286.69 |
| `strict_acca`(ACCA,`fee1643`) | offload:A′ / int8 `--fused --bf16-attention` | 1.927× | 1.918 / 1.935 | 1.947× | 1.0373 | 1.857× | 551.78 | 286.41 |

### 分母怎么选(`mflux_baseline_512.json`,mflux 官方选项,powermode 2,80 步取后 40 步中位,每格 1 次)

| tag | 底座 | 检查点 | low_ram | 稳态 s/步 | 峰值 metal GB | swap 增量 MB |
|---|---|---|---|---|---|---|
| w0_bf16gc0_dropte | bf16(编码后 offload 编码器) | 关 | 关 | 1.076 | 35.9 | +0 |
| c_4_gc0_lr0_s80p2 | q4 | 关 | 关 | 1.177 | 18.8 | +0 |
| c_8_gc0_lr0_s80p2 | q8 | 关 | 关 | 1.212 | 22.7 | +0 |
| c_none_gc0_lr0_s80p2 | bf16 | 关 | 关 | 1.213 | 44.1 | +3181 |
| c_4_gc0_lr1_s80p2 | q4 | 关 | 开 | 1.217 | 18.7 | -17 |
| c_q8_gc0_lr1_s80 | q8 | 关 | 开 | 1.273 | 22.7 | +0 |
| c_none_gc0_lr1_s80 | bf16 | 关 | 开 | 1.283 | 44.1 | +3934 |
| c_none_gc1_lr0_s80 | bf16 | 开 | 关 | 1.455 | 19.6 | -68 |
| c_none_gc1_lr1_s80 | bf16 | 开 | 开 | 1.498 | 19.6 | -84 |
| c_q4_gc1_lr0_s80 | q4 | 开 | 关 | 1.535 | 7.3 | -168 |
| c_q4_gc1_lr1_s80 | q4 | 开 | 开 | 1.542 | 7.3 | +0 |
| c_q8_gc1_lr0_s80 | q8 | 开 | 关 | 1.579 | 11.3 | -34 |
| c_q8_gc1_lr1_s80 | q8 | 开 | 开 | 1.597 | 11.3 | -17 |

500 步整段(mflux 默认,编码器常驻):w1_bf16gc0_seed0 634.0 s(稳态 1.244 s/步,swap +2285 MB);w2_bf16gc0_seed1 615.9 s(稳态 1.212 s/步,swap +1933 MB)。

### 同进程分项(旧 100 层配置,每臂 1 组;每行的分母和分子在同一个进程里交替)

| 比较(分母 → 分子) | 文件 / 队列项 | 设置 | 倍数(实测) | 等频(估算) |
|---|---|---|---|---|
| 原样 → 自定义 vjp(bf16 GEMM) | `m5_three_arm_512` g1(`06_WB_g1_t2i512_ABCCBA`) | ds_pet 512²,开检查点,冷 GPU,每段 3 步 | 1.131× | — |
| 自定义 vjp → int8 | 同上 | 同上 | 1.127× | — |
| 原样 → int8 | 同上 | 同上 | 1.274× | — |
| 原样 → 自定义 vjp | `m5_three_arm_512` `06_K2_s3_steady` | dog 512²,开检查点,offload 编码器,60 s 热 + 10 步 | 1.156× | — |
| 原样 → int8 | `m5_three_arm_512` `06_K2_s3_steady` | dog 512²,开检查点,offload 编码器,60 s 热 + 10 步 | 1.344× | — |
| 自定义 vjp → int8 | `m5_three_arm_512` `06_K2_s3_steady` | dog 512²,开检查点,offload 编码器,60 s 热 + 10 步 | 1.162× | — |
| 原样 → int8 | `m5_three_arm_512` `06_K2_s2_headline` | dog 512²,不开检查点,offload 编码器,60 s 热 + 10 步 | 1.367× | — |
| int8 → + 单流 swiglu_concat | `fused_ops` `08_K2_x2_fused_step` | dog 512² int8 gc0,60 s 热 + 10 步 | 1.050× | — |
| int8 → + 单流 swiglu_concat + q/k norm_rope | `fused_ops` `08_K2_z_fused_step2` | dog 512² int8 gc0,60 s 热 + 10 步 | 1.140× | — |
| C → G:F + 双流 q/k norm_rope + FF SwiGLU(F = int8 + 单流两个融合) | `fused_step` `08_K2_dbl_step_CGGC` | CGGC,60 s 热 + 10 步 | 1.198× | 1.218× |
| F → G:F + 双流 q/k norm_rope + FF SwiGLU(F = int8 + 单流两个融合) | `fused_step` `08_K2_dbl_step_FGGF` | FGGF,60 s 热 + 10 步 | 1.030× | 1.035× |
| C → H:G + LN 调制 + 门控残差(全部逐元素融合) | `fused_step` `08_K2_nm_step_CHHC` | CHHC,60 s 热 + 10 步 | 1.173× | 1.217× |
| G → H:G + LN 调制 + 门控残差(全部逐元素融合) | `fused_step` `08_K2_nm_step_GHHG` | GHHG,60 s 热 + 10 步 | 1.004× | 1.001× |
| H → I:H + bf16 attention | `fused_step` `08_K2_attn_step_HIIH` | HIIH,60 s 热 + 10 步 | 1.158× | 1.181× |
| H → J:H + 线性胶水并进 int8 kernel(= `--fused`) | `fused_step` `08_K2_glue_step_HJJH` | HJJH,60 s 热 + 10 步 | 1.157× | 1.239× |
| C → J:H + 线性胶水并进 int8 kernel(= `--fused`) | `fused_step` `08_K2_glue_step_CJJC` | CJJC,60 s 热 + 10 步 | 1.305× | 1.415× |
| C → M:J + bf16 attention(= `--fused --bf16-attention`) | `fused_step` `08_K2_glue_step_CMMC` | CMMC,60 s 热 + 10 步 | 1.504× | 1.606× |
| `--fused --bf16-attention` → + 单流 proj 原地解包 | `unpack_proj` `08_K2_unpack_step` | PMMP,60 s 热 + 10 步 | 1.089× | 1.055× |
| + proj 解包 → + LoRA 反向复用 h | `keep_lora_h` `08_K2_keeph_step` | QPPQ,逐位相同 | 1.021× | 1.009×(JSON 存 3 位) |

### int8 臂一步的拆分(`step_split_unpack.json`,`08_K2_split3_ops`,int8_baseline.py --fused --bf16-attention (proj unpack, one-pass quantize);单算子 batched 计时 × 每步次数,估算,不算重叠)

| 类 | ms / 步(估算) | 占合计 |
|---|---|---|
| int8 dX GEMM(含量化) | 140.2 | 27.9% |
| int8 前向 GEMM(含量化) | 132.1 | 26.3% |
| attention 反向(MLX bf16 SDPA) | 85.3 | 17.0% |
| LoRA 支路(bf16) | 65.5 | 13.0% |
| 其余逐元素(已融合后) | 55.3 | 11.0% |
| attention 前向 | 16.9 | 3.4% |
| AdamW | 7.2 | 1.4% |
| 合计 | 502.6 | |

同一臂(`--fused --bf16-attention` 含 proj 解包)整步实测 0.532 s(`keep_lora_h.json` 的 P 两段均值,`08_K2_keeph_step`)。

int8 GEMM 本身(`int8_parts.json`,`08_K2_parts2`,batched):各形状 59–76 TOPS;每步 GEMM 前向 135.8 + dX 131.2 ms,量化 前向 8.0 + dX 19.1 ms(估算)。

真实层形状的底座线性层前向 + 反向(`m5_three_arm_512` split,每臂 1 次,ms 中位)

| 形状 | 原样(fp32 GEMM) | 自定义 vjp(bf16) | int8 | 原样 / bf16 | bf16 / int8 |
|---|---|---|---|---|---|
| M=1024 K=3072 N=3072 x=float32 | 0.870 | 0.714 | 0.506 | 1.22× | 1.41× |
| M=512 K=3072 N=3072 x=bfloat16 | 0.522 | 0.487 | 0.335 | 1.07× | 1.46× |
| M=512 K=3072 N=3072 x=float32 | 0.660 | 0.468 | 0.373 | 1.41× | 1.26× |
| M=1024 K=3072 N=18432 x=float32 | 4.113 | 3.091 | 1.658 | 1.33× | 1.86× |
| M=1024 K=9216 N=3072 x=float32 | 2.377 | 1.634 | 0.954 | 1.45× | 1.71× |
| M=512 K=3072 N=18432 x=float32 | 2.811 | 1.719 | 0.881 | 1.63× | 1.95× |
| M=512 K=9216 N=3072 x=float32 | 1.600 | 1.039 | 0.740 | 1.54× | 1.40× |
| M=1536 K=3072 N=27648 x=float32 | 6.868 | 4.979 | 3.452 | 1.38× | 1.44× |
| M=1536 K=12288 N=3072 x=float32 | 3.496 | 2.562 | 1.833 | 1.36× | 1.40× |

attention 单算子前向 + 反向(`sdpa_dtype.json`,MLX 0.32.4):N=1536 fp32 6.50 ms → bf16 3.93 ms(1.65×);× 25 个 block 估算每步 163 → 98 ms。

### 负结果(做了、没进头条)

| 尝试 | 文件 | 结果(实测,另标估算) | 止损线 / 决定 |
|---|---|---|---|
| 自写 flash attention 反向(Metal)对 MLX SDPA VJP | `flash_attn_bwd.json` | 只计反向:N=1536 1.014×、N=8704 1.003× | N=8704 < 1.1× 即停;未接入训练 |
| LoRA 的 x·A / dY·Bᵀ 并进量化那一遍(60 层) | `lora_in_quant_ops.json` | 单算子省 a 3.7、b 3.7 ms / 步(两轮) | < 10 ms / 步即停;代码保留、默认关 |
| LoRA rank-16 乘积放进 int8 GEMM 尾段 | `lora_epilogue.json` | 整步 1.036×,等频 1.012×(估算);单算子 378 → 344 ms / 步(估算) | 不逐位相同、收益小,未并进 `--fused` |
| 反向一次 eval(不按 block 分组同步) | `step_split.json` one_eval_step | 整步 1.008×,等频 1.019×(估算) | 噪声内,不改 |
| MLX SDPA VJP tile 2048(环境变量) | `attn_bwd_parts.json` block_abba | attention 反向单算子 1.088×(A B B A × 2) | 整步约 1%(估算)、靠未公开环境变量,不用 |
| int8 GEMM 按 K 分组 scale(组 512 / 256 / 128) | `int8_group_cost.json` | 对 bf16 前向含量化:g512 0.92–1.15×、g256 0.65–0.80×、g128 0.41–0.52×(现行按 token g0 1.33–1.66×) | 组 ≤ 256 比 bf16 还慢,不再优化 |
| int8 GEMM tile 扫描(11 个配置,每个 tile 一个进程) | `int8_tile_sweep.json` | 现行 128,128,128,8,8 对各形状最快配置的耗时比:single.qkv_mlp/fwd 1.04×(128,64,128,4,8 最快); single.qkv_mlp/dx 1.02×(128,128,128,8,16 最快); single.out/fwd 最快; single.out/dx 1.10×(128,64,128,4,8 最快); square4096/int8 最快 | 按形状分别选 tile 估算整步 < 1%,不调 |
