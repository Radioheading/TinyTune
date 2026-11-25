# 推理

本节回答一个问题:**在 M5 上用 int8 推理(O:int8 W8A8 + 融合 + bf16 attention),和 mflux bf16(A)、mflux 8-bit(Q)比，快多少，画质掉不掉**。

- 模型:klein-base-4b,不挂 LoRA;28 步,guidance 4(CFG)。
- 文中每个数都标了实测或估算、样本量和出处(issue 帖，或 JSON 路径)。
- 判决只看事先写死的判据。描述性的数字不作为结论。

## 1. 速度(M5 实测)

**怎么测的**
- 同一进程里按 A Q O O Q A 的顺序跑六段，每段内取中位数，同一臂的两段再取平均。
- 计时口径是端到端：从 `generate_image` 调用开始，到返回为止;包含 VAE 解码，不包含模型载入。
- 1024²:每段先热 30 s,再计时 2 张(种子 0 / 1)。512²:每段先热 60 s,再计时 3 张(种子 0–2)。
- prompt 是 `a dog in the snow`;GPU 频率用 gpustat 每 0.25 s 采一次。

| 分辨率 | A 每张 s | Q 每张 s | O 每张 s | O 对 A(实测 / 等频) | O 对 Q(实测 / 等频) | 出处 |
|---|---|---|---|---|---|---|
| 1024² | 53.0 | 58.9 | 35.3 | **1.50×** / 1.51× | **1.67×** / 1.66× | `results/infer/t1024.json`(tt `45b1eff`);#18 K2c 02:2x |
| 512² | 14.57 | 17.96 | 9.85 | **1.48×** / 1.44× | **1.82×** / 1.83× | `results/infer/t512.json`(tt `45b1eff`);#18 K2d 04:1x |
| 改图 1024²(编辑模式) | 84.95 | — | 59.36 | **1.43×** / 1.42× | — | `results/edit_speed.json`(tt `66d1881`);#1 K2f 13:3x |

- **改图**(klein-base 编辑模式,mflux 0.24 `Flux2KleinEdit`;参考图 dog/00.jpg 缩到 768²,2304 个参考 token;1024²,28 步,guidance 4,种子 0;同进程 A O O A + O A A O,每臂 4 张,每段先热 20 s;O 和上表同一套 int8 前向 + 融合 + bf16 attention,不挂 LoRA):
  - A 84.95 s / O 59.36 s(中位),O 对 A **1.431×**(实测;两两范围 1.417–1.466×;等频 1.418×,估算)。表由 `benchmark/infer_table.py` 出(`infer_tables.md`),倍数和 JSON 里存的逐个 assert 一致。
  - A 的第 1 张(`08_K2_edit_1_AOOA` 的首个 A,86.87 s)和一次 CPU 渲染时间重叠(#1 DBf 13:3x)。去掉它,A 中位 84.78 s,倍数 1.428×,不改结论。
  - 比文生图 1024² 的 1.50× 低。"参考 token 让 attention 的占比变大、int8 线性层的份额变小"只是推测,没有拆分。
- **独立复核**:
  - 1024² 和 512² 两组，K2e 都从原始 JSON 复算过，全部一致(#18 K2e 07:00)。这两份 JSON 已原样拷进仓库(`10263cd`),H25 从仓库里的文件又算了一遍，每张时间、倍数和峰值内存也都一致;
  - 512² 另有 DAd 用 `t512.json` 加 gpustat 逐项重算，没有一处不一致(#18 DAd 04:4x)。
  - gpustat 原始文件(0.4–0.5 MB)没有进仓库，还在 M5 的 `work/K2/infer/` 下;频率和功率的数取自 #18 K2c 02:2x 和 K2d 04:1x 的表。
- **频率**:
  - 512² 时 A 的平均频率比 O 高 2.8%(1203 vs 1170 MHz),所以按实测比较对 O 偏保守，按等频折算是 1.44×;
  - 1024² 第一段 A 偏慢约 7%(54.72 s,1069 MHz;这是新进程第一段的老问题),第二段是 51.25 s。1.50× 用的是两段 A 的均值;只用第二段 A 算是 1.45×(同一份数据换个算法，K2e 07:00)。按等频折算是 1.51×。
- **mflux 8-bit 本身比 bf16 慢**:A / Q 的时间比，1024² 是 0.90×,512² 是 0.81×。按 (Q − A) / Q 算，分别慢约 10% / 19%(和 #18 原帖口径一致);按 (Q − A) / A 算，是 11% / 23%。所以 O 对 Q 的倍数高于对 A 的倍数。
- **时间花在哪**(split,1024² 的在 `results/infer/split1024.json`,数字估算;#18 DAd 04:4x 复核过):
  - int8 线性层对 bf16 线性层,512² 快 1.53×,1024² 快 1.34×;
  - 1024² 时，单流的 `to_qkv_mlp_proj` 只快 1.16×,`to_out` 快 1.72×。
- **峰值内存**(1024²,进程级):A 21.5–24.9 GB,O 24.8 GB,Q 32.7 GB。
  - O 比 A 多约 3 GB,因为 int8 权重和原 bf16 权重同时留在内存里;
  - Q 的峰值是 bf16 和 8-bit 两个模型实例同时常驻时测到的，不是 Q 单独运行的占用;
  - 只跑 O 的进程会更小，但没测。

## 2. 画质判决:O 与 bf16 持平

**判据**:H24 在 #18 08:3x 写死，当时还没出过任何一张图;PI4 08:4x 批准。PI4 09:4x 在看到这批图之前改了两处数据来源，阈值没改:
- 保真的参照臂改用 M5 真的 Q;
- 种子距离 s 改用 h200 bf16 的图来算。

代码是 `benchmark/infer_quality.py`(main `1e5aebb`)。

**数据**
- M5 实测出图，队列项 `08_K2_infer_g32_{1..4}`:32 条 prompt(`benchmark/infer_prompts_32.txt`),1024²,种子 0,A / Q / O 三臂在同一进程里出图。
- 每臂 32 张，三臂共 96 张。M5 lead 和 DAd 在 M5 侧核过;relay 到 h200 后，观察员和 H25 又按 sha256 清单逐张核过，全部一致(#18 M5 lead 06:3x、观察员 07:0x、H25 12:0x)。
- **打分**:
  - CLIP-T 用 CLIP ViT-B/16,算图和它自己 prompt 的余弦;
  - 保真算图和同 prompt、同种子的 bf16 图之间的余弦:CLIP-I 用 CLIP ViT-B/16,DINO 用 dinov2-base CLS。
- **统计**:按 prompt 配对，做 bootstrap 10⁴ 次，取百分位 95% CI。
- **两份分数逐条一致**:DB4 的自动打分(`out/tinytune/infer18/m5_1024/{scores,stats}.json`)和 H25 从图重算的那份(`results/infer18/{scores,stats}.json`),352 个值的最大差是 0。

| 项 | 量 | 实测(95% CI) | 门 | 判 |
|---|---|---|---|---|
| CLIP-T | dT = O − bf16 | +0.00094 [−0.00043, +0.00238] | 下界 > −0.005 | 不劣 |
| 保真 CLIP-I | gap = Q − O | −0.00179 [−0.00499, +0.00153] | 上界 ≤ 0.1 s = 0.00659 | ok |
| 保真 DINO | gap = Q − O | −0.01426 [−0.03480, +0.00104] | 上界 ≤ 0.1 s = 0.02118 | ok |
| **O** | — | — | 不劣 且 ok | **持平** |
| 加种子 | dT 的 CI 半宽 1.96 σ / √32 | 0.00144 | > 0.004 才补种子 1 | 不补 |
| sanity:Q 的 CLIP-T | Q − bf16 | −0.00055 [−0.00276, +0.00167] | 同 CLIP-T | 不劣 |

- 种子距离 s:同 32 条 prompt,h200 diffusers bf16,种子 0 / 1,1024²,DA4 出图。CLIP-I 的 s 是 0.0659,DINO 的 s 是 0.2118。
- **结论句**:M5 上的 int8 推理(O),1024² 下比 mflux bf16 快 1.50×、比 mflux 8-bit 快 1.67×;在 32 条 prompt 上，画质和 bf16 持平，对 bf16 图的保真不比 mflux 8-bit 差。
- **备选 O′ 不做**:O′ 是第 19 块的两层留 bf16 再加 SQ。PI4 10:0x 写死的条件是 O 判"下降"或"不定"时才做 O′。

**描述(不进判决)**
- 各臂均值:CLIP-T bf16 0.3375、Q 0.3369、O 0.3384。对 bf16 图的 CLIP-I:Q 0.9895、O 0.9913;DINO:Q 0.9587、O 0.9729。
- 逐条 prompt 比较,O 比 Q 更接近 bf16 的:DINO 有 25 / 32 条,CLIP-I 有 22 / 32 条。
- 最低值:
  - Q 的 DINO 最低是 prompt 0,0.634;
  - O 的 DINO 最低是 prompt 13,0.855;
  - O 的 CLIP-I 最低是 prompt 29,0.953。
- 文字招牌那条(prompt 31,"OPEN")的 CLIP-T:bf16 0.338、Q 0.330、O 0.347。只有 1 张图;CLIP 看不出字拼得对不对。
- **并排图** `results/report/infer_montage.png`:3 臂 × 4 条 prompt,种子 0。
  - 选图规则(PI5 12:0x,在判决之后定，只作描述):prompt 0 / 13 / 29 是按数据挑的最低值(依次是 Q 的 DINO、O 的 DINO、O 的 CLIP-I),31 是文字招牌。所以这张图偏向展示最差的情况，不代表平均水平。
  - 生成命令:`python3 -m benchmark.report_figures infer --root <m5_1024> --scores results/infer18/scores.json`。
  - 目视(H25,只作描述):
    - 4 条 prompt 三臂都画出了主体;"OPEN" 三臂都拼对了,Q 的霓虹灯换成了红色;
    - prompt 29 里 A 和 Q 带画框边,O 没有画框;
    - prompt 13 里 O 的猫露出了前爪，姿势略有变化;
    - prompt 0 里 Q 的狗换了姿势。
- 先期信号(没进判决):512² gallery,8 条 prompt × 2 个种子，用 CLIP ViT-L/14 打分。O 对 A 的 CLIP-I 0.991、PSNR 28.6 dB;Q 是 0.979、23.6 dB(#18 K2d 04:3x)。这 8 条 prompt 和上面的 32 条有重叠，方向一致。

## 3. 单步误差:16% 是诊断脚本的 timestep 约定造成的

**结论**:M5 单步诊断最初报的 16%,是脚本用 mflux 默认 `LinearScheduler` 的步序号当 timestep(第 0 步 t = 0)造成的;按出图实际用的约定重测是 0.021(0.0211),h200 0.021(0.0209),逐层中位比 1.00(0.998)(#18 K3e 07:3x,`results/infer/m5_layer_rms_fm_512.json`,实测)。数值这条线结案(判据由 PI5 12:1x 在看数前写死:落在 h200 的 ±30% 以内即结案)。

- **原因**(#18 K3e 07:0x,`results/infer/temb_m5.json`,实测):
  - M5 的单步诊断脚本(`infer_layer_rms_m5.py`、`infer_quant_error.py`、`bench_infer.py --check-step`)用的是 mflux 默认的 `LinearScheduler`,把步序号当 timestep:第 0 步传 0,而不是 1000。
  - 在这个约定下，temb 和各调制向量与 h200 差 56–91%,`norm_out` 的 RMS(1 + scale) 只有 6.59(h200 是 18.02)。
  - mflux 出图走的是 `flow_match_euler_discrete`,传 1000 / 864(第 0 / 14 步),和 h200 一样:temb 只差 0.0017,各调制向量 ≤ 0.0032,都是 bf16 舍入的量级。
  - 所以第 2 节的 96 张图、M4 的训练都用的是正确约定，不受影响(训练 adapter 显式指定了 flow_match,K3e 读源码确认)。
- **用正确约定重测**(#18 K3e 07:3x,`infer_layer_rms_m5.py --scheduler flow_match_euler_discrete`,commit `914f1ae`;512²、`a dog in the snow`、种子 0、不开 CFG,每格 1 次，实测):

| 量 | M5(flow_match) | h200 仿真 | 出处 |
|---|---|---|---|
| 整网单步 RMS(O − A) / RMS(A),第 0 步 | **0.0211** | 0.0209 | `results/infer/m5_layer_rms_fm_512.json`;`results/infer/h200_rms_512.json` |
| 同上，第 14 步(纯噪声 latents) | 0.0162 | 0.0179 | `m5_layer_rms_fm14_512.json`;`h200_rms_512.json` |
| 同上，第 14 步(沿 A 的去噪轨迹) | 0.0165 | — | `results/infer/qerr_fm_512.json` |
| 100 层单层误差 M5 / h200:中位数(最小–最大) | **0.998(0.978–1.033)**,100 / 100 层在 [0.8, 1.25] 内 | — | `m5_layer_rms_fm_512.json` |
| 训练前向路径的单层误差 / h200,中位数 | 0.998 | — | 同上 |
| kernel 对 fp64 参考的最大差 | 0.0018 | — | 同上 |
| 尾部累积误差:`norm_out` 输入 / 输出 / `proj_out` | 0.036 / 0.042 / 0.021 | 0.036 / 0.043 / 0.021 | 同上;`results/infer/h200_layer_rms_512.json` |

- **对照：其他已经排除的部分**(实测):
  - O 只换了 block 内的 100 个线性层和融合类,block 外的模块一个没换(#18 K2d 04:3x);
  - 第 19 块喂同一份输入时,mflux 原 op、O 的融合、M5 的 int8 kernel 和 h200 逐个中间量都一致(#18 K3d 05:4x)。
- **正确约定下误差主要来自哪里**(描述):第 19 块 `to_qkv_mlp_proj` 的 mlp 列仍是 int8 误差的最大来源，只把这一段换成 int8,第 0 步就是 0.0179(`qerr_fm_512.json`)。但尾部不再放大，和 h200 一样。
- **这条只关乎"单步 RMS 这个数怎么解释"**,不影响第 2 节的画质判决。单步误差不作画质依据，画质以图像级指标为准。

**脚注：旧约定(第 0 步 t = 0)下的诊断，已被上面的结果取代，只作记录**
- 整网单步 0.160 / 0.183(第 0 / 14 步;`results/infer/diag_step.json`)。
- 逐层单层比的中位数 1.009,但离散度大:49 / 100 层落在 [0.8, 1.25] 外，范围 0.42–3.11(`m5_layer_rms_512.json`、`m5_layer_rms2_512.json`;#18 K2d 04:3x)。
- 尾部放大 5.6% → 11.8% → 16.0%(`m5_layer_rms2_512.json`)。
- 只换第 19 块 mlp 列是 0.144,同 RMS 的高斯噪声是 0.047(`splice512.json`;#18 K2d 04:4x)。
- 备选 O′(第 19 块两层留 bf16 + SQ)把单步误差压到 0.040,这个数也是在 t = 0 约定下测的;它的 SQ 校准 `results/sq/calib_infer512.safetensors` 同样是在 t = 步序号的轨迹上采的。O′ 没有做(第 2 节)。

## 4. 已知限制

- **只有 1 个推理种子**(种子 0)。按 prompt 配对得到的 CI 半宽是 0.0014,小于加种子的门槛 0.004,所以按规则不补种子。
- **种子距离 s 来自 h200 diffusers bf16,不是 M5 mflux 的**。s 衡量的是模型和 prompt 本身的性质(PI4 09:4x),没有在 M5 上直接测。
- **CLIP / DINO 看不出细节的劣化**,比如纹理、文字拼写。并排图要目视，但目视只作描述。
- **速度只测了一条 prompt**(`a dog in the snow`)、batch 1、不挂 LoRA。挂 LoRA 推理时的速度没测。
- **1024² 的 1.50× 受第一段 A 偏慢的影响**:只用第二段 A 算是 1.45×(见第 1 节)。两种尺寸的速度，K2e 都已从原始 JSON 复算一致。
- **O 的内存比 A 多约 3 GB**,因为 bf16 权重没有释放。只跑 O 的进程会更小，但没测。
- **VAE 解码搬到 ANE 不值得(负结果,只限这个口径)**:klein-base 1024²、28 步下,VAE 解码占单张 1.56–1.63%(A)/ 2.12–2.36%(O),每臂 3 张,实测;< 5%(事先定的门槛),不做 ANE(`results/infer/vae_share1024.json`,#18 K2f 13:4x;`infer_tables.md`)。步数少时 VAE 占比会变大;4 步蒸馏版正由 M5 lead 重测(#19 PI7 19:07),出数前这一条不推广到别的步数或模型。
