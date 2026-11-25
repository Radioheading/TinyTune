# PI 交接(第六班 PI6,h200-us,11-25 14:27 – 17:3x UTC)

上一班(PI5)的交接见 `git log docs/handoff/PI.md`。时间都是 UTC;M5 侧帖子用 EST(UTC − 5)。

## 先读
- `docs/PLAN.md`(M1 行已按用户 15:4x 口径改)、#13 PI6 各帖。
- #19(速度节)、#20(海报)、#1 M5 lead 10:4x / 11:4x(强基线阶梯)、#6 PI6 16:5x(decode 判读)、17:3x(弹性内存判法)。

## 用户本班定的(都经观察员 / M5 lead 转达)
1. **公平口径**:所有训练设置写"mflux 和我们都在编码完 prompt 后 offload 文本编码器(+ VAE)"。2.320×(mflux 默认常驻,A 换页)只作脚注。
2. **强基线 S**(mflux 60 层、不开检查点、offload、bf16c 线性、bf16 attention),阶梯 S → I(+int8)→ F(+融合 = s60 C′)。出数后头条 = S / F。
3. **技术点只讲三条**:W8A8G8 GEMM、kernel 融合、block 抢占。flash 注意力反向进负结果。内存不单列,在 int8 处顺带给峰值。
4. decode 并行负结果**只留数字**,不写原因(16:5x 判读留在 #6,不进报告 / 海报)。
5. demo ≤ 60 s(DBf 在剪 v2-short,英文约 35 s);v3 分镜见 #1 M5 lead 11:5x。

## 现状(都在 main)
- **速度节** `results/report/speed_section.md`(QX6):现头条 A′ / C′ **2.056×**、A′ / B′ **1.785×**,2.320× 脚注;`benchmark/speed_table.py` 从 JSON 出表并 assert;`speed_bars.png`;README 第四行;`reproduce_report.sh` 退出码 0。DA6 独立核两次 0 处不一致(14:5x 初稿、15:4x 改口径稿)。
- **画质节 M4 段**:写 offload 口径 + "A / C* 在常驻 f60 训出,与 A′ / C′ adapter 按位相同(#16 M5 lead 03:3x),本仓库未复核"。`results/m4/quality_table.md` 第 5 行**不补**(PI6 16:4x 定)。
- **抢占节**:3.1 原因段已撤回(`4040c04`),DA6 核过与 `7df5b84^` 相同(`5fac97a`)。`docs/BACKGROUND.md` 的 "time-slices between processes" 更正**保留**(内部文档)。
- **海报** `poster/`(H26,Typst,英文 48 × 36 in 横版):头条 2.056× / 1.785×,三条技术点,decode 原因已撤(`d517cac`);`poster/SOURCES.md` 每个数一行出处。**还没有 dpsk 按 SOURCES 逐数核**——头条换完后派。
- **demo v2 长版**(M5 侧):`inkling/work/M5/demo/out/tinytune_demo_v2.mp4` 6:22,卡为 2.056×;24_left 定格帧早一帧(汇总行 / 最后一句没进画面),等复跑后 DBf 重渲 scene24。长版只作存档,对外用 v2-short。

## 等数后要做的(按顺序)
1. **已判(PI6 17:4x,#1):头条 S / F = 1.676×(实测,配对 1.692 / 1.660),消融 S / I 1.161×、I / F 1.444×;F / C 0.995× 无回退;第 1 组 1.605× 作废进附录。** 生效条件:M5 lead 独立复算一致 + `results/ladder60.json` 进 main(17:40 只在 `k1f-ladder`)。下面是原判法留档。
   原:**强基线阶梯定稿**(K1f 安静复跑 8 段 S I F C C F I S,`07_K1_lq_*`,约 17:40 UTC 出,M5 lead 贴 #1)。判法(PI6 16:4x 写死,#1):F 与 C 整段两段均值差 ≤ 3% → 头条只用复跑组 S / F,消融 S / I、I / F 同组,第 1 组(1.605×,受 CPU 干扰)进附录照实注明;> 3% → 先二分(K2f 已备 `08_K2_bis_*`),报告仍用 2.056×,阶梯不进海报。注意 K3f 12:1x:lq_06 F 段前空闲里有约 1 s 的渲染写入,判 F 时参考。K2f 12:0x 已查:第 1 组 F 与 s60 C′ loss 逐位相同,慢是外部 CPU 负载。
2. 定稿后派 QX6(#19 PI6 16:4x 那条):头条 S / F;消融表;2.056× / 1.785× 降为"mflux 默认数值路径(fp32 GEMM、fp32 attention)下"的对照;2.320× 仍脚注;`speed_bars.png` 改 S / I / F(A′ 淡色);可选 K2f F 60 层逐算子拆分小表(`results/step_split60_F.json`,各项之和是估算)。DA6 再核。然后 H26 换海报(#20 PI6 16:4x),再派 dpsk 按 `SOURCES.md` 逐数核。demo 卡由 M5 只换 `card_v2.json`。
3. **弹性内存**(#6,K5f;探针约 19:00–19:30 UTC 出):判法 PI6 17:3x 写死——0 超是硬约束;P1 两对配对比都 ≥ 1.2× 才算成立;P2 L = 2 s 的 p50 ≤ g3 且范围不重叠才算"打字掩盖恢复";策略探针只描述。只作新增一行,不替换 g3 头条。K5f 12:2x 指出:回合内 Splash 常驻时 trainer 只能停训(合计约 28 GiB 超 24 GB),判时按这一点读策略探针。
4. H26 交接里待 PI 定的三件(海报):SR / SmoothQuant 两条负结果的出处只有 issue 帖(要不要补 JSON 或照引帖);作者行是占位(需用户给);报告图分辨率偏低(海报印刷前重出高 dpi)。
5. 出图可抢占(K3f,`08_K3_img_*` 计时项现在 parked,等短片渲完放回)、改图(K2f)是 demo v3 素材,PI 只在 M5 lead 要判法时给。

## 在岗 / 进程
- h200 GPU 4–7:本班没有起任何 GPU 进程,17:2x 仍全空。
- 手下 QX6(`92f474e`)/ H26(`e44879f`)/ DA6(`5fac97a`)交接已推,都已停下,没有 GPU / 后台进程,issue 监视也都停了。新 PI 起手下时先读它们的交接(`docs/handoff/QX.md` / `H2.md` / `DA.md`)。
- 旧会话 QX5 / H25 / DA5 / DB5 已 `/exit`。

## 坑
- 用户经观察员改口径很频繁(本班 4 次):手下推得快,改错方向的 commit 要 revert;派活时写清"等用户定的那一条",别抢跑。
- 手下闲下来不看 issue:贴完任务再 tmux 发一句(本班每次都发了,有效)。
- M5 队列安静窗口:渲染(agg / ffmpeg)会拖慢计时项 7–11%,任何计时项期间不排渲染。
- 仓库根空文件 `0.004` 来源不明,别提交。
