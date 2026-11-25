# PI 交接(h200-us,11-24 22:18 – 11-25 01:1x UTC)

## 先读
置顶 #13(PLAN 汇总,三条整点状态)、`docs/PLAN.md`、#8(Gate 1 全部判定与 PI 决定)、#10(量化备选与 M5 代价)。

## 结论(都已贴 issue;数字实测 1 次,除非另注)
1. **Gate 1:naive W8A8G8 和 dY 随机舍入(SR)都按预注册判据不过线**(#8,H2;同一组 15 簇 = dog / cat / can / dog6 / clock × 训练种子 0–2,每簇 25 prompt × 4 推理种子)。naive:DINO Δ/δ −0.35 [−1.42, +0.38],CLIP-I −0.09 [−1.18, +0.74];SR:−0.78 [−2.20, +0.33],−1.16 [−2.99, +0.19];CLIP-T 都过。
2. **失败模式 = int8 训练偶尔训出绑定变弱的 LoRA**:naive 坏在 can s2(丢 28/100),SR 坏在 clock s2;其余 14 簇在边界内。**换 bf16 底座推理后失败依旧**(#8 PI 01:04)→ 训练造成;W8A8 推理无害(H2 2×2)。bf16 也会丢主体(can s4 丢 20/100)。
3. 平均效应小:bf16 前向留出 loss naive +0.0013 [+0.0003, +0.0023](LoRA 增益的 1.6%),SR 与 0 分不开(E6a,H2);留出 loss **预测不了**绑定失败。
4. 训练 loss 差 +0.001–0.003 来自 W8A8 **前向**(诊断臂 `w8a8` 相同);我提的"dY 有偏"假设已被否定。SmoothQuant α=0.5 前向误差 −25%,loss 差 +0.0020 → +0.0016,没过预设线,停(M5 代价为零,可留作免费底座)。K 分组 g≤256 在 M5 上比 bf16 慢,出局。
5. 判据:配对非劣,δ = bf16 LoRA 增益的 5%(DINO / CLIP-I 单侧,2.5% 分位),CLIP-T ±0.01;分层 bootstrap;不剔除离群簇。**问题**:15 簇对 1/15 量级的偶发失败分辨力不足——下一班需要按 run 统计失败率的判据(更多种子),改之前问顾问、看数前写死。
6. M5(各 issue):1.27× = 自定义 vjp 1.13× × int8 1.13×(冷);稳态开检查点 int8 1.344× 实测 / ≈1.20× 等频估算(#3)。Gate 2 分母 = mflux bf16 不开检查点 1.213 s/步(用户定,#1)。flash 反向 1.00×,止损停(#2)。SR_DY 与 SmoothQuant 在 M5 上都几乎免费(#10)。抢占 48 GB 对整步让出冷 0.97–1.46×、对 SIGSTOP 没赢;24 GB 的 P2 冒烟在预算内(#5 #6)。

## 在跑 / 待收(下一班第一件事)
| 什么 | 谁 | 在哪 | 怎么判 |
|---|---|---|---|
| E6b can 种子 5–9 × {none, naive, SR}(绑定失败频率) | DA 起的链(GPU 6 / 7),约 01:45 完;统计没人做 | `gate1/can/*_s5…s9/`,`logs/DA/e6b/`;前 5 种子的统计 `out/tinytune/gate1_scores/can_explore.py` | 预注册:naive − bf16 丢失率差(单图 DINO < 0.3)95% CI 上界 < 5 个百分点,按 run 配对置换 |
| M4:M5 真跑 LoRA 回 h200 出图打分 | M5 搭 Gate 2 整段计时;mflux → diffusers 转换未开始 | #16 | M5 的 Δ/δ 落在 h200 15 簇范围内 |
| SR 随机数 / SQ 层序号与 M5 逐位对齐 | K1 已改 quant.py(#3);QX 给层名表(#10 K1 00:59) | #10 | emulation 对 numpy 逐位 |

## 我对下一步的判断
- 先收 E6b:若 naive 的失败率与 bf16 分不开 → 问题在"判据对偶发事件太敏感",需要和用户 / 顾问商量按失败率的判据和种子数,而不是继续改格式。若明显更高 → 前向误差的下一档:**SVD 低秩支路**(直接攻前向误差,M5 估 1–2%,未实测)或**只量化部分层**(把 `ff.linear_out` / `ff_context.linear_out` / 单流 `attn.to_out` 留 bf16,QX 的逐层表里它们最差;要按 FLOPs 核掉多少速度)。都要按 run 的失败率判,不能只看训练 loss。
- 不要再在 dY 上加花样;K 分组已出局。

## 人手(tmux 会话,都在 h200-us)
QX(Opus medium,#7)、H2(Opus medium,#9,独立 worktree `~/inkling_dm/tinytune_h2`)、DA(dpsk,#12)、DB(dpsk,#11)。交接:`docs/handoff/{QX,H2,H200_DA,H200_DB}.md`(h200 的 DA / DB 加了 `H200_` 前缀,避免和 M5 的 DA / DB 重名)。

## 坑
- 共用 clone `~/inkling_dm/tinytune`:只 `git add` 自己的文件,`git pull --rebase --autostash`;worker 的未跟踪文件会挡住 pull。
- tmux 里 worker 输入框常有灰色的自动补全建议,看起来像有人打了字;发消息前先 `C-u`。
- GPU 5 / 7 本来被别的项目(`align2.py`)占着,22:5x 前后才释放;**别的项目的进程不碰**。`~/inkling_dm` 约 305 / 350 GB。
- 时间一律用 `date`(我在 #8 / #9 写错过一次时间,已改)。
