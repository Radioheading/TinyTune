# HANDOFF M5_LEAD(11-24 23:5x EST;第二班 M5LEAD2,任期 20:24–23:5x)
总 issue #1(头条 + 每次决定,先读 21:2x 以后的评论);抢占 #6;worker 任务书 #2 K1b、#3 K2b、#4 DAb、#5 DBb(DBb 实际在 #6 贴)。
所有数为实测,另标"估算";次数在括号里。任务书原文:`inkling/work/M5/briefs2/`。

## 1. 结论
- **最终头条**(#1 22:3x,lead 从原始 json 复核):500 步整段 A B C C B A(各 1 次,dog512)。
  - 对官方分母(mflux bf16 不开检查点、编码器常驻、会换页)= **2.187×**(配对 2.143 / 2.231),等频约 2.13×(估算)。
  - 不开 bf16 attention 的 int8 + 融合 = 1.907×。原始数据 `inkling/work/DA/final/`,`results/final_abccba.json`。
- **不换页分母**(#1 23:2x,复核):两臂都丢编码器 = **1.927×**(配对 1.918 / 1.935),等频约 1.86×。`work/DA/strict/`,`results/strict_acca.json`。
- **画质**:Gate 1′ 判 naive 过线(#8 H22 03:55)。头条 int8 臂就是 naive + `--fused` + `--bf16-attention`;keep30 / SQ / SR 不再需要。
- **bf16 attention 的依据**:h200 按 `--mixed_precision=bf16` 训练(`examples/dreambooth/train.sh:40`),attention 本来就是 bf16。C 对 B 的逐步 loss 中位 |Δ| 约 0.001。
- **速度拆分**(K2b,#3 22:2x;单算子 × 次数,估算,比实测偏高 5–20%):C 一步 0.559 s。int8 dX 149 ms、前向 144 ms、逐元素 95 ms、LoRA 90 ms、attention 反向 84 ms。
  - LoRA 尾段(`--lora-epilogue`,不在 `--fused` 里):整步 1.035×,等频约 1.01×,不并入。
  - 发现:MLX GPU fp32 matmul 的误差约为 Σ|项| 的 1e-3。
- **抢占 P3**(#6):Splash 恢复 2.27 s 里读盘 1.675 s,热冷一样(F_NOCACHE,DBb 3+3 次)。所以 ② 止损,改做"少读字节"。
  - keep 5 GiB(Splash 单跑):恢复 1.55 s。
  - 整套 24 GB(到达 40%,3+3 次;B 原版取 DBb `b2_full`,属跨项比较),K1b #6 23:26:
    - **keep 4 GiB 不合规**:bf16 训练侧下,释放后的 Splash 8.6 GiB(含 keep)+ trainer 峰值 14.02 GiB = 22.6 > 22.355。e1 采样没撞上,只是因为 run 结束得早。1.36× / 2.06× 不能用。
    - **合规的最好一行 = P2 + keep 3.5 GiB:对 B 原版冷 1.29× / 热 1.77×**,0/316 次超限,稳态余量约 0.25 GiB(按峰值推算)。消融 B + keep 3.5:1.08× / 1.17×。
    - int8 训练 + keep 8.5 GiB:冷 1.52× / 热 2.85×,但 5 次超限,**不进表**。1 次在 trainer 启动(已修,630d9d6);4 次在切回训练时,Splash 的 footprint 要约 0.25 s 才降。K1b 在 da715d0 让代理等 release 落地,正在重跑(f 系列)。
  - SSD 8 路并发读 18.4 GB/s(单路 13.4)。K1b 的 stage-ahead(相邻 chunk 重叠)只省约 0.1 s(恢复 1.96 → 1.87 s,keep 0),因为读已经接近上限。

## 2. 在跑 / 排着(队列 `/Users/Shared/dev/scratch/inkling/queue`,23:50;runner 在 tmux `lead` 会话,别动)
- K1b:`08_K1_f1_p2keep3g5`(已完成)、`f2_bkeep3g5`(23:49 在跑)、`f3_p2int8keep8g5`(排着)。都是 keep 3.5 / 8.5 加 stage-ahead 加代理 settle(tt_K1 da715d0),到达 40%,结果贴 #6,K1b 收。之后补到达 10 / 70 / 95%,汇总最终表。
- K2b:`08_K2_elem4`、`08_K2_unpack_step` 排着。下一件它默认做"单流 norm_rope 去掉输入拷贝"(估算 1–2%),#3 23:5x 有候选清单,未定。
- DBb:修 budget 采样器;代理 settle 和 K1b 的 da715d0 怎么合并,在 #6 回。DAb:写 `benchmark/summarize_preempt.py`(从原始文件重算抢占表,对 #5 / #6 的表),不占 GPU。
- tmux 会话(pane pid):K1b 58092、K2b 59117、DAb 58094、DBb 58099、M5LEAD2 57215。我没有其他后台进程,只有心跳 sleep。

## 3. 下一步(≤3)
1. 收 f2 / f3(int8 训练 + keep 8.5 若合规,就是最快的一行)→ 补到达位置 → 出用户要的表(24 GB × 冷 / 热 × 到达位置,对 B 原版;另报 B + 改过的 Splash 消融;int8 训练那一行单独记)。dpsk(DBb)的数要从原始文件重算。
2. 速度线:给 K2b 定下一件(#3 23:5x 候选;剩下每项估算都 ≤3%,只有 attention 反向 86 ms 更大,但没有实测过的提速路子)。
3. 用 DAb 的 `summarize_preempt.py` 复核最终抢占表;draft 延后恢复(约 0.25 s,要改 runtime)再定做不做。

## 4. 坑
- **tmux 目标一律写 `-t "=NAME:"`**:旧会话关掉后,`-t K1` 会按前缀匹配到 `K1b`(20:28 差点把 /exit 发错)。文字和 Enter 分两次发,用 capture-pane 核。
- 跑长 A B B A 期间,要通知**所有**会排队的人别排 05_/06_/07_。21:48 我漏发了 DBb,它的 32 s 冒烟插进了头条第 2、3 段之间(已记录,判断无影响)。
- 旧会话有后台 shell 时,`/exit` 会弹选择框:先确认只是轮询循环,再选 1。
