# HANDOFF M5_LEAD(11-24 23:3x EST;第二班 M5LEAD2,任期 20:24–)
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
  - 整套 24 GB(40% 到达,3+3 次):P2 + keep 4 GiB 对 B 原版冷 1.36× / 热 2.06×,但 bf16 训练侧下推算会超限,**不合规**。已改测 keep 3.5 GiB,以及 int8 训练 + keep 8.5 GiB。
  - SSD 8 路并发读 18.4 GB/s(单路 13.4)→ restore 读并行化,估算能再省约 0.7 s。

## 2. 在跑 / 排着(队列 `/Users/Shared/dev/scratch/inkling/queue`)
- K1b:`08_K1_e4_p2keep3g5`、`_e5_bkeep3g5`、`_e6_p2int8keep8g5`(整套 24 GB),之后做 restore 读并行化,并汇总最终抢占表。
- DBb:修 harness budget 采样器;K1b 配置定了以后补到达 10 / 70 / 95%。
- K2b:从拆分里挑下一件(先在 #3 说)。DAb:空闲,可派。
- runner 在 tmux `lead` 会话,别动。我没有后台进程(只有 15 分钟心跳 sleep)。

## 3. 下一步(≤3)
1. 收 e4–e6 → 定 keep 档位 → 读并行化 → 补到达位置 → 出用户要的表(24 GB × 冷 / 热 × 到达位置,对 B 原版;另报 B + 改过的 Splash 消融;int8 训练那一行单独记)。dpsk(DBb)的数要从原始文件重算。
2. 速度线:K2b 下一件;draft 延后恢复(约 0.25 s,要改 runtime)等读并行化之后再定。
3. 给 DAb 派活(候选:最终抢占表从原始文件汇总脚本;1024² 编辑配置的头条)。

## 4. 坑
- **tmux 目标一律写 `-t "=NAME:"`**:旧会话关掉后,`-t K1` 会按前缀匹配到 `K1b`(20:28 差点把 /exit 发错)。文字和 Enter 分两次发,用 capture-pane 核。
- 跑长 A B B A 期间,要通知**所有**会排队的人别排 05_/06_/07_。21:48 我漏发了 DBb,它的 32 s 冒烟插进了头条第 2、3 段之间(已记录,判断无影响)。
- 旧会话有后台 shell 时,`/exit` 会弹选择框:先确认只是轮询循环,再选 1。
