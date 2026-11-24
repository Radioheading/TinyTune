# HANDOFF DB(11-24 晚;M5 抢占 naive 对比,issue #5)

## 结论(实测;512² DreamBooth dog;每格 3 次,单跑 6 次)
- **ours vs N1′(整步让出)冷 TTFT**:0.1 到达 **1.46×** [1.38–1.50]、0.4 **1.28×** [1.24–1.31]、0.7 **1.12×** [1.08–1.13]、0.95 **0.97×** [0.94–1.00](95% 时 ours 略慢)。**热**:14.1× / 8.9× / 4.2× / 1.01×。绝对值(冷,10→95%):ours 2.85/2.91/2.90/2.92 s,N1′ 4.15/3.74/3.24/2.84 s,单跑 2.21 s。
- **ours vs N2(SIGSTOP)**:TTFT 冷 0.95/0.94/0.95/0.94×(suspend/ours,ours 慢 5–6%),热 0.85/0.89/0.70/0.71×(ours 慢 15–30%);解码 0.80–1.20×。**N2 与 ours 基本打平,TTFT 还略快**(ours 要等下一个 block 的 ack)。
- **ours vs 裸同跑**:TTFT 冷 1.71–1.79×、热 1.49–2.30×;解码 2.47–3.66×。
- **解码**(冷,10→95%):ours 68.5/61.7/59.6/89.6 tok/s,N1′ 103/107/91/108,N2 75/75/74/74,裸 23/22/24/25,单跑 91。**N1′ 解码比 ours 快 10–80%,但混频**:回答期间 N1′ 1030–1136 MHz vs ours 986–1074 MHz(+3–8.5% MIXED);这是 ack 后立即 prefill 的 P 态差异,不是让出本身。
- **训练损失时间**(纯暂停,不丢工作;冷/热):ours 4.24–4.51 / 1.35–1.45 s;N1′ 3.65–3.82 / 1.22–1.35(它把等待放在让出前,训练少停 ~0.5 s);N2 3.93–4.04 / 1.37–1.55;裸同跑只被拖长 0.33–1.86 / 0.22–0.80(不让出)。
- **H1**(到达前 1 s vs 让出后 1 s 平均频率):ours 没有 >10% 掉频(最大 −9.4%,95% 冷);唯一 DROP>10% 是 N2 40% 热(−12.3%)。其余 −8.3%~+21.2%。持续训练后 ~1100–1200 MHz,和 lead 的 1185 MHz 修订一致。
- **内存/swap**:训练器 setup footprint 10.30/10.41 GB(编码后丢 text encoder + VAE),峰值 14.92–15.06 GB(含 MLX cache;MX peak 11.47 GB);swap 2095→1967 MB(a)、1967→1967 MB(b),无增长;pmset powermode 2。
- **正确性**:分段 vs 原样 LoRA 梯度 **rel-L2 = 0.0**(200/200 张量,两次 run 都是);到达相位实际 0.10–0.11 / 0.40–0.41 / 0.70–0.71 / 0.95–0.96。
## 数在哪(原始文件)
- `/Users/Shared/dev/scratch/inkling/work/DB/runs/full2a|full2b/{switch.jsonl,trainer/trainer.jsonl,trainer/proxy.jsonl}`
- `.../DB/full2a|full2b_gpustat.txt`、`full2a|full2b_pmset.txt`、`full2a|full2b_swap_{before,after}.txt`
- 队列:`queue/{done,log}/05_DB_full2a|full2b`;冒烟 `.../runs/smoke2`
- 结果:`results/preempt_naive_48gb.json`(commit 1d3faf6;benchmark/analyze_preempt.py 生成)
## 代码(commit 1d3faf6)
- `tinytune/sched/{trainer,gate,proxy,suspend}.py`;trainer 有 `--stash-dir` 让出回调(WeightStash.release/restore)、`--check-grads`、CONTROL 文件切 block/step/none。
- `benchmark/bench_preempt.py`(同进程多臂;`--arms`)+ `analyze_preempt.py`(K1/B3 旧数据对通、H1、混频标记)。
## 下一步
- 24 GB:让出时 footprint 10.3 GB(不含 7.75 GB 冻结底座)→ 用 `--stash-dir` 放掉底座;主对照 B 直接复用 trainer + memory.py。
- 更低 TTFT:ours 的 ack 在下一个 block 边界(512² block ~10–30 ms,实测 ack 后 prefill),N2 仍快 5–6%;可试子 block / 提前 ack,和"ack 时清 MLX cache 拉高频"。
- N1′ 的 95% 位置已与 ours 打平;它的优势只在训练少停 ~0.5 s。
## 坑
- 双流块前向返回 (encoder, hidden),vjp cotangent 必须按此顺序;写反只在 512 vs 1024 形状不同时报错。
- 调度必须用"无请求步"的中位步长并从上一 step 事件起算,否则相位散到 0–90%(见 full1,数据留着不用)。
- 每臂首个请求要等本臂/本模式的 step 事件,否则中位=0、到达≈0。
- MLX cache 留进程里(footprint 15 GB vs active 8 GB);24 GB 下让出时需 clear_cache。
- 600 s 队列上限:一个项跑不完 4 臂 × 96 请求;拆两项(各 Splash 一次)才稳。
