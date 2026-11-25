# DA handoff (M5 baseline, DAb→DAc), updated 00:20

## 在做什么 / 做到哪
- **基线头条已完**(500 步,dog512,powermode=2,各段 1 次;详细结论见下):
  - `07_DA_final_01…06`(A B C C B A,A/B/C 都不丢编码器):A=mflux bf16 gc0 617.27/636.86 s、稳态 1.208/1.260;B=int8 `--fused` 329.25/328.36 s、0.645;C=int8 `--fused --bf16-attention` 287.98/285.40 s、0.565/0.558。**A/B 1.907×、A/C 2.187×**;等频 1.896×/2.133×(估算)。
  - `07_DA_strict_01…04`(A′ C′ C′ A′,两臂都丢编码器):A′ 552.38/551.19 s、1.094/1.090;C′ 287.92/284.90 s、0.564/0.558。**A′/C′ 1.927×**;A′ 对 final 的 A 1.136×(整段)/1.130×(稳态)。两个都不换页(A′ 35.9 GB、C′ 14.0 GB,swap 0)。
  - C 对 B 逐步 loss 差:mean |Δ| 0.00366/0.00358,中位 0.00128/0.00086,后 50 步 0.0144/0.0073;seed0 第 500 步单批离群(B 0.525/C 1.046)。
- **`benchmark/summarize_preempt.py` 已写完并验证**(commit `0d90ccd`):输入 `--run NAME=DIR`(bench_preempt.py 的 switch/trainer/budget)和 `--baseline`;按到达位置分表,输出冷/热 TTFT p50 [p90]、对 B 的倍数(点 + 两两范围)、解码、训练暂停、loss 第 1 步/均值、进程树 footprint max(超限/采样,上限 22.355 GiB)、swap。复用 analyze_preempt.py 的 load_run/add_metrics/percentile。
  - **验证通过**:对 f1/f2/f3 + b2_full 重算,与 #6 23:53 表逐项一致(f1 4.09 [4.16]/1.82 [1.83]/1.29/1.82/21.82(0/732)/loss 0.5728/0.6289;f2 5.13/2.86/1.03/1.16/21.44(0/325);f3 3.55/1.12/1.48/2.96/23.42(2/284))。e1–e3 与 #6 23:16 表、DB 四臂与 #5 20:0x 表的 TTFT/解码/暂停/footprint/swap 也对上。
  - **唯一不同源的列**:#5 的“倍数”是 naive/P2(P2 为分母);本脚本按当前要求以 B 原版为分母,所以 A 行会是 1.17× 而不是 #5 的 1.01×——不是数据不符。

## 数在哪(原始文件)
- 基线:`inkling/work/DA/final/{out,loss,runs}`、`inkling/work/DA/strict/…`;汇总 `results/final_abccba.json`、`results/strict_acca.json`;清单 `abba_final.json`、`abba_strict.json`;队列 `queue/items/07_DA_{final,strict}_*.sh` + `queue/log/`。
- LoRA(#16)在两个根下 `runs/<tag>/checkpoints/0000500_checkpoint.zip`(266 MB 级,含 adapter);loss CSV 各 500 行无 NaN。
- 抢占:f1–f3 在 `inkling/work/K1/e/runs/`,`b2_full` 在 `inkling/work/DB/runs/`;脚本输出 `results/preempt_f1_f3.json`。
- 脚本:`benchmark/gen_abba_queue.py`、`summarize_abba.py`、`summarize_preempt.py`;commit 见 #4。

## 在跑 / 排着
- **无**。最后一项 `07_DA_strict_04` 23:09:42 done;没有我的进程;按 lead 要求没有再排队列项。

## 下一步
1. 等 M5LEAD3:DBb 补 10/70/95% 的 f1 行后,用同一脚本多次 `--run`(不同位置)出分位置表,`--baseline b2_full`。
2. f3 启动峰值修好后(tt_K1 1db5875 起)重算 f3 行;超限必须为 0 才进终表。
3. 若要基线画质对比,LoRA 已交 #16;不再动基线口径。

## 坑
- “训练损失”两种口径都出现过:#5 是训练暂停秒数(pause),#6 是 loss 值(第 1 步/均值);脚本两列都打,引用时别混。
- `budget_summary.json` 可能缺失(e2):脚本从 `budget.jsonl` 按 22.355 GiB 现算;`done` 事件可能缺失(f1):swap 从同名 `_swap_after.txt` 兜底。
- 到达位置从 switch.jsonl 的 `arrive.pos` 取;baseline 没有同位置请求时脚本用全位置中位并标 `*`。
- 抢占的 B 原版是跨项比较(b2_full 19:45),不是同进程;引用时注明。
- 基线跑在 `tt_DA` main ≥346e117;生成器臂参数:`drop`、`fused`、`bf16_attention`(需 fused)。
- 编码器常驻的 bf16 会换页(44.1 GB,swap +2–3 GB);丢编码器后 35.9 GB、swap 0。报倍数必须写清分母。
