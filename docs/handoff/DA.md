# DA handoff (M5 baseline, DAb), updated 23:15

## 结论(实测,各段 1 次;dog512,500 步,powermode=2、插电,段前空闲 60 s)
- **最终头条 A B C C B A**(`07_DA_final_01…06`,行 346e117;A/B/C 都不丢编码器):
  - A = mflux bf16 gc0 编码器常驻:617.27 / 636.86 s,稳态 1.208 / 1.260 s,峰值 44.1 GB,swap +3224 / +1988 MB。
  - B = int8 `--fused`:329.25 / 328.36 s,稳态 0.645 s,峰值 23.5 GB。
  - C = int8 `--fused --bf16-attention`:287.98 / 285.40 s,稳态 0.565 / 0.558 s,峰值 22.2 GB。
  - **A/B = 1.907×**(配对 1.875 / 1.940;步和 1.931×,稳态 1.913×,等频 1.896×)。
    **A/C = 2.187×**(配对 2.143 / 2.231;步和 2.221×,稳态 2.197×,等频 2.133×)。
  - B 比上一版不融合 int8(0.851 s/步)快 1.32×(= K2b CJJC 1.305×);C 再比 B 快 1.141×(K2b HIIH 1.158×/保守 1.13×)。
- **不换页分母 A′ C′ C′ A′**(`07_DA_strict_01…04`,两臂都 `--drop-weights`):
  - A′ 552.38 / 551.19 s,稳态 1.094 / 1.090 s,峰值 35.9 GB,swap 0;C′ 287.92 / 284.90 s,稳态 0.564 / 0.558 s,峰值 14.0 GB。
  - **A′/C′ = 1.927×**(配对 1.918 / 1.935;步和 1.954×,稳态 1.947×,等频 1.857×)。
  - **A′ 对 final 的 A(同 seed):整段 1.118× / 1.155×(均值 1.136×),稳态 1.105× / 1.156×(均值 1.130×)**——丢编码器省约 13%,换页的 seed 间差消失。之前 w0 80 步估的 ~12% 得到 500 步实测确认。
- **C 对 B 逐步 loss 差**(同 seed):mean |Δ| 0.00366 / 0.00358,中位 0.00128 / 0.00086,后 50 步 0.0144 / 0.0073,|Δ|>0.01 的步 14 / 25(共 500);最大单步 seed0 第 500 步(B 0.525 / C 1.046,前后步差 ≤0.005)。不作画质结论,LoRA 交 #16。
- 旧基线(参考):mflux bf16 gc0 常驻 500 步 634.0 / 615.9 s、稳态 1.244 / 1.212;w0 80 步丢编码器 1.076 s/步。

## 数在哪(全部原始文件)
- 头条:`inkling/work/DA/final/{out,loss,runs}`,清单 `abba_final.json`;汇总 `results/final_abccba.json`。
- 严分母:`inkling/work/DA/strict/{out,loss,runs}`,清单 `abba_strict.json`;汇总 `results/strict_acca.json`。
- 队列项/日志:`inkling/queue/items/07_DA_{final,strict}_*.sh`,日志与 `.meta` 在 `inkling/queue/log/`。
- LoRA(#16):两个根下 `runs/<tag>/checkpoints/0000500_checkpoint.zip`(266.5–266.8 MB,内含 adapter);loss CSV 各 500 行、无 NaN。
- 脚本:`benchmark/gen_abba_queue.py`(生成相邻 A B B A 项)、`benchmark/summarize_abba.py`(出 #1 表);commit 27c8677 / 346e117,结果 30f1371。
- 冒烟:`05_DA_smoke_arms20` 与 `inkling/work/DA/smoke/`(20 步 × 4 臂,只验证管线)。

## 在跑 / 排着
- 无。最后一项 `07_DA_strict_04` 于 23:09:42 done;没有我的进程;23:10 队列 pending 0。
- 跑数用 `tt_DA` main ≥346e117(含 3d3cae2 线性胶水融合、14ba861 `--bf16-attention`)。

## 下一步
1. 等 lead 定画质变体/是否 keep30;同一生成器换臂参数即可重排(用法见 #4 20:40、21:25)。
2. 若要 C 与 B 的画质对比,LoRA 已齐(#16)。
3. 再跑整段时,先确认队列没有别人的 05_–07_,并在 #3/#6 公告窗口。

## 坑
- 生成器臂参数:`runner=mflux|int8`、`drop=on|off`、`fused=on`、`bf16_attention=on`(需 fused)、`smooth_calib`/`smooth_alpha`、`rounding`;A/B/C 的 `drop` 要对齐口径。
- 每段一个进程、段前 60 s 空闲;段间频率/温度会漂(本次 A 两段 5%),报实测 + 等频折算。
- 编码器常驻会换页(44.1 GB,swap +2–3 GB);丢编码器后 35.9 GB、swap 0。说倍数时必须写清分母。
- int8 启动日志会打印 `fusions True/False, bf16 attention True/False`,排完先核这一行。
- 队列可能被别人的 05_ 项插入(final 的 B1→C1 之间 DBb 的 `05_DB_p30_smoke` 跑了 32 s,rc=1);照实注明,C 段自带 60 s 空闲未见影响。
- `summarize_abba.py` 按 `--pattern`(如 ABCCBA/ACCA)和同 seed 配对;原始 json 路径给全,lead 可复核。
