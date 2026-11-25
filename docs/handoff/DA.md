# DA handoff (M5 baseline, DAb→DAc→next), updated 03:20

## 结论 / 做到哪
- **头条改 60 层 config**(`examples/dreambooth/mflux_klein_base4b_512_60.json`,sha256 `90b40dd9…`)+ **`--sigma-grid-steps 290`**(lead 01:3x/02:0x 定,tt `e3a2559`;生成器 `754ca6a` 记录 commit 与 runner-arg)。
- **官方 A C* C* A 已跑完 4/4 rc=0**(`f60`,种子 0,0,1,1):A(bf16 gc0 常驻)605.80/595.22 s、稳态 1.188/1.179 s;C*(int8 `--fused --bf16-attention`,含 unpack + keep_lora_h,常驻)259.87/257.74 s、稳态 0.511/0.508 s。**A/C = 2.320× 实测(配对 2.331/2.309),等频 2.272×(估算)**;A 频率 1177/1141 MHz,C 1173/1194 MHz。峰值 A 43.6 GB、C 21.9 GB。
- **C* 对 final 的 C(同 seed、跨项)**:final C 是 100 层、旧 `--fused`(无 unpack/keep_h),346e117;稳态 0.511 对 0.565(s0)= **1.106×**,0.508 对 0.558(s1)= **1.100×**;整段 1.108/1.107×。**混了层集合 + 两个 kernel 变化,不能全记在 kernel 上**;同 config 内的 A/C 才是干净比较。
- **严分母 A′ B′ C′ C′ B′ A′**(`s60`,三臂都丢 TE+VAE;含新 **B′ = int8 `--fused`、不开 bf16 attention**):**03:26 时 5/6 完(全 rc=0),最后一项 `s60_06`(A′ s1)03:23:20 起、预计 ~03:33 完。已完的稳态/整段:A′ s0 1.068/537.5 s、B′ s0 0.597/302.6 s、C′ s0 0.511/259.7 s、C′ s1 0.514/262.1 s、B′ s1 0.588/298.3 s。**初步(s0 两两,同 config;跨 seed 未齐):A′/C′ 2.07×、A′/B′ 1.78×、B′/C′ 1.17×**;正式配对/等频等 `s60_06` 后出。
- **终表 5 项**(B 原版、f2、f1、g4、g3,10/40/70/95%,Splash `--max-memory 20G`)已独立重算:与 K1c 02:03 表 **40 个 p50、40 个倍数、footprint/超限全部一致**,结果 `results/preempt_final5_n.json`(`6acf3f9`)。n0 频率最低(998 MHz)且与 n1 隔 38 分钟,等 n5 后定稿。
- 100 层 `final2`(ACCA)已生成但未入队,**作废**(60 层定案)。

## 在跑 / 排着
- 队列 `07_DA_s60_01…06`(lead 的 runner 串行,02:50:35 起;每段一个进程、段前空闲 60 s、timeout 900、失败即停)。**不要停它们**。
- 我这边没有单独起的 GPU 进程。只有一个等待 `s60_06` 的后台 shell(PID **40097**,只 sleep,不占 GPU;`s60_06` done/fail 后自己退出并打印 `CHAIN_END`)。
- 这两组之后 pending:`07_K2_infer_t512`、`08_K1_n_n5_b2fullm20`、`08_K1_p2_trainer_cache`、`08_K1_q_d1/d2`、`08_K3_lq_*`。

## 数在哪(全路径,原始文件)
- `f60`:`/Users/Shared/dev/scratch/inkling/work/DA/f60/{out,loss,runs}/`,清单 `abba_f60.json`,汇总 `results/f60_acca.json`;队列 `queue/items/07_DA_f60_*`,日志 `queue/log/`。
- `s60`:`/Users/Shared/dev/scratch/inkling/work/DA/s60/{out,loss,runs}/`,清单 `abba_s60.json`;跑完用 `summarize_abba.py --pattern ABCCBA`(A′ 为分母)出表。
- 终表重算:`results/preempt_final5_n.json`(n0–n4)、`results/preempt_pos_q1q2q3.json`(DBc 三档);原始 `work/K1/e/runs/n*`、`work/DB/runs/q*`、`work/K1/e/n*_gpustat.txt`。
- 60 层冒烟:`inkling/work/DA/smoke60/`(核对:`out/*.config.json` 6 targets、合计 60 层;启动行 `unpack proj True, keep LoRA h True`)。
- **LoRA(给 #16 用)**:
  - f60(4 个,176 MB/个):`/Users/Shared/dev/scratch/inkling/work/DA/f60/runs/f60_{01_bf16res_s0,02_int8fusedattn_s0,03_int8fusedattn_s1,04_bf16res_s1}/checkpoints/0000500_checkpoint.zip`。
  - s60(6 个,60 层):`/Users/Shared/dev/scratch/inkling/work/DA/s60/runs/s60_0{1_bf16drop_s0,2_int8fuseddrop_s0,3_int8fusedattndrop_s0,4_int8fusedattndrop_s1,5_int8fuseddrop_s1,6_bf16drop_s1}/checkpoints/0000500_checkpoint.zip`(第 6 个在收尾时可能还没落盘,等 done 再取)。

## 谁来收 / 下一步(≤3)
1. `s60_06` done 后:出 ABCCBA 表 —— A′/B′/C′ 各 2 段的配对比、稳态、等频;贴 #4。若 s60 有项失败,先看 `queue/log/<项>.log` 与 `fail/`。
2. `08_K1_n_n5_b2fullm20` done 后:按 K1c 定的方法把 **n0+n5 合并作 B**,用 `summarize_preempt.py` 重算 5 项终表,贴 #6。
3. 更新本文件;听新主管。窗口公告在 #3 #6 #18(02:12)。

## 坑
- 启动行 **“100 block linears converted” 是底座线性层总数**(模型固定 100),不是 LoRA 层数;层集合只看 `out/*.config.json`。
- C* 现在 = `--fused` 默认含 **unpack + keep_lora_h**;复现 346e117 旧臂要加 `--no-unpack-proj --no-keep-lora-h`。
- **n 组不相邻**:n0 单独 01:05 跑,n1–n4 在 01:43–02:02,中间隔了 K2c 两个 500 步训练;段前 die 37.6/65.6/38.9/64.2/45.8 °C(收尾 120 s 空闲会吹凉),引用 B 分母时要写清。
- 干扰照实记:`05_K2_qfix_test`(3 s)插在 f60_01/02 之间;或有不影响 500 步段,注明。
- proxy close 竞态:每项**可能多卡 ~120 s、trainer 无 `done`**(swap 从同名 `_swap_after.txt` 兜底),不影响计时;DBc 在修。
- 基线跑在 tt_DA main ≥ e3a2559;`--fused` 的计数与 commit 变了,跨项比较必须注明 commit。
- 窗口期间(至 ~04:10)别人不排 `05_`–`07_`;`08_` 自动排在两组之后。
