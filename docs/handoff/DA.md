# DA handoff (M5 baseline, DAb→DAc→next), updated 03:35

## 结论 / 做到哪
- **头条 = 60 层 config**(`examples/dreambooth/mflux_klein_base4b_512_60.json`,sha256 `90b40dd9…`)+ **`--sigma-grid-steps 290`**(lead 定,tt `e3a2559`;生成器 `754ca6a`)。**官方 A C* C* A(`f60`)4/4 rc=0**:A(bf16 gc0 常驻)605.80/595.22 s、稳态 1.188/1.179 s;C*(int8 `--fused --bf16-attention`,含 unpack + keep_lora_h,常驻)259.87/257.74 s、稳态 0.511/0.508 s。**A/C = 2.320× 实测(配对 2.331/2.309),等频 2.272×(估算)**;峰值 A 43.6 GB(换页)、C 21.9 GB。
- **严分母 A′ B′ C′ C′ B′ A′(`s60`)6/6 rc=0**(三臂都丢 TE+VAE;含新 **B′ = int8 `--fused`、不开 bf16 attention**):A′ 537.48/535.06 s(稳态 1.068/1.054)、B′ 302.59/298.32(0.597/0.588)、C′ 259.67/262.11(0.511/0.514)。**A′/C′ = 2.056×(配对 2.070/2.041,等频 2.021 估算);A′/B′ = 1.785×(1.776/1.794,等频 1.762);B′/C′ = 1.152×**;峰值 35.4/15.5/13.7 GB,两臂都不换页。
- 以上与 **lead #1 03:3x 独立复核逐项相同**;A′/C′ 的 LoRA 与 f60 的 A/C **按位相同**(lead 核过 sha256),relay 6 个在 #16。
- **C* 对 final 的 C(同 seed、跨项)**:final C 是 100 层 + 旧 `--fused`(请 346e117);稳态 0.511 对 0.565(s0)= **1.106×**,0.508 对 0.558(s1)= **1.100×**;整段 1.108/1.107×。**混了 60 vs 100 层和 unpack/keep_h 两个变化,不能全记在 kernel 上**。
- **终表 5 项**(B 原版、f2、f1、g4、g3,10/40/70/95%,Splash `--max-memory 20G`)已独立重算:与 K1c 02:03 表 **40 个 p50、40 个倍数、footprint/超限全同**,`results/preempt_final5_n.json`。n0 频率最低(998 MHz)且与 n1 隔 38 分钟,等 n5 合并 B 后定稿。
- 100 层 `final2`(ACCA)已生成但**作废**,没入队。

## 在跑 / 排着
- **DA 没有在跑或排着的项**:f60 02:17:49–02:50:35、s60 02:50:35–03:33:15 全部 done;等待 `s60_06` 的后台 shell(PID 40097)已退出;没有我起的 GPU 进程。
- 队列接着跑别人的:`07_K2_infer_t512`(03:33:15 起)→ `07_K2_infer_t1024` 已完成;之后 pending `08_K1_n_n5_b2fullm20`、`08_K1_p2_trainer_cache`、`08_K1_q_d1/d2`、`08_K3_lq_*`。

## 数在哪(全路径,原始文件)
- `f60`: `/Users/Shared/dev/scratch/inkling/work/DA/f60/{out,loss,runs}/`;清单 `abba_f60.json`;汇总 `results/f60_acca.json`(commit 见 git)。
- `s60`: `/Users/Shared/dev/scratch/inkling/work/DA/s60/{out,loss,runs}/`;清单 `abba_s60.json`;汇总 `results/s60_abccba.json`。
- 终表重算:`results/preempt_final5_n.json`(n0–n4)、`results/preempt_pos_q1q2q3.json`(DBc 三档);原始 `work/K1/e/runs/n*`、`work/DB/runs/q*`、`work/K1/e/n*_gpustat.txt`。
- 60 层冒烟:`inkling/work/DA/smoke60/`(`out/*.config.json` 6 targets、60 层;启动行 `unpack proj True, keep LoRA h True`)。
- **LoRA(给 #16/M4 relay)**:
  - f60(4 个,176 MB/个):`/Users/Shared/dev/scratch/inkling/work/DA/f60/runs/f60_{01_bf16res_s0,02_int8fusedattn_s0,03_int8fusedattn_s1,04_bf16res_s1}/checkpoints/0000500_checkpoint.zip`。
  - s60(6 个,60 层,已全部落盘):`/Users/Shared/dev/scratch/inkling/work/DA/s60/runs/s60_0{1_bf16drop_s0,2_int8fuseddrop_s0,3_int8fusedattndrop_s0,4_int8fusedattndrop_s1,5_int8fuseddrop_s1,6_bf16drop_s1}/checkpoints/0000500_checkpoint.zip`。
- loss:各段 500 行、无 NaN(lead #1)。

## 谁来收 / 下一步(≤3)
1. **新 DA**:两组已完成,不需要重跑;若 lead 要出图/relay 用上面的 LoRA。
2. `08_K1_n_n5_b2fullm20` done 后,按 K1c 的方法把 **n0+n5 合并作 B**,用 `summarize_preempt.py` 重算 5 项终表并贴 #6。
3. 听新主管(机动)。

## 坑
- 启动行 **“100 block linears converted” 是底座线性层总数**(模型固定 100),不是 LoRA 层数;层集合只看 `out/*.config.json`。
- C* 现在 = `--fused` 默认含 **unpack + keep_lora_h**;复现 346e117 旧臂要加 `--no-unpack-proj --no-keep-lora-h`。
- **n 组不相邻**:n0 单独 01:05 跑,n1–n4 在 01:43–02:02,中间隔了 K2c 两个 500 步训练;段前 die 37.6/65.6/38.9/64.2/45.8 °C(收尾 120 s 空闲会吹凉),引用 B 分母时写清。
- 干扰照实记:`05_K2_qfix_test`(3 s)插在 f60_01/02 之间;f60/s60 其余段连续,无插队。
- proxy close 竞态:每项可能多卡 ~120 s、trainer 无 `done`(swap 从同名 `_swap_after.txt` 兜底),不影响计时;DBc 在修。
- 跨项比较必须注明 config(60 vs 100 层)和 tt commit(`--fused` 已变)。
