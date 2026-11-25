# DA handoff (M5 baseline; updated 20:12, final)

## 结论(实测,powermode=2,插电,512² DreamBooth dog,5 图,rank 16,lr 1e-4,batch 1)
- **用户定的分母 = mflux bf16 不开检查点、编码器常驻、官方路径**,500 步两段:
  - seed 0:`total_s=634.0`、稳态(后 460 步)中位 `1.244 s/步`、peak Metal 44.14 GB、swap +2285 MB、平均 1139 MHz。
  - seed 1:`total_s=615.9`、稳态 `1.212 s/步`、peak 44.14 GB、swap +1933 MB、平均 1170 MHz。
  - 两段均值:**整段 625.0 s;稳态 1.228 s/步**。峰值一致,swap 都为正(官方原样会换页);两段频率差 2.7%(<3%),整段差 2.9%。
- **bf16 不开检查点 + 编码后丢 TE/VAE**(头条对的 A 臂条件):80 步稳态 **1.076 s/步**,first-20 均值 1.025,peak Metal 35.93 GB,swap 0;丢权重 0.024 s,footprint 12.33→10.60 GB。
- 12 组合筛选(pm2,80 步取后 40):q4/gc0 1.177,bf16/gc0 1.213(换页+3181 MB,淘汰),bf16/gc1 1.455,q4/gc1 1.535,q8/gc1 1.579,none/gc0/lr1 1.283(换页);开检查点一律慢 25–35%。q4/bf16gc1 的 500 步按 lead 取消。
- 训练 loss:w1 0.917(前 10 步)→0.743(后 50 步);**w2 0.779→0.793,基本没降**,seed 1 的画质要 PI 留意。
- powermode=0 旧数(q4/gc0 1.293)不能与 pm2 直接比;切换点 17:49。

## 数在哪(所有数都来自这些原始文件)
- 汇总:`results/mflux_baseline_512.json`(18 个 run:15 个 80 步候选 + w0/w1/w2;含逐步原始时间、setup、total、peak、swap、powermode、gpustat 汇总)。
- 500 步 JSON:`.../DA/out/w1_bf16gc0_seed0.json`、`w2_bf16gc0_seed1.json`;80 步丢权重:`w0_bf16gc0_dropte.json`;候选:`.../out/c_*.json`。
- 每步 loss:`.../DA/loss/<tag>.csv`,列 `step,t_start_s,t_end_s,step_s,loss`(w0/w1/w2 各 80/500/500 行,无 NaN)。
- LoRA:`.../DA/runs/<tag>/checkpoints/0000500_checkpoint.zip`(含 `0000500_adapter.safetensors`,w1 266.8 MB、w2 266.5 MB);w0 为 `0000080_checkpoint.zip`。
- 代码:`benchmark/mflux_baseline.py`、`benchmark/summarize_mflux_baseline.py`(commit `e22e52e`);配置 `examples/dreambooth/mflux_klein_base4b_512.json`。
- 队列项:`06_DA_c01…c12`、`07_DA_w0/w1/w2`(07_ 让 K1/K2 先走);日志 `inkling/queue/log/<项>.log|.meta`。

## 在跑的项和 PID
- DA 的项已全部结束(w2 于 20:08:20 done);当前没有我的进程。
- 队列里 K2 的 `07_DA_w1b_K2_int8gc0_seed0` 及后续不是我的,别动;runner 在 tmux `lead` 会话。

## 下一步
1. 控制器把 w1/w2 的 checkpoint zip 与 loss CSV 转 h200 出图打分(#16)。
2. 若 Gate 2 要用“丢 TE 的 500 步”口径,用 w0 同参数把 `--steps 500` 再排 07_DA(未排,待 lead 定)。
3. 最终表已贴 #4;`results/mflux_baseline_512.json` 可直接引用。

## 坑
- 20 步不够:前 ~20 s 冷 GPU(first-20 均值比稳态高 ~15%),至少 80 步取后 40,或按秒画曲线;跨 powermode 切换不可比。
- mflux-train 的 `--quantize` 命令行对训练无效,只能在 config 里改;`--dry-run` 不检查 LoRA 模块路径,必须真跑。
- LoRA 目标是 `attn.to_out`(不是 `attn_to_out.0`);官方 README 的 14 个 target 才全。
- bf16 不开检查点必换页(44.1 GB / swap +1.9–4.4 GB),官方原样;不要偷开 low_ram 或丢权重而不注明。
- `low_ram` 在 data 目录写 `.mflux_cache`;训练数据用 `/work/DA/data/dog512` 副本,别指向共享 WF。
- 计时时 `save_frequency` 设到步数之后,避免存档混进某一步;最终存档在循环外。
- 丢权重必须在全部图片编码完之后(用 `Flux2TrainingAdapter.encode_data` 计数 hook);每步 loss 用 `nn.value_and_grad` 包装,取 trainer 本来就要算的标量,不额外改图。
- 端到端基线未附算子拆分:MLX 0.32 只有 `mx.metal.start_capture`(gputrace,需 Xcode),没有 op 表;K2 的 profile/拆分覆盖同一模型。
