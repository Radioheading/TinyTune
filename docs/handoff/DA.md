# DA handoff (M5 baseline; updated 19:40)

## 结论(实测,powermode=2,插电,512² DreamBooth dog,5 图,rank 16,lr 1e-4,batch 1)
- **官方最快且用户定的分母 = mflux bf16 不开检查点、编码器常驻**:500 步两段中的第一段已完;稳态(后 460 步)中位 **1.244 s/步**,整段墙钟 **634.0 s**(含载模型+编码+收尾存档;训练步合计 626.1 s),peak Metal **44.14 GB**,swap **+2285 MB**(会换页,官方原样如此)。
- **bf16 不开检查点 + 编码后丢 TE/VAE**(头条对的 A 臂条件):80 步稳态中位 **1.076 s/步**,peak Metal 35.93 GB,swap 0;丢权重 0.024 s,进程 footprint 12.33→10.60 GB。
- 12 组合筛选(pm2,80 步取后 40):q4/gc0 1.177,bf16/gc0 1.213(换页+3181 MB,淘汰),bf16/gc1 1.455,q4/gc1 1.535,q8/gc1 1.579,none/gc0/lr1 1.283(换页);开检查点一律慢 25–35%。q4 的 500 步已按 lead 取消。
- powermode=0 旧数(q4/gc0 1.293)不能与 pm2 直接比;切换点 17:49。

## 数在哪(所有数都来自这些原始文件)
- 候选筛选 JSON:`/Users/Shared/dev/scratch/inkling/work/DA/out/c_*.json`(含逐步原始时间、setup、total、peak、swap、powermode、gpustat 汇总)。
- 500 步:`.../DA/out/w1_bf16gc0_seed0.json`(seed 0,已完成)、`w2_bf16gc0_seed1.json`(seed 1,19:4x 在跑/完成);w0:`.../out/w0_bf16gc0_dropte.json`。
- 每步 loss:`.../DA/loss/<tag>.csv`,列 `step,t_start_s,t_end_s,step_s,loss`。
- LoRA:`.../DA/runs/<tag>/checkpoints/0000500_checkpoint.zip`(内含 `0000500_adapter.safetensors`);w0 为 `0000080_checkpoint.zip`。
- 汇总:`results/mflux_baseline_512.json`(w2 完成后生成);代码 `benchmark/mflux_baseline.py`、`benchmark/summarize_mflux_baseline.py`,commit `8434159`;配置 `examples/dreambooth/mflux_klein_base4b_512.json`。
- 队列项:`06_DA_c01…c12`、`07_DA_w0/w1/w2`(07_ 让 K1/K2 先走);日志 `inkling/queue/log/<项>.log|.meta`,总日志 `QUEUE.log`。

## 在跑的项和 PID
- `07_DA_w2_bf16gc0_seed1`(500 步,seed 1):排队/运行,见 `queue/log/07_DA_w2_bf16gc0_seed1.*`;我们的 python 由 lead 的 runner 启动,`pgrep -f mflux_baseline` 可查(跑的是 K2 的 `07_DA_w1b_K2_int8gc0_seed0` 时不要动)。
- 别停任何在跑项;所有 GPU 项都由 `inkling/queue` 独占执行。

## 下一步
1. w2 完成 → 汇总进 `results/mflux_baseline_512.json`,在 #4 贴最终表(条件/开始–结束/中位+原始/整段含载与不含/峰值/swap/队列项/commit)。
2. 把 w1/w2 的 loss CSV 与 checkpoint zip 路径交给控制器(已写进 #4 评论)。
3. 若 lead 要 500 步的“丢 TE 臂”(不换页),用 w0 同参数、`--steps 500` 再排 07_DA(当前未排,待 lead 定)。

## 坑
- 20 步不够:前 ~20 s 冷 GPU,频率从 1478 降到 ~1216 MHz;至少 80 步取后 40,或按秒数画曲线。
- 跨 powermode 切换(17:49)的数据不可比;每个 JSON 已记 `powermode`。
- mflux-train 的 `--quantize` 命令行对训练**无效**,只能在 config 里改;`--dry-run` 不检查 LoRA 模块路径,必须真跑。
- LoRA 目标是 `attn.to_out`(不是 `attn_to_out.0`);官方 README 的 14 个 target 才全。
- bf16 不开检查点会换页(44.1 GB / swap +2.3–4.4 GB),这是官方原样;不要为省内存偷偷开 low_ram 或丢权重而不注明。
- `low_ram` 会在 data 目录写 `.mflux_cache`;训练数据用 `/work/DA/data/dog512` 副本,别指向共享的 WF 目录。
- 计时时把 `save_frequency` 设到步数之后,避免存档混进某一步;最终存档在循环外。
- 丢权重必须在全部图片编码完之后(用 `Flux2TrainingAdapter.encode_data` 计数 hook),否则 VAE/TE 还会被用到。
