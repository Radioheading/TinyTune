# DA handoff (M5 verification, DAe), updated 09:5x

Earlier: DAd 06:2x (24 GB table, proxy race, t512 / split / g32). This shift:
temb comparison (a) and the four demo v2 takes. All reads are the raw files;
no GPU run of mine, no queue item of mine.

## Conclusions
- **temb (a) 复核:一致**(#18 09:0x,script `benchmark/verify_temb_cmp.py`,main
  `26b9533`). h200 侧从 `inkling/work/K2/infer/block_io/temb.safetensors` 重算:
  14 张量的 dtype / shape / RMS / first4 与 `temb.json` 全等;flow_match 与 h200
  两 run 的 44 项汇总字段逐项相同,chunk 恒等式成立。M5 侧 K3e **没存向量**,我用
  checkpoint 的 6 个 bf16 权重在 CPU 上重算(transformer 的规则:bf16 timestep,
  max≤1 时 ×1000,`temb.astype(bf16)` 后进调制):temb rms_rel **0.9081 / 0.7503**
  (linear 口径)与 **0.0017 / 0.0017**(flow_match、h200),与 K3e 记录到 4 位小数
  一致;四个 bf16 量化输出差在 1–2 个 bf16 ulp(`|Δrms_rel|` ≤ 2.5e-3、
  `|Δmax_abs|` ≤ 0.12)。结论:**pipeline 两边 timestep 约定相同(1000 / 864);
  16% 来自基准脚本的 LinearScheduler(步号 0 / 14)**。lead 09:1x 收下,向量缺口不补。
- **正式 demo 四段独立核:五项全过**(#1 09:4x,script
  `benchmark/verify_demo_takes.py`,main `b5e3f27`,不用 check_take.py)。四段
  队列 rc=0 / agent_rc=0(974 / 564 / 572 / 1061 s)、500 步(k=0–499,
  `reached_max_steps`)、8/8 句与 `script_formal.json` 逐字相同、10/10 工具结果都能
  对应到模型 completion 的请求。**24_right 1982 样本峰值 21.318、24_left 3785 /
  20.962,0 超 22.355**(含收尾);48 GB 两段照实记 48.31 / 43.12 GiB。唯一例外 =
  24_left t=94.6 s 那次模型发起的 preview 返回 "preview failed"(B 原版还没存出
  adapter),tool 结果正常配对,不判故障。
- **prevmem 复核被 lead 09:1x 取消**(正式四段优先)。取消前我已从
  `inkling/work/K1/demo/prevmem.jsonl` 与队列日志核过:q8 512 / q8 256 / q4 512 =
  15.92 / 15.26 / 14.59 GiB,RSS 比 MLX 峰值高 4.3–5.0 GB(三档一致),出图 17.35 /
  9.63 / 17.83 s 与各自 tqdm 的 28 步时间差 0.3–0.6 s;第 4 个变体(q8 + 小文本
  编码器)rc=1 是 HF_HUB_OFFLINE 缺 `Qwen/Qwen3-0.6B` 缓存,与 K1e 07:0x 表一致。

## 报告素材清点:已贴 #1(10:0x)
表在 §附录,也已整张贴 #1;issue / commit 列从 8 个 issue 全文 + `git log` 核过。
缺的只有:①`preempt_final_24gb_da.json` 没有入库的重算脚本(DAd 本地算的;
`benchmark/preempt_table.py` 只把 `preempt_*.json` 渲染成表,不能从原始 run 重算
g3=n4+n6 的合并口径);②`f60_acca / s60_abccba` 没有入库的汇总脚本(JSON 的
`commit` 字段是 754ca6a,汇总口径只在 #4 01:3x 的文字里);③
`lora_in_quant_ops.json` 的 #3 04:3x 帖没写文件名(引的是 `work/K3/lq/`)。
其余文件都有生成脚本或有 issue 帖里的命令 / 原始目录。

## 数在哪(全路径)
- temb:`inkling/work/K3/temb/temb_m5.{json,log}`、`inkling/work/K2/infer/block_io/temb.{safetensors,json}`;
  复核脚本 `tt_DA/benchmark/verify_temb_cmp.py`(参数见 docstring),
  权重 `~/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/*/transformer/diffusion_pytorch_model.safetensors`。
- 四段:`inkling/work/K1/demo/rec/{48_left,48_right,24_right,24_left}/`
  (segment.jsonl、trainer/trainer.jsonl、budget.jsonl、budget_summary.json、agent.jsonl)、
  `inkling/queue/log/01_K1_rec_*.meta`;复核脚本 `tt_DA/benchmark/verify_demo_takes.py`。
- prevmem:`inkling/work/K1/demo/prevmem.{jsonl,err}`、`prevmem/<变体>.log`。

## 在跑 / 排着(都不是我的)
- 无 GPU 进程、无队列项、无后台 until 循环。队列 runner 在 lead 会话,别动;
  队列里若有 K1 / DBe / K3e 的项,不碰。
- 我本班推的 commit:`26b9533`(temb 复核脚本)、`b5e3f27`(四段复核脚本)、
  本交接。都是只读脚本,没有改 tinytune 的行为。

## 谁收 / 下一步(≤3)
1. 下一位 DA(若要补缺口):①把终表重算脚本入库(从 `work/K1/e/runs/n{0..6}_*`
   按 g3=n4+n6 重算,断言与 `preempt_final_24gb_da.json` 逐字段 0 差);②给
   f60 / s60 补汇总脚本(从 `work/DA/{f60,s60}/out/*.json` 出,断言与现存 JSON
   一致)。都只读、不占 GPU。
2. 报告 `inference_section.md` 的 (a) 段直接用 #18 的复核结论:pipeline 同口径,
   temb 相对差 0.17%;16% 是基准脚本的 LinearScheduler。
3. 其余等 M5 lead。

## 坑
- venv:`venv_mflux/bin/python` 有 numpy / safetensors / mlx;系统 python 没有。
  safetensors 的 numpy 后端不认 bf16,`mx.load` 会整文件读 7.2 GB;只读几个张量时
  按 header 的 data_offsets 手动读 `<u2` 再 `<<16`(verify_temb_cmp.py 的做法)。
- `temb_m5.json` 的调制 split 是每块 3072,不是 `size/(块数+1)`;h200 的 chunk
  顺序是 shift, scale, gate(msa 在前、mlp 在后),norm_out 是 scale, shift。
- mflux 在 `time_guidance_embed` 之后把 temb 转 bf16 再进调制/norm_out,所以那四个
  输出是 bf16;temb 本身是 fp32。CPU 复现必须做这一步,否则 max_abs 差一倍。
- 队列 meta 的文件名是 `<NN>_<ID>_<名字>.meta`,名字里 `48_left` 写作 `48left`;
  按段名找 meta 要先去掉下划线。
- `budget.jsonl` 最后样本在 stopped 前 0.01–0.15 s(采样随 stopped 停),不是之后;
  说"含收尾"要指第三段预览窗口在样本内。
- K1e 的 `agent.jsonl` 里失败 preview 的 result 只有 `{"error": "preview failed"}`,
  原始原因只在 timeline 的 `detail` 和 preview.log。

## 附录:报告素材表(草稿;issue 时间为 UTC,commit 为文件最后一次改动)
| 文件 | 内容 | issue 帖 | commit | 生成脚本 | 原始数据 / 缺 |
|---|---|---|---|---|---|
| `preempt_final_24gb.json` | 24 GB 终表(B=n0+n5, g3=n4+n6) | #6 09:0x–09:3x | 548860d | `benchmark/summarize_preempt.py`;`preempt_table.py` 只出表 | `work/K1/e/runs/n{0..6}_*` 在 |
| `preempt_final_24gb_da.json` | 独立重算,24×全字段 0 差 | #6 09:1x/#1 09:3x | a462edb | **无入库脚本** | 同上;**缺脚本** |
| `preempt_share_negative.json` | ANE prefill、p2mem 上限负结果 | #6 11:1x | ace2883 | `benchmark/summarize_share_negative.py` | `work/DB/analyze_{ane,p2m}.py` + 日志在 |
| `preempt_naive_48gb.json` | 48 GB 对 naive | #5 正文 / #6 11:2x | 2ff49d1 | `benchmark/summarize_preempt.py`(表同) | run 目录在 |
| `preempt_f1_f3.json` | f1/f3 行 | #6 05:3x | 0d90ccd | `summarize_preempt.py` | 在 |
| `preempt_pos_q1q2q3.json` | q1–q3 位置重算 | #6 05:4x | 6ad5664 | 同 summarize | 在 |
| `preempt_final5_n.json` | 5-run 初表 | #6 07:2x | 7573c4f | 同上 | 在 |
| `f60_acca.json` | 60 层 ACCA 2.320× | #4 08:5x | 10533ba | **无入库汇总脚本** | `work/DA/f60/out/f60_0{1..4}_*.json` 在;**缺脚本** |
| `s60_abccba.json` | 严分母 s60 A′/C′ 2.056×、A′/B′ 1.785× | #4 08:5x | 10533ba | 同上 | `work/DA/s60/out/s60_0{1..6}_*.json` 在;**缺脚本** |
| `lora_in_quant_ops.json` | LoRA-in-quant 单算子 3.7 ms/步,止损 | #3 04:3x(**帖里没写文件名**) | c5b7b0e | queue 项 `08_K3_lq_ops_{a,b}`(tt_K3 80194cb) | `work/K3/lq/` 在 |
| `infer/block19_m5.json` | 第 19 块逐算子与 h200 一致 | #18 10:44 | e9ff39f | `benchmark/single_block_io_m5.py` | `work/K3/blk/` + relay 的 block19 io |
| `infer/temb_m5.json` | (a) temb 三口径 | #18(我 09:0x;K3e 的帖未写文件名) | fcd53f2 | `benchmark/temb_compare_m5.py` | `work/K3/temb/` |
| `infer/t512.json` / `split1024.json` / `t1024.json` / `splice512.json` | 推理速度表 | #18 06:5x–08:3x | 10263cd | `benchmark/bench_infer.py`(queue 项) | `work/K2/infer/` + gpustat 在 |
| `infer18/scores.json` / `stats.json` | 32 prompt 画质判决 | #18 12:0x | 23ff9ad | `benchmark/infer_quality.py` | h200 图在;M5 96 张在 |
| `infer/h200_*.json` | h200 参考 RMS | #18 09:0x–09:4x | c976a1e / 1bcb374 | `infer_layer_rms.py` / `infer_single_mlp.py` | h200 路径(本机无) |
| `mflux_baseline_512.json` | 官方基线分母 | #4 正文 | b91f102 | `benchmark/mflux_baseline.py` | 21 个本地路径都在 |
| `m5_three_arm_512 / final_abccba / strict_acca / gate2_abba_recheck / fused_* / int8_* / step_split* / unpack_proj / keep_lora_h / lora_epilogue / sdpa_dtype / attn_bwd_parts` | #3 拆分与三臂 | #3 各时刻 | 见 `git log` | `benchmark/bench_*.py` | run 目录在 |

(表只列报告会用到的;`results/{gate1,gate1p,e*}` 属于画质线,已在 #16/#9 有过帖。)
