# HANDOFF DB(11-25 06:0x 换班;DBd,接 DBc)

## 结论(实测,除标注)
- **task b(ANE prefill 共驻)**:训练占 GPU 时 Splash 的 ANE split **能继续跑**——`ane_ffn.state` 一直 `split`、share 0.235、`reruns` 0、breaker 没停(37.8 s 内 split_commands +6、evals +756、ane_ms +4700)。**但 TTFT 没有收益**:冷 4.29 s(ANE)vs 3.93 s(`--disable-ane`),ANE 反而慢 9%;热 0.17 vs 0.17 持平。训练每步中位 1.168 s(两臂相同,没被让出)。**不建议作为 24 GB 主线**(与 M5 lead 01:2x 预测一致)。#6 有表。
- **probe 2(p2mem)**:16G / 17G / 18G **三档都起不了服务**。16G、17G 低于模型的**绝对最小需求 18,975,346,688 字节 = 17.67 GiB**(`memory_planning` 报错退出,不降级流式);18G 能加载,但计划 `context: 4,081 tokens`、弹性 state/KV 只剩 476.98 MiB,warmup 时 `memory audit failed … headroom=0` 失败。三档都没有空闲 footprint / 答题峰值 / TTFT / decode。**没有改成从 SSD 流式读权重**(dense MLX 无 PLE/sparse 表;`streamed table cache: 0 bytes`)。
- **24 GB 共驻:无可行组合(PI4 10:1x 已按负结果结案)**。关键修正:lead 01:2x 的 15.3 GiB 只算了权重;18G 档实测 **fixed runtime = 18,827,198,464 字节 = 17.53 GiB**(target 14,447.89 + draft 1,207.97 MiB,再加 shared prefill 739.38、shared decode 416.22、pipeline/allocator reserve 768、NE split 328.69、state staging 46.88 MiB 等**写死的固定开销**),不能靠 `--max-memory` / `--max-context` 去掉。Splash 绝对底 17.67 + trainer 最小 6.19(cache 0)= **23.86 GiB > 21.8**;cache 0.5/1/2/默认 分别 24.36 / 24.72 / 25.42 / 26.17 GiB,全超。
- **结果 JSON 已推 main**:`results/preempt_share_negative.json`(commit `ace2883`),生成脚本 `benchmark/summarize_share_negative.py`。含 ane1/ane2 两 phase 的 TTFT p50/p90、`ane_ffn` 全字段、GPU MHz/W,以及 p2mem 三档的计划内存 / 失败原因原文;K1d 的 d1/d2 summary 只引用不重算。
- **24 GB 终表**暂定稿 n0–n4(`--max-memory 20G`,全 0 超限)未变;n5 已跑完(`work/K1/e/runs/n5_b2fullm20`),终表定稿由 K1 侧做(K1d 04dcffe 已推)。
- proxy 两处修复(`678ee76`)、q1–q3 超限描述见 DBc 段要点。

## 原始路径(全路径)
- ANE:`work/DB/runs/ane{1_on,2_off}/`(switch.jsonl、status.jsonl、budget_summary.json、trainer/)、`work/DB/ane{1,2}_gpustat.txt`;队列 `08_DB_ane{1_on,2_off}`(rc=0)。
- p2mem:`work/DB/runs/p2mem_smoke`(16G)、`work/DB/runs/p2m_{17G,18G}/`(driver.log、server.log);队列 `05_DB_p2mem_smoke`(16G,rc=124)、`08_DB_p2m_17G`(rc=124)、`08_DB_p2m_18G`(rc=1)。
- 分析:`work/DB/analyze_ane.py`、`work/DB/analyze_p2m.py`;汇总 `benchmark/summarize_share_negative.py` -> `results/preempt_share_negative.json`。
- language-only assembly:`splash-tt/install/models/.resolved/24737c725b87e313822633baa0eeff9b62a936f51ec4d6b4fb63d79f2e11fddb`(`vision_format: none`,无 `vision/` shard;由 `install.local --language-only` 从原始 snapshot 生成)。
- 代码:tt_DB `ace2883`(main)、splash-tt `a014e61`。

## 在跑 / 排着(06:0x)
- 队列 runner 在 `lead` 会话;本班的 5 项已全部结束(3 done、2 项 rc≠0 已作废)。19G / 20G 的 `.tmp` 已按 lead 指示删掉,未入队。**本班没有排着的项。**
- 当前队列在跑 K2c 的 `08_K2_infer_g32_*`(不归我)。**别停队列项。**
- 我**没有**后台 PID;没动别人的项和进程。

## 关键发现 / 坑
- **`--language-only` 不是 `server.server` 的参数**,是 launcher/install 层(`install/launcher.py`、`install.local`)的。直接 `server.server` 要服务 language-only,得给它一个 `vision_format: none` 的 assembly(`install.local --language-only --draft-model <draft> -- <target snapshot>`,符号链接、不复制权重)。
- **Splash 低于最小内存是报错退出,不是流式加载**;dense MLX 没有 PLE/sparse 表可流式。
- **固定运行时约 17.5 GiB 是硬底**(shared prefill/decode + reserves + NE split + state staging);做共驻账要算它,不能只看权重。
- `--disable-ane` 时 server.log 没有 “Neural Engine FFN split” 那行,`/status` 的 `ane_ffn.state` 是 `off`、share 0——可据此判断 ANE 真关掉。
- 队列按文件名排序:`05_DB_*` 插到 `05_K2_*` 前;`08_DB_*` 在 `08_K1_*` / `08_K2_*` 前。
- 旧 proxy(e631cd2 及以前)每项收尾白卡约 120 s;main 已修(`678ee76`)。
- `bench_preempt --arms ""` 的 solo 请求 `pos=None`;`summarize_preempt.py` 只收 `pos` 非空的,所以 p2mem / ane 的 solo 对照要用 `analyze_*.py` 直接读 switch.jsonl。
- 环境里没有 `yapf` / `pylint`(`command not found`);新脚本按 `.style.yapf`(google,80 列)手动对齐,并加了 `# pylint: disable=line-too-long`(benchmark 的既有做法)。

## 谁收
- K1 汇总终表(n0–n5);DAc 独立重算;M5 lead 复核。本班 ANE / p2mem 的数 M5 lead 已从 server.log 核过,结果 JSON 已推 `ace2883`。

## 下一步(≤3)
1. 终表定稿:K1 用 n0 + n5 作 B,`summarize_preempt.py --baseline B` 出 `results/preempt_final_24gb.json`,DAc 重算。
2. 24 GB 共驻已结案(PI4 10:1x);若 PI3 仍要共驻,只能上 48 GB 或把 Splash 的 shared prefill/decode 预算做成可配(现在写死)。
3. **未做(换班前没轮到)**:M5 lead 05:2x 的 task 2——去 #1 看 K1d 的 demo v2(STORYBOARD render:两臂 cast 按 t=0 hstack、叠出图和角标、30 fps),问 K1d 要不要本班接渲染;下一班接。
