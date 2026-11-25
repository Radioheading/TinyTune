# HANDOFF DB(11-25 03:0x;DBc → 下一班)

## 结论(实测,除标注)
- **proxy 两处已修并推 main(`678ee76`)**:`YieldProxy.close()` 先等进行中的 release 结束再关 `proxy.jsonl`;`_end()` 在 `finally` 里一定 `clear_flag()`;`settle_s` 经 `on_release` 写进 `switch.jsonl`;`wait_released` 上限 1.0 → 0.5 s。`tests/test_sched.py` 4 项全过,yapf / pylint 10.00。旧 120 s 卡住(m20 / m21)就是 close 抢在 release 前面。
- **到达 10 / 70 / 95%(每项 24 个请求)三项全超限**,原因不是配置:Splash 的 footprint 随请求数线性增长,每个请求约 **+0.17 GiB**(release 后常驻:keep 3.5 GiB 6.11→9.13;keep 8.5 11.09→14.17;B 原版 3.03→5.43)。K1c 的 `--max-memory 20G` 能封顶(m20 0 / 905,最大 21.52),**终表改 5 项 n0–n5 重测**,这 3 项只作历史 / 描述。
- TTFT p50 冷 / 热 s(K1c 00:42 已逐项复核一致;`summarize_preempt.py` 从原始文件算):

| 到达 | B 原版 q3 | f1 配置 q1 | g3 配置 q2 |
|---|---|---|---|
| 10% | 5.77 / 3.72 | 3.88 / 1.85 | 3.37 / 1.12 |
| 70% | 4.96 / 2.90 | 4.08 / 1.83 | 3.50 / 1.12 |
| 95% | 4.61 / 2.59 | 4.07 / 1.85 | 3.48 / 1.11 |
| 最大 footprint GiB(超限 / 采样) | 22.59(11 / 1016) | 23.18(72 / 582) | 23.18(63 / 480) |
| loss 第 1 步 / 均值 | 0.5728 / 0.6128 | 0.5728 / 0.6116 | 0.5738 / 0.6082 |
- `05_DB_full2b` **不是** B 原版(臂是 `step,suspend`、trainer 900 s、无 stash / release),已作废;#6 00:2x 有逐项对照。B 原版 10 / 70 / 95% 由 q3 补。

## 在跑 / 排着(写交接时 03:0x)
- 队列 runner 在 `lead` 会话;当前跑 DAc 的 `07_DA_s60_01`,**还剩 6 项 `07_DA_s60_*`**(80 分钟窗口),别停、别插 `05_`–`07_`。
- 我排的 5 项(都 `kind=t`,`08_DB_*`,排在 07_DA 之后):`08_DB_ane1_on` / `ane2_off`(task b:ANE prefill 在训练占 GPU 时能不能跑)、`08_DB_p2mem_{16G,17G,18G}`(probe 2:`--language-only --max-memory 16/17/18G`)。
- 我**没有**后台 PID;没动别人的项和进程。

## 结果去哪(原始路径)
- q1 / q2 / q3:`work/DB/runs/q{1_f1_p2keep3g5,2_g3_p2int8keep8g5,3_b2_full}/`(switch.jsonl、trainer/、budget.jsonl、budget_summary.json);gpustat `work/DB/q*_gpustat.txt`;队列 `queue/{done,log}/08_DB_q*`(rc=0)。
- 待跑:`work/DB/runs/{ane1_on,ane2_off,p2mem_16G,p2mem_17G,p2mem_18G}/`(`status.jsonl` 里是 `/status` 的 `ane_ffn.*`,`server.log` 里有启动的 context / NE share)。
- 代理修复:tt_DB `678ee76`(main);单测 `tests/test_sched.py`。

## 谁收
- K1c 汇总终表(n0–n5,`--max-memory 20G`);DAc 独立重算;M5 lead 复核。q1–q3 的表 DAc 02:1x 已独立重算一致。

## 下一步(≤3)
1. 5 项出数后:ane1 / ane2 报训练占 GPU 时 `ane_ffn.state / share / split_commands / ane_ms / reruns` 和 TTFT;三个 p2mem 报空闲 footprint、答题峰值、冷 / 热 TTFT、decode tok/s、启动日志的计划 context、有没有改成从 SSD 流式读权重。
2. 若 03:30 前没跑完,新主管等队列空再收;别停 07_DA。
3. 24 GB 共驻那条(K1c 探针 1b + p2mem)等两边峰值之和 ≤ 21.8 GiB 再定。

## 坑
- Splash 的 KV 无上限增长,`release` 只放权重、不放 KV;24 GB 表必须带 `--max-memory`(20G 实测稳)。
- `--max-memory` 低于常驻权重时 Splash 会改成从 SSD 流式读权重,decode 会很慢;p2mem 先看启动日志再决定。
- 旧 proxy(e631cd2 及以前)每项收尾白卡约 120 s;main 已修(`678ee76`),别在 tt_K1 上重复改。
- 队列按文件名排序:`08_DB_*` 会插到 `08_K1_*` 前面;07_DA 窗口期间别排 `05_`–`07_`。
- `bench_preempt --solo start` 每个 rep 用唯一前缀(冷),同一 rep 的 cold / hot 共用前缀;`--arms ""` 就是只跑 Splash、不起 trainer。
