# HANDOFF DB(11-25 00:10;M5 P3-0 Splash 恢复 + K1b 单跑)

## 结论(实测)
- **P3-0(我们的副本)**:restore 2.25–2.28 s = 读盘 73.7%(stage 1,675 ms)+ 分配 12.8%(291 ms)+ CPU 转换 71 ms;GPU 445 ms 与读重叠(阻塞 wait 82 ms)。73 个 image、17.35 GB。`WeightSource` 用 `F_NOCACHE`;热/冷页缓存 restore 一致(冷 = 每次前读 41.66 GB 无关 blob,3.05 s)。**止损成立:P3-2 预测作废。**
- 单跑 TTFT(热页缓存,warm 3,520 token 同前缀 / 唯一新前缀):**2.38 / 4.80 s**;冷页缓存 **2.36 / 4.46 s**。warm ≈ restore + 95 ms;cold 再加 ~2.2–2.5 s prefill。
- **SSD 并发(1/2/4/8 路,17.35 GB)**:13.38 / 13.64 / 14.30 / 18.36 GB/s。**8 路这一档很可能页缓存没清干净**(K1b 23:34:读 41.66 GB 挤不掉 48 GiB 里的模型页;F_NOCACHE 只是不新增缓存,已缓存页照样命中)。K1b 的读模式实测冷读上限 ≈13 GB/s,17.35 GB 至少 1.33 s;现在 stage 1.62–1.68 s,**并行只值 ~0.3 s**,不是 0.7 s。
- **K1b 单跑(splash-tt-k1,端口 8142,1 次热 restore+warm/cold 前缀;页缓存半热,base restore 1.81 s,不能和我们的 2.26 s 直接比)**:

| 配置 | restore s | TTFT warm / cold s | 备注 |
|---|---:|---:|---|
| base | 1.815 / 1.792 | 1.908 / 4.684 | — |
| `SPLASH_DEFER_RESTORE=vision/` | 1.663 / 1.674 | 1.765 / 4.206 | deferred 0.06 s |
| `SPLASH_DEFER_RESTORE=vision/,draft/` | 1.444 | warm 请求失败(无 TTFT),第二次 restore 无记录 | **不要用**,待查 |
| `SPLASH_RELEASE_KEEP_BYTES=8e9` | 0.939 / 0.932 | 1.040 / 3.479 | 释放后 footprint 18.5 GiB(采样在 release 返回后立刻做,尚未落定) |
| `SPLASH_RELEASE_KEEP_BYTES=16e9` | 0.150 / 0.148 | 0.250 / 2.759 | 释放后 footprint 19.7 GiB,24 GB 预算下不可与训练共存 |

## 数在哪(原始文件全路径)
- P3-0:`work/DB/p30/{hot2,cold2}.json`、`runs/{hot2,cold2}/server.log`、`runs/{hot2,cold2}/logs/*.log`;冒烟 `runs/smoke/`;SSD `ssd.json`、`runs/ssd.log`;K1b `k1b_{base,defer_vision,defer_vd,keep8,keep16}.json`、`runs/k1b_*/`。
- 队列(全 rc=0):`queue/{done,log}/08_DB_p30_{hot2,cold2,ssd}`、`08_DB_k1b_{base,defer_vision,defer_vd,keep8,keep16}`。
- 汇总 `results/splash_restore_p30.json`;脚本 `benchmark/bench_splash_restore.py`、`benchmark/bench_ssd_parallel.py`;副本 diff `docs/splash_p30_restore_timing.patch`。
- budget 采样修复:`tinytune/sched/memory.py` 的 `proc_pid_rusage` 失败(进程恰好退出)返回 0,不再 assert。

## 在跑 / 排着(写交接时)
- **我的队列项全部跑完,没有后台 PID,也没有新排的项。** 队列 runner 在 lead 会话;现在跑 `08_K1_g4_bint8keep8g5`。
- **代理 settle(K1b `tt_K1` da715d0)**:同意合并。它把等待放在 `_release_upstream` 里、`clear_flag()` 之前,用 `--release-settle-gib` 指定最小下降量(默认 0),`llm_release.settle_s` 目前只写 **proxy.jsonl**,没进 switch.jsonl;合并时补一个回调把 `settle_s` 也写 switch.jsonl,并把 `min_drop` 按每行实际释放量设(keep 3.5 → 4 GiB;keep 8.5 → 4 GiB 也可以)。

## 下一步(≤3)
1. 合并 da715d0 到 tt_DB(注意和 memory.py 的 return-0 冲突),把 settle_s 写进 switch.jsonl,让 K1b 重跑 e7/e6。
2. 补到达 10 / 70 / 95% 的 P2 + keep(主配置)和 B 原版行;K1b 已测的单跑不重测。
3. 若再测 SSD 并发:每档前读 >48 GB(或打乱档序),确认 8 路是否真到 18 GB/s;否则按 13 GB/s 上限算。

## 坑
- `F_NOCACHE` **不绕过已在页缓存里的页**;我们的“冷”只读了 41.66 GB,48 GiB 机器可能残留模型页,热/冷判定要看页数或读更多。
- cold 前缀必须每次唯一(`# cold prefix <trial> <ns>`),否则第二次起命中前缀缓存。
- 解析 `[restore-timing]`:分段在 `image_segments`(无 `ms`),单图总时长在 `image_write`。
- mincore 在 Python 3.9+ctypes 下会 SIGSEGV,已弃用;端口 8141(我们的副本)/8142(K1b),8000 和原件不碰。
