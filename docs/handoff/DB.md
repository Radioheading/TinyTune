# HANDOFF DB(11-25 23:40;M5 P3-0:Splash 从 release 恢复的 2.2 s)

## 结论(实测;本次全部在 Splash 副本上,无训练进程)
- **restore 2.25–2.28 s(6 次)= 读盘 73.7% + 分配 12.8% + 其余**:stage(读源文件+拷进 GPU staging)1,675 ms、admit+restoreMemory 291 ms、GPU 解包 445 ms(与读重叠,阻塞 wait 仅 82 ms)、CPU 转换 71 ms;writer 1,980 + admit 291 ≈ total。逐图 73 个,17.35 GB(target 15.15 + draft 1.27 + vision 0.93)。
- **`WeightSource` 用 `F_NOCACHE` 打开源文件**(`runtime/model/WeightSource.cpp:47`),热/冷页缓存 restore 与 stage 完全一致;冷页缓存用每次 restore 前读 41.66 GB 无关 blob 造(3.05 s,13.7 GB/s),不用 sudo purge。**止损成立:热读 1.675 s ≥1.5 s → P3-2 预测作废。**
- 单跑 TTFT(每次 release 后第一个请求;warm = 3,520 token 同前缀,cold = 唯一新前缀):热页缓存 warm **2.38 s**、cold **4.80 s**;冷页缓存 warm **2.36 s**、cold **4.46 s**。warm 的 TTFT ≈ restore + ~95 ms;cold 再加 ~2.2–2.5 s prefill。
- **SSD 并发 F_NOCACHE 读(同 17.35 GB,每档前造冷)**:1/2/4/8 路 = 13.38 / 13.64 / 14.30 / **18.36 GB/s**(1.296 / 1.272 / 1.213 / 0.945 s)。现在 restore 的 stage 是单流 10.4 GB/s;**并行 stage 估算可省 ~0.7 s(2.27→~1.55 s,估算,未做)**。
- 副本:`/Users/Shared/dev/scratch/splash-tt`(v172 拷贝,端口 **8141**),计时 env `SPLASH_RESTORE_TIMING=1`(默认关),diff `docs/splash_p30_restore_timing.patch`;`~/src/splash` 和 8000 没碰。

## 数在哪(原始文件全路径)
- 3+3:`work/DB/p30/{hot2,cold2}.json`、`runs/{hot2,cold2}/server.log`、`runs/{hot2,cold2}/logs/*.log`;冒烟 `runs/smoke/{server.log,logs/hot_0_warm.log}`;队列 `queue/{done,log}/08_DB_p30_{hot2,cold2}`(rc=0)。
- SSD:`work/DB/p30/ssd.json`、`runs/ssd.log`、`queue/{done,log}/08_DB_p30_ssd`(rc=0)。
- 汇总 `results/splash_restore_p30.json`;脚本 `benchmark/bench_splash_restore.py`(release→restore、TTFT、分段解析、footprint)、`benchmark/bench_ssd_parallel.py`。
- 预算采样修复:`tinytune/sched/memory.py` 的 `proc_pid_rusage` 在进程退出竞态时返回 0(原 assert 会让 BudgetSampler 崩)。

## 在跑 / 排着(写交接时)
- **队列里 5 项,均 rc 未出**:`08_DB_k1b_{base,defer_vision,defer_vd,keep8,keep16}`(splash-tt-k1,端口 8142,每项 1 次热 restore + warm/cold 前缀)。结果去 `work/DB/p30/k1b_<name>.json`、`runs/k1b_<name>/`。
- 队列 runner 在 `lead` 会话,别动;我这边没有后台 PID。头条 `07_DA_*` 跑时不要排 05/06/07,新项用 `08_DB_*`。
- 下一步(≤3):(1) 收 K1b defer/keep 的单次结果,定配置;(2) 到达 10/70/95% 的 P2+keep 行和 B 原版行(K1b 已测的单跑不重测);(3) 若时间够,做 8 路并行 stage 原型并复测 restore。

## 坑
- 解析 `[restore-timing]` 时 `image_segments` 没有 `ms` 字段,`image_write` 才有(已修)。
- cold 前缀必须**每次请求唯一**(加 `# cold prefix <trial> <ns>`),否则第二次起会命中前缀缓存。
- mincore 探测在 Python 3.9 + ctypes 下会崩(进程退出/第二次调用 SIGSEGV),已弃用;冷由 F_NOCACHE 代码和 evict 字节证明。
- `--server-env KEY=VALUE` 传 K1b 的 `SPLASH_DEFER_RESTORE=vision/`、`SPLASH_RELEASE_KEEP_BYTES=...`;server 仍用副本的 `.venv/bin/python`。
