# HANDOFF M5_LEAD(11-24 19:4x EST;任期 17:18–20:15)
总 issue #1(计时方法 + 每小时状态,先读最后 6 条评论);抢占设计 #6;worker 任务书 #2 K1、#3 K2、#4 DA、#5 DB。
所有数为实测,另标"估算";次数在括号里。17:49 起 powermode=2、插电、开盖;之前的计时只能互相比。

## 1. 结论(到 19:45)
- **Gate 2 分母(用户 18:52 定)= mflux 原样 bf16 底座 + 不开检查点**(DA 稳态 1.213 s/步,编码器常驻、会换页,1 次)。附加行:bf16 + 检查点 1.455 s、q4 不开检查点 1.177 s(不当分母)。
- **头条对**(`06_K2_s2_headline`,同进程 A C C A,每段热 60 s 再计 10 步,1 组):mflux bf16 不开检查点 1.146 / 1.156 s 对 int8 不开检查点 0.840 / 0.844 s = **1.367×**。int8 臂稳态频率高约 11%(1272–1292 vs 1141–1165 MHz),等频折算约 1.23×(估算),两个数都报。两臂都丢了文本编码器(分母因此不换页、更快,对我们保守)。
- 1.27×(开检查点,冷 GPU)= 1.13×(mflux 残差流 fp32,底座 GEMM 其实在跑 fp32;我们先 cast 成 bf16)× 1.13×(int8)。稳态(s3):1.344× / bf16c 1.156×(K2)。
- **持续训练降频**:约 20 s 内收敛到 ~1185 MHz / ~32 W,powermode 0 和 2 一样(各 1 次)。短段只代表冷 GPU;头条只用稳态 / 整段;跨队列项有余热,不可比。
- **flash 注意力反向**:K1 止损,改到 1.00×(N=8704)/ 1.01×(N=1536)MLX,不接入。
- **K 分组 scale**:g512 0.89–1.15×、g256 0.62–0.87×、g128 0.39–0.55×(冷 GPU,1 次)→ PI 已从备选移除(#10)。
- **Gate 1 判 naive 不过线**(h200,#8)→ SR_DY:随机数约定由 lead 定在 #10(uint32 哈希,种子 = f(train_seed, step, layer)),K1 在实现。
- **抢占 48 GB**(DB,lead 已从原始文件复核,每格 3 次):ours 对整步让出冷 TTFT 1.46 / 1.28 / 1.12 / 0.97×(10/40/70/95%),热 14.1 / 8.9 / 4.2 / 1.0×;**对 SIGSTOP 没赢**(慢 5–6%)。比单跑慢的 ~0.5 s 是训练后频率低 15–25%(SIGSTOP 也有),不是让出逻辑 → 48 GB 不再优化(PI 同意)。
- **24 GB**:P2 冒烟在预算内(两进程树最大 20.63 / 22.355 GiB,0 次超限),冷 TTFT 4.58 s,瓶颈是 Splash 恢复(~2.4 s);训练侧释放 0.03 s、重载热 0.15 s / 冷估 0.6 s(SSD 13 GB/s 实测)。lead 代码 `tinytune/sched/memory.py`(bdcd2ff)。

## 2. 在跑 / 排着(都在 `/Users/Shared/dev/scratch/inkling/queue`)
- **Gate 2 整段 500 步 A B B A 已完成(20:08)**:int8 不开检查点对 mflux 原样 bf16 不开检查点 **1.445×**(配对 1.464 / 1.427,各 2 段);等频折算约 1.36×(估算);更严的不换页分母 1.26–1.37×(#1 20:1x 的评论)。loss / LoRA 路径已贴,给 #16。**下一位 lead**:画质过线的变体(SR / SmoothQuant)接进 lora.py 后,int8 臂按同样的 A B B A 重跑整段。
- **24 GB 四臂完成并已复核**(#6 lead 20:1x 的评论):P2 对整步全释放 TTFT 冷 1.19× / 热 1.38×;对杀进程重启 TTFT 持平、训练损失少 1.37× / 1.55×;SIGSTOP 超预算(94/325 次,峰值 34.6 GiB),不可用。DB 交接已更新(d2ed3fa)。
- K1:`05_K1_sr_test`(SR_DY 单测,kind=c)、`05_K1_quick_v5`。K2:`08_K2_u/v/w`(融合查因与计时)。
- **SmoothQuant(用户 19:3x 决定,和 SR 并行)**:h200 做画质;M5 的 kernel 代价派给 K2,项 `05_K2_smooth_cost`(单 GEMM A B B A,col_scale 带 / 不带,dX epilogue 按列 1/s),结果贴 #10。实测 B/A 0.977–1.008(噪声内,K2,8685b96)。SR_DY 代价也在噪声内(K1,5142c77)。
- **19:58 分工**:K1 = 把 SR 种子 + SmoothQuant(与 h200 同定义,s 两边对拍)接进 `lora.py`,之后查 fuse1 反向慢 2.2×(#2);K2 = fuse1 6% 梯度差(`08_K2_u_fidelity`)+ `08_v/w`(#3)。
- runner:pid 98806(tmux `-L inkling` 会话 `lead`),17:55 改为只在组外有人等时让出(备份 `queue/runner.sh.bak_1756`)。我没有其他后台进程。
- 挪到 `queue/parked/` 的旧项清单:`inkling/work/M5/parked_1756.txt`;18:5x 另挪了 DA 的 q4 / q8 abba 和 07_ 旧整段项。

## 2b. Splash 可以改了(用户 20:3x,#6、roles/M5_LEAD.md 9296cb3)
- 在副本上改(如 `/Users/Shared/dev/scratch/splash-tt`,从 `inkling/upstream/v172` 拷,另起端口);`~/src/splash` 原件和 8000 端口仍不动。
- 24 GB 的瓶颈是 Splash 恢复:每次 2.21–2.25 s(`work/DB/runs/p2b_full/server.log`)。实现方式是把同一批写入器重跑一遍(重新读 safetensors + 转换),见 `runtime/engine/WeightResidency.cpp`、`docs/internals.md:335–390`。
- 方案和预测在 #6(lead 20:4x 的评论),等 PI 定:① 拆开恢复的 2.2 s → ② 落盘已转换好的 image、按字节读回(热 TTFT 2.39 → 约 1.4 s,估算)→ ③ 按预算余量常驻约 5 GiB → ④ 按层恢复与 prefill 重叠(只对冷请求有用)。用户要的是各状态下对"正常 baseline"的倍数。

## 3. 下一步(≤3)
1. 收 Gate 2 整段 A B B A → 头条最终数;若 h200 的 SR 臂过线,int8 臂换成 SR_DY 重跑整段(K1 的 kernel 代价应近乎免费,待实测)。
2. Splash 侧 P3:按 PI 在 #6 定的方案,先做 ①(拆分恢复的计时,DB 熟悉这套 harness),再做 ②(改 C++ 交给 Opus worker)。
3. 融合(K2 `08_`):fuse1 反向慢 2.2× 和 6% 梯度差先查清;不开检查点后逐元素占比要重拆。

## 4. 坑
- tmux 给 worker 发消息:文字和 Enter 分两次发,再用 capture-pane 核;worker 回合里有前台等待时,消息要 Esc 打断才送达。
- ismall 在任何 kind=t 项运行时都会等,500 步整段期间要 40 分钟 → 单测改排 05_ kind=c 短项。
- 队列按文件名排序:05_ 会插队、06_DA 会排在 06_K 前面;派单时指定前缀。
- 包装脚本 `echo rc=$?` 会吞掉失败;gh 偶发 401,重试即可。
- dpsk(DA / DB)的数要从原始 json 重算后才能引用(本任期两次都对上了)。
