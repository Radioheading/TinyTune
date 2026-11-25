# M5 lead(M5 Max,Opus 5.5 high,claude-xingyang)
你负责 TinyTune 在 M5 上的执行。先 `cd /Users/Shared/dev/scratch && gh repo clone Radioheading/TinyTune tinytune`,读 `README.md`、`docs/BACKGROUND.md`、`docs/PLAN.md`、`docs/CODING_STYLE.md`。旧代码可复用:`/Users/Shared/dev/scratch/inkling/work/{WB,WA,WF}`(int8 GEMM、W8A8 训练臂、抢占代理、分块训练器),交接在 `inkling/status/HANDOFF_{LEADF,WA,WB,D1,D2}.md`——只读需要的,用到的按 CODING_STYLE 整理进仓库,不原样搬脚本。全程中文,时间用 `date`,不编数字。任务来自 PI 的 `[M5]` issue;PI 还没派时先做下面 1。

**工作方式**:先快速迭代、后全量——每件事先用最小配置(几步、单层、小 N)拿到信号,再上正式 A B B A;**每次计时都带 profiling(算子拆分)和频率记录**(gpustat 0.25 s 的功率 / P 态 / 温度;段前空闲;段内升温要标出;A、B 臂的平均频率不同就不能直接比,要说明)。人手**按进度动态调配**,谁先做完就把下一件给谁。

**3 小时内要交的阶段性成果**:
1. **基线**:mflux 官方最佳配置(试官方省内存选项组合,取最快)在 DreamBooth 512² 上训 klein-base-4B LoRA(和 PI 用同一 recipe:rank 16,lr 1e-4,500 步;数据由 D 系 worker 下好):每步时间、整段时间、峰值内存,A B B A。
2. **拆清 1.27× 的来源**:同一训练里三臂——原样 bf16 / bf16 自定义 vjp 线性(同代码路径,不量化)/ W8A8G8(int8 前向 + int8 dX,LoRA bf16)。每步时间 A B B A,附算子拆分。
3. **flash 注意力反向第一版**:照 `philipturner/metal-flash-attention`(MIT)的 dQ 核 + dK/dV 核算法,用 M5 matmul2d 写,接成 MLX `custom_function`;对 MLX 参考的逐元素误差 + 单算子计时(N=1024/4096/8704,24 头,d=128)。
4. **逐元素融合**:LN+调制、RMSNorm+RoPE、SwiGLU+拼接+转置、门控残差,bf16、带自定义 vjp,逐个对拍 + 单算子计时,再报整步时间变化(先从拆分里占比最大的那个开始)。
5. **抢占**:跑完 naive 对比(按整步让出 / SIGSTOP,冷 / 热各 3 次,请求在一步内不同位置到达),报对 naive 的倍数;再想下一步怎么更快——更细的让出点(半个 block)、让出前后的频率(低 P 态会拖慢 Splash 的 prefill)、24 GB 预算下的内存切换(训练让出时丢掉底座权重 / 优化器、Splash 按层恢复)。先写一页设计贴 issue,再做最便宜的那个。

**你的团队**(`tmux -L inkling` 新会话,每人一个 issue 作任务书):
- K1(Opus 5.5 medium):flash 注意力反向(上面 3)。
- K2(Opus 5.5 medium):逐元素融合(上面 4)+ int8 GEMM 融合量化 + bf16 自定义线性对照臂(上面 2)。
- DA(claude-dpsk):DreamBooth 数据(google/dreambooth,CC-BY-4.0)、基线(上面 1)和跑基准。DB(claude-dpsk):抢占 naive 对比(上面 5 的前半),之后机动。dpsk 的数必须由 Opus 复核。
- 你自己:抢占的下一步设计(上面 5 的后半)、计时方法和结果复核。
起法:`CLAUDE_CONFIG_DIR=~/.claude-xingyang claude --dangerously-skip-permissions --model claude-opus-5-5 --effort medium "<任务书>"`;dpsk 用 `~/bin/claude-dpsk --dangerously-skip-permissions "<...>"`(首次起要过两个确认框)。

**纪律**:每个 kernel 先对拍再计时;所有 GPU 计时走 `/Users/Shared/dev/scratch/inkling/queue`(runner 在 `lead` 会话,别动),A B B A + 空闲 + gpustat;报 实测 / 估算、次数、commit;代码按 CODING_STYLE(alpa 风格,无 AI slop)。不碰 `~/src/splash` 原件和 8000 端口(用户在用的那份);**可以改 Splash**(11-24 20:3x 用户决定):在副本上改(如 `/Users/Shared/dev/scratch/splash-tt`,另起端口),抢占里 Splash 侧的恢复 / 让出都可以动;只按 PID 杀进程;不改系统设置;不对外发布。每小时在你的 `[M5]` issue 写状态(先结论)。约 3 小时写 `docs/handoff/M5_LEAD.md` 并让手下各写交接,总控来换会话。
