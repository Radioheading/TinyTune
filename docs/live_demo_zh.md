# 现场 Demo 运行文档（5 分钟以内）

[English](live_demo.md)

本 demo 在一台 Mac 上同时做两件事：

- TinyTune 现场用隐私图片训练 FLUX.2-klein-base-4B 的 LoRA，共 500 步。
- 本地 LLM agent（Qwen3.8-27B 4-bit，Splash）随时接受提问。

提问一到，训练会在下一个 transformer block 让出 GPU，LLM 马上开始回答。训练结束后，用训练出的模型生成海报上的四类隐私图。

**必须在 M5 Max（`xingyangs-macbook-pro`）上运行。** M4 Pro 没有 int8 矩阵加速：int8 GEMM 只有 BF16 的 0.85 倍，而且注意力反向的 kernel 在 M4 上编译不过。

## 1. 流程和实测时间

| 时刻 | 讲解内容 | 屏幕上 |
|---|---|---|
| 开讲前 | — | 终端 1 启动 LLM（约 8 s 加载完） |
| 0:00 | 打开海报，讲动机 | 终端 2 开始训练：加载约 8 s，之后约 0.48 s/步，500 步共约 4 分 10 秒 |
| 讲到 preemption | 现场给 agent 提问 | 终端 3 提问：首 token 0.1–0.4 s；训练窗口打印 “dropped the current step after 0.3–0.5 s”，回答完继续训练 |
| 约 4:20 | 讲实验结果，训练结束 | 终端 2 打印 `done: 500 steps` |
| 训练一结束 | 生成海报的四类隐私图 | 终端 3 执行 `gen`，每张约 15.7 s，4 张约 65 s |
| 约 5:30 | 给助教看图 | 拷回本机打开（见第 4 节） |

彩排（12-07，M5 Max）的实测数据：

| Item | Measured |
|---|---|
| Splash load + warm-up | 7.7 s |
| Trainer model load | 8 s |
| Training speed | 0.48 s/step, loss 0.112 @250, 0.108 @500 |
| Training GPU memory | 12.7 GB |
| Ask during training: first token | 89–127 ms |
| Ask during training: step dropped after | 325–498 ms |
| Ask during training: training paused | 0.3–0.4 s |
| Image generation (LoRA, 512², 28 steps) | 15.7 s / image |

如果时间不够，`gen` 只生成两张（见第 3 节），约 32 s。

## 2. 开讲前的准备（提前 10 分钟）

在自己的电脑上打开 4 个终端标签，每个都先 `ssh wenkunh@xingyangs-macbook-pro`，然后执行下面这段环境设置：

```bash
D=/Users/Shared/dev/scratch/tt_wk_data/main_demo
export PATH=/Users/Shared/dev/scratch/tt_wk_data/main_check/.pywrap:/Users/Shared/dev/scratch/tt_wk/.venv_llm/bin:$PATH
export PYTHONPATH=$D; cd $D
RUN=$D/demo/run
```

**终端 0：占住 GPU 锁。** 这台机器是共享的，demo 期间要独占 GPU，否则别人的任务会影响计时。

```bash
source /Users/Shared/dev/scratch/inkling/tools/ilock.sh
ilock x "WK live demo"      # 打印 ILOCK x ... 就是拿到了；终端别关
# demo 结束后执行：
iunlock
```

如果打印的是 `IWAIT`，说明有组外的人正在用 GPU。等它结束，不要动别人的进程。整个 demo 大约持锁 7 分钟，比队列单项 240 s 的约定长，最好提前在组里说一声。

**终端 1：启动 LLM。**

```bash
python -u scripts/live_demo.py --run $RUN llm \
  --splash-dir /Users/Shared/dev/scratch/splash-tt-k1 \
  --llm /Users/Shared/dev/scratch/inkling/work/WB/wf/models_vision/.resolved/07d791fe010585ce319578276b39f3de3deededa185d4d6ec403e7bce9b08f12
```

看到 `LLM ready: proxy on :8153` 就好了，之后一直开着。

**预热一次（可选）。** 在终端 3 执行：

```bash
python scripts/live_demo.py --run $RUN ask --new "Say hi."
```

## 3. Demo 时依次执行的命令

**终端 2，一开始讲海报就启动训练：**

```bash
python -u scripts/live_demo.py --run $RUN train
```

默认参数：500 步，训练数据是 `demo_data/privacy512`（21 张隐私示例图，包括产品原型、家庭照、公司吉祥物和 SAMPLE 证件），`--max-items 0`（全部图片都用）。

屏幕上有一行进度条：

```
step  137/500  [########......]  0.48 s/step  loss 0.118  GPU mem 12.7 GB  yields 1
```

**终端 3，讲到 preemption 时现场提问：**

```bash
python scripts/live_demo.py --run $RUN ask --new "We are about to launch a new smart speaker. Write a one-sentence tagline for it."
python scripts/live_demo.py --run $RUN ask "Give me three short slogan options for the launch poster."
```

- 第一次提问加 `--new`，清空对话历史；之后不加，就是接着聊。
- 回答默认最多 120 个 token；想要更长，加 `--max-tokens 300`。
- 训练窗口会同时打印两行：
  - `>> LLM request: dropped the current step after … ms of work, GPU handed over`
  - `>> LLM done: training resumes (paused … s)`

  这两行就是 preemption 的现场证据。

**终端 3，训练窗口打印 `done: 500 steps` 之后生成图片：**

```bash
python -u scripts/live_demo.py --run $RUN gen --poster
```

- 用训练好的 LoRA 跑海报上那四个 prompt：产品原型、家庭照、公司吉祥物、SAMPLE 证件。
- 输出 `demo/run/images/lora_0.png` 到 `lora_3.png`。
- 只要两张的话，把 `--poster` 换成具体 prompt，例如 `gen "Studio photo of ..."`，四个 prompt 的原文在 `scripts/live_demo.py` 的 `POSTER_PROMPTS` 里。
- 不要在训练还没结束时运行 `gen`：两个任务会抢 GPU，训练会变慢。

## 4. 给助教看图

图片在共享 Mac 上。在自己电脑新开一个终端，拷回来打开：

```bash
scp 'wenkunh@xingyangs-macbook-pro:/Users/Shared/dev/scratch/tt_wk_data/main_demo/demo/run/images/lora_*.png' ~/Desktop/ && open ~/Desktop/lora_*.png
```

如果是坐在 M5 Max 前面直接操作，`gen` 加上 `--open` 就会自动打开图片。

讲解时要说清楚：这四张是**训练后的模型（base + 我们刚训练的 LoRA）**按海报的 prompt 生成的。海报原图是另一个模型（4 步蒸馏版 klein-4B）生成的。base 模型本身也会画这几类图，所以这一步展示的是 “现场训练出来的模型可以正常使用”，而不是画质比 base 更好。彩排的对比图见 `docs/demo/rehearsal_images.jpg`：三行从上到下依次是蒸馏版、base、base + LoRA。

## 5. 结束和收尾

1. 终端 1 按 Ctrl-C，Splash 会正常退出，显存释放。
2. 终端 0 执行 `iunlock`。
3. 检查没有残留进程：

   ```bash
   pgrep -fl "live_demo|server.server|tinytune.sched.trainer"
   ```

   应该没有输出。

## 6. 出问题时怎么办

| 现象 | 处理 |
|---|---|
| `ilock` 一直 `IWAIT` | 有组外用户占用 GPU。等它结束，或者直接放 demo 录屏 |
| 终端 1 报 `Splash exited` | 查看 `demo/run/server.log`；重新启动终端 1 |
| 训练报 `trainer exited` | 查看 `demo/run/trainer.log`；重新运行 `train`，它会清掉旧的状态文件 |
| 提问显示 `[no training: LLM directly]` | 训练还没开始或已经结束，这次提问没有经过 preemption，属正常情况 |
| 讲得太快，训练还没跑完 | 在终端 2 按 Ctrl-C，最近一次保存的 adapter（每 50 步存一次）会保留，直接 `gen` 即可 |
| 当天机器连不上 | 放彩排录屏，同时展示 `docs/demo/rehearsal_images.jpg` |

彩排用的是同一套命令，脚本在 `main_demo/rehearsal/rehearse2.sh`，输出在 `main_demo/rehearsal/x1/`。彩排时为了遵守队列单项 240 s 的约定，把 500 步拆成了 250 + 250 两段（用 `--checkpoint-every 250` 和 `--resume`）。现场直接一次跑完 500 步即可，不需要这两个参数。
