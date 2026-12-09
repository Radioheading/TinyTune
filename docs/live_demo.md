# Live demo (under 5 minutes)

[中文版](live_demo_zh.md)

The demo runs two things on one Mac at the same time:

- TinyTune trains a LoRA for FLUX.2-klein-base-4B on private-style images, 500 steps.
- A local LLM agent (Qwen3.8-27B 4-bit, served by Splash) answers questions at any time.

When a question arrives, training yields the GPU at the next transformer block and the LLM answers at once. After training, the trained model generates the four kinds of private images shown on the poster.

**Run it on the M5 Max (`xingyangs-macbook-pro`).** The M4 Pro has no int8 matrix acceleration: there the int8 GEMM runs at 0.85× BF16, and the attention-backward kernel does not compile.

## 1. Timeline and measured timings

| Time | Talk | On screen |
|---|---|---|
| Before the talk | — | Terminal 1 starts the LLM (loaded in about 8 s) |
| 0:00 | Poster, motivation | Terminal 2 starts training: about 8 s to load, then 0.48 s/step, about 4 min 10 s for 500 steps |
| At the preemption part | Ask the agent live | Terminal 3 asks: first token in 0.1–0.4 s; the training window prints "dropped the current step after" 0.3–0.5 s, then resumes after the answer |
| About 4:20 | Results; training finishes | Terminal 2 prints `done: 500 steps` |
| Right after training | Generate the four poster images | Terminal 3 runs `gen`: 15.7 s per image, about 65 s for four |
| About 5:30 | Show the images | Copy them to your laptop and open them (Section 4) |

Rehearsal on the M5 Max (2026-12-07):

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

If time is short, generate two images instead of four (Section 3), about 32 s.

## 2. Setup (10 minutes before)

Open four terminal tabs on your laptop. In each, `ssh wenkunh@xingyangs-macbook-pro`, then set up the environment:

```bash
D=/Users/Shared/dev/scratch/tt_wk_data/main_demo
export PATH=/Users/Shared/dev/scratch/tt_wk_data/main_check/.pywrap:/Users/Shared/dev/scratch/tt_wk/.venv_llm/bin:$PATH
export PYTHONPATH=$D; cd $D
RUN=$D/demo/run
```

**Terminal 0: take the GPU lock.** The machine is shared. Hold the GPU for the whole demo so other jobs do not affect the timings.

```bash
source /Users/Shared/dev/scratch/inkling/tools/ilock.sh
ilock x "WK live demo"      # "ILOCK x ..." means you have it; keep this terminal open
# after the demo:
iunlock
```

If it prints `IWAIT`, someone outside the group is using the GPU. Wait for them to finish and do not touch their processes. The demo holds the lock for about 7 minutes, longer than the queue's 240 s per item, so tell the group beforehand.

**Terminal 1: start the LLM.**

```bash
python -u scripts/live_demo.py --run $RUN llm \
  --splash-dir /Users/Shared/dev/scratch/splash-tt-k1 \
  --llm /Users/Shared/dev/scratch/inkling/work/WB/wf/models_vision/.resolved/07d791fe010585ce319578276b39f3de3deededa185d4d6ec403e7bce9b08f12
```

It is ready when it prints `LLM ready: proxy on :8153`. Leave it running.

**Optional warm-up**, in terminal 3:

```bash
python scripts/live_demo.py --run $RUN ask --new "Say hi."
```

## 3. Commands during the demo

**Terminal 2, as soon as you start presenting the poster:**

```bash
python -u scripts/live_demo.py --run $RUN train
```

Defaults: 500 steps on `demo_data/privacy512` (21 private-style images: product prototype, family photos, company mascot, SAMPLE ID card), using all images (`--max-items 0`).

It shows a single progress line:

```
step  137/500  [########......]  0.48 s/step  loss 0.118  GPU mem 12.7 GB  yields 1
```

**Terminal 3, at the preemption part, ask live:**

```bash
python scripts/live_demo.py --run $RUN ask --new "We are about to launch a new smart speaker. Write a one-sentence tagline for it."
python scripts/live_demo.py --run $RUN ask "Give me three short slogan options for the launch poster."
```

- `--new` starts a new chat; without it, the question continues the conversation.
- Answers are capped at 120 tokens; use `--max-tokens 300` for longer ones.
- The training window prints two lines per question, the live evidence of preemption:
  - `>> LLM request: dropped the current step after … ms of work, GPU handed over`
  - `>> LLM done: training resumes (paused … s)`

**Terminal 3, after the training window prints `done: 500 steps`:**

```bash
python -u scripts/live_demo.py --run $RUN gen --poster
```

- Runs the poster's four prompts (product prototype, family photo, company mascot, SAMPLE ID card) with the trained LoRA.
- Writes `demo/run/images/lora_0.png` to `lora_3.png`.
- For two images, replace `--poster` with the prompts themselves, e.g. `gen "Studio photo of ..."`. The four prompts are `POSTER_PROMPTS` in `scripts/live_demo.py`.
- Do not run `gen` while training is still running: both would compete for the GPU and training would slow down.

## 4. Showing the images

The images are on the shared Mac. In a new terminal on your laptop, copy and open them:

```bash
scp 'wenkunh@xingyangs-macbook-pro:/Users/Shared/dev/scratch/tt_wk_data/main_demo/demo/run/images/lora_*.png' ~/Desktop/ && open ~/Desktop/lora_*.png
```

If you are sitting at the M5 Max, add `--open` to `gen` to open the images directly.

What to say: these four images come from **the model we just trained (base + LoRA)** with the poster's prompts. The poster's images came from a different model, the 4-step distilled klein-4B. The base model can already draw these kinds of images, so this step shows that the model trained live works, not that it draws better than the base. The rehearsal comparison is in `docs/demo/rehearsal_images.jpg`; its rows, top to bottom, are distilled, base, and base + LoRA.

## 5. Shutting down

1. Press Ctrl-C in terminal 1; Splash exits cleanly and frees GPU memory.
2. Run `iunlock` in terminal 0.
3. Check that nothing is left running:

   ```bash
   pgrep -fl "live_demo|server.server|tinytune.sched.trainer"
   ```

   It should print nothing.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `ilock` keeps printing `IWAIT` | Someone outside the group holds the GPU. Wait, or play the demo video |
| Terminal 1 prints `Splash exited` | Read `demo/run/server.log`; restart terminal 1 |
| Training prints `trainer exited` | Read `demo/run/trainer.log`; run `train` again, which clears the old state files |
| A question shows `[no training: LLM directly]` | Training has not started or has finished, so the question did not go through preemption. This is expected |
| The talk is ahead of training | Press Ctrl-C in terminal 2; the last adapter (saved every 50 steps) is kept, so run `gen` right away |
| The machine is unreachable on the day | Play the demo video and show `docs/demo/rehearsal_images.jpg` |

The rehearsal used the same commands: script `main_demo/rehearsal/rehearse2.sh`, outputs in `main_demo/rehearsal/x1/`. To keep each queue item under 240 s, it split the 500 steps into 250 + 250 with `--checkpoint-every 250` and `--resume`. In the live demo, run all 500 steps at once without these flags.
