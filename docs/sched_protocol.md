# Scheduling protocol

How the GPU is handed between the local LLM (Splash) and the background jobs
(LoRA trainer, image generator). The request proxy and the flag / ack files
are in `tinytune/sched/` (`YieldProxy`, `YieldGate`, `MultiGate`); this file
describes where each job stops and what stopping costs. Other sections (the
trainer, memory budget) are to be added by their owners.

## Image generator (FLUX.2 klein, #1)

`tinytune/sched/denoise.py` (`DenoiseYield`) patches one mflux `Flux2Klein`
instance; mflux itself is not changed. The generator watches the same
`REQ_FLAG` as the trainer: the proxy raises it when a chat request arrives,
the generator stops at its next yield point, writes the ack, and resumes
where it stopped when the flag clears. A pause does not change the image
(`benchmark/check_denoise_yield.py`: bit-identical with and without pauses,
in both `step` and `block`). `block` is not bit-identical to the compiled
path: at 512^2, 8 steps, the pixels differ by 1.8 / 255 on average (max 95).

| mode | yield point | predict | wait for ack |
|---|---|---|---|
| `none` | none; the request shares the GPU | compiled | - |
| `step` | before each denoising step | compiled (`mx.compile`) | rest of the current step (up to ~2.1 s at 1024^2) |
| `block` | after each transformer block of both CFG passes (50 per step) | uncompiled, each block evaluated | <= 0.045 s |

A compiled function cannot be evaluated in the middle of its graph, so
`block` runs mflux's CFG predict uncompiled (`cfg_predict`) and evaluates
every block output before checking the flag. `on_yield` / `on_resume` run
around every pause (e.g. to drop the transformer weights while the LLM
answers); only `block` should drop weights, since the compiled predict of
`step` may keep references to the old arrays.

Use `block`. Measured on the M5 Max (48 GB), 1024^2, 28 steps, q8 + LoRA,
Qwen3.8-27B-4bit with a ~3.5k-token prompt, 3 cold + 3 warm requests per
cell, 14 runs `08_K3_img_{11,12,20..31}`; numbers in #1 (K3g 15:5x,
`benchmark/summarize_image_yield.py`, independently recounted by
`benchmark/verify_image_yield.py`):

| | none | step | block | LLM alone |
|---|---|---|---|---|
| cold TTFT p50, s | 6.28-6.34 | 4.47 -> 2.67 (early -> late arrival) | 2.55-2.63 | 2.01 |
| warm TTFT p50, s | 0.22-0.31 | 2.05 -> 0.22 | 0.090-0.109 | 0.079 |
| generator time lost per request, s (cold / warm) | 4.0-4.1 / 1.3-1.6 | 3.6-3.8 / 1.1-1.3 | 3.6-3.8 / 1.0-1.2 | - |
| step time without requests | 2.117 s | 2.117 s | 2.271 s (+7.3%) | - |

- `block` makes the chat independent of where in a step the request lands;
  `step` is worse than sharing the GPU for warm requests that arrive early
  in a step.
- The generator loses about one request service time per request in every
  mode: yielding moves the cost from the chat to the image, it does not add
  to it.
- The +7.3% per step of `block` is the price of dropping `mx.compile` and of
  50 synchronizations per step. A hybrid (compiled steps, split into blocks
  only once the flag is up) was planned for a cost above 10% and is not
  needed.
- Peak footprint of the generator process over two images: 21.5 GiB
  compiled, 16.7 GiB `block` (cause not verified).
