# Coding style

Modeled on [alpa](https://github.com/alpa-projects/alpa): Google Python style, `yapf` (`.style.yapf`, based on google) and `pylint` (`.pylintrc`, copied from alpa). Run `bash format.sh` before every commit.

## Layout
```
tinytune/          # the library: small modules with one responsibility each
  ops/             # Metal kernels + MLX custom_function wrappers (int8 GEMM, flash attention bwd, fusions)
  quant.py         # quantization numerics (shared definition of W8A8G8)
  lora.py          # LoRA layers and patching of mflux / diffusers models
  sched/           # preemption: proxy, yield points, memory budget
  timer.py         # timing utilities
emulation/         # PyTorch fake-quant replica of the M5 numerics (h200)
tests/             # unit tests: every kernel vs a reference, tolerances stated
benchmark/         # benchmark scripts; one script per question, results to results/
examples/          # minimal end-to-end usage (DreamBooth LoRA)
results/           # small JSON/CSV/PNG results referenced from issues (no weights)
docs/
```

## Rules (no AI slop)
- Write the code a careful human would write: short functions, clear names, module docstring + one-line function docstrings. Comments explain *why*, never restate the code.
- No dead code, no commented-out blocks, no `_v2`/`_new`/`_final` copies — use git. No scattered one-off scripts at the top level; put a benchmark in `benchmark/` with arguments.
- No defensive boilerplate: no blanket `try/except`, no fallback paths "just in case", no prints of progress banners or emojis. Fail loudly with `assert` and a message.
- One definition of each numeric format (`tinytune/quant.py`); the M5 kernels and the h200 emulation must both cite it.
- Every kernel lands with a test in `tests/` comparing against the MLX/PyTorch reference (max abs/rel error, tolerance justified) and a benchmark in `benchmark/`.
- Commits are small and titled like alpa's (`[ops] Add flash attention backward`), body says what was measured. Reference the issue number.
- Configuration through function arguments / argparse, not module-level globals or environment variables.
