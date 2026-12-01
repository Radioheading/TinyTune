"""LoRA fine-tuning of a Qwen3 LLM (mlx_lm) on TinyTune's training stack.

The same frozen-base linears as the FLUX.2 trainer (``tinytune.lora``:
W8A8G8 ``Int8BaseLinear`` and its bf16 control ``Bf16BaseLinear``), the
fused int8 + LoRA linear and the q / k RMSNorm + RoPE kernel
(``tinytune.ops.fused.norm_rope``), and the yield protocol of
``tinytune.sched`` so the trainer runs beside the local LLM server.

* ``model``: load, LoRA, base conversion, fusions.
* ``pubmedqa``: the PubMedQA (pqa_labeled) task: split, batches, accuracy.
* ``trainer``: the training process (offline runs and the preemption
  contract of ``benchmark/bench_tradeoff.py --trainer qwen``).
"""
