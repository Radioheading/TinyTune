"""DA's mflux baseline run with W8A8G8 base linears (``tinytune.lora``).

Takes the same arguments and writes the same outputs as
``benchmark/mflux_baseline.py`` (per-step loss CSV, step times, gpustat,
final LoRA under ``--run-root``). The only change: when mflux enters
``TrainingTrainer.train`` (data encoded, LoRA injected), every linear in
the double- and single-stream blocks becomes an ``Int8BaseLinear``; the
LoRA branch, attention and elementwise ops stay stock unless ``--fused``
switches on every elementwise fusion (``tinytune.lora.set_fusions``), reads
the single-stream projection in place
(``set_fused_single_attention(..., "unpack")``; same values as without it)
and keeps ``h = x @ A`` of each LoRA linear from the forward for the
backward (``tinytune.lora.set_keep_lora_h``, bit-identical).
``--bf16-attention`` runs the attention in bf16
(``tinytune.lora.set_bf16_attention``, a numerics change; off by default),
with or without ``--fused``; ``--own-attn-bwd`` (needs both) runs the
attention forward / backward of ``tinytune.ops.attn_bwd``. The conversion
time is printed; it falls before the first step, so it is in the total wall
time but not in the step times.

Example: python benchmark/int8_baseline.py --fused --config ... --steps 500
"""
import argparse
import sys
import time

import mflux_baseline
from mflux.models.common.training.trainer import TrainingTrainer

from tinytune import lora


def _install_int8_base(args):
    train = TrainingTrainer.train

    def int8_train(**kwargs):
        start = time.monotonic()
        transformer = kwargs["adapter"].transformer()
        count = lora.convert_base_linears(transformer, "int8")
        lora.set_fusions(transformer, args.fused)
        if args.fused:
            lora.set_fused_single_attention(transformer, "unpack")
        lora.set_bf16_attention(transformer, args.bf16_attention)
        lora.set_keep_lora_h(transformer, args.fused)
        lora.set_own_attention_bwd(transformer, args.own_attn_bwd)
        print(
            f"int8_baseline: {count} block linears converted in "
            f"{time.monotonic() - start:.1f} s, fusions {args.fused}, "
            f"bf16 attention {args.bf16_attention}, "
            f"own attention bwd {args.own_attn_bwd}",
            flush=True)
        return train(**kwargs)

    TrainingTrainer.train = staticmethod(int8_train)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fused",
                        action="store_true",
                        help="Turn on every elementwise fusion.")
    parser.add_argument("--bf16-attention",
                        action="store_true",
                        help="Run the attention in bf16.")
    parser.add_argument("--own-attn-bwd",
                        action="store_true",
                        help="Attention forward / backward of "
                        "tinytune.ops.attn_bwd (needs --fused "
                        "--bf16-attention; bf16-level numerics change).")
    own, rest = parser.parse_known_args()
    assert not own.own_attn_bwd or (own.fused and own.bf16_attention), (
        "--own-attn-bwd needs --fused --bf16-attention")
    sys.argv[1:] = rest
    _install_int8_base(own)
    mflux_baseline.main(
        arm={
            "base_linears": "int8",
            "fused": own.fused,
            "bf16_attention": own.bf16_attention,
            "own_attn_bwd": own.own_attn_bwd,
        })
