"""DA's mflux baseline run with W8A8G8 base linears (``tinytune.lora``).

Takes the same arguments and writes the same outputs as
``benchmark/mflux_baseline.py`` (per-step loss CSV, step times, gpustat,
final LoRA under ``--run-root``). The only change: when mflux enters
``TrainingTrainer.train`` (data encoded, LoRA injected), every linear in
the double- and single-stream blocks becomes an ``Int8BaseLinear``; the
LoRA branch, attention and elementwise ops stay stock unless ``--fused``
switches on every elementwise fusion (``tinytune.lora.set_fusions``) and
reads the single-stream projection in place
(``set_fused_single_attention(..., "unpack")``; same values as without it);
``--no-unpack-proj`` keeps the unpacked path off, as in the 346e117 headline
arm; ``--fused`` also keeps ``h = x @ A`` of each LoRA linear from the
forward for the backward (``tinytune.lora.set_keep_lora_h``, bit-identical),
off with ``--no-keep-lora-h``; ``--bf16-attention`` runs the attention in
bf16 (``tinytune.lora.set_bf16_attention``, a numerics change; off by
default), with or without ``--fused``;
``--lora-epilogue`` (needs ``--fused``) runs the LoRA rank-16 products in
the int8 GEMM epilogues (``tinytune.lora.set_lora_epilogue``; off by
default).
``--smooth-calib`` / ``--smooth-alpha`` turn on SmoothQuant and
``--grad-rounding stochastic`` the SR dY of #10 (both off by default). The
conversion time is printed; it falls before the first step, so it is in the
total wall time but not in the step times.

Example: python benchmark/int8_baseline.py --fused --config ... --steps 500
"""
import argparse
import sys
import time

import mflux_baseline
from mflux.models.common.training.trainer import TrainingTrainer

from tinytune import lora
from tinytune import smooth


def _quant_variants(transformer, args, train_seed):
    """``convert_base_linears`` keywords for SmoothQuant / SR dY (#10)."""
    kwargs = {}
    if args.smooth_calib:
        kwargs["smooth"] = smooth.smooth_scales_from_amax(
            lora.base_linear_weight_amax(transformer),
            smooth.load_calibration(args.smooth_calib), args.smooth_alpha)
    if args.grad_rounding == "stochastic":
        kwargs["seeds"] = lora.StepSeed(train_seed)
    return kwargs


def _install_int8_base(args):
    train = TrainingTrainer.train
    compute_loss = TrainingTrainer.compute_loss

    def int8_train(**kwargs):
        start = time.monotonic()
        transformer = kwargs["adapter"].transformer()
        variants = _quant_variants(transformer, args,
                                   kwargs["training_spec"].seed)
        count = lora.convert_base_linears(transformer, "int8", **variants)
        lora.set_fusions(transformer, args.fused)
        unpack_proj = args.fused and not args.no_unpack_proj
        if unpack_proj:
            lora.set_fused_single_attention(transformer, "unpack")
        lora.set_bf16_attention(transformer, args.bf16_attention)
        lora.set_lora_epilogue(transformer, args.lora_epilogue)
        keep_lora_h = args.fused and not args.no_keep_lora_h
        lora.set_keep_lora_h(transformer, keep_lora_h)
        lora.set_own_attention_bwd(transformer, args.own_attn_bwd)
        print(
            f"int8_baseline: {count} block linears converted in "
            f"{time.monotonic() - start:.1f} s, fusions {args.fused}, "
            f"bf16 attention {args.bf16_attention}, "
            f"LoRA epilogue {args.lora_epilogue}, "
            f"unpack proj {unpack_proj}, keep LoRA h {keep_lora_h}, "
            f"own attention bwd {args.own_attn_bwd}, "
            f"smooth {args.smooth_calib} alpha {args.smooth_alpha}, "
            f"dY rounding {args.grad_rounding}",
            flush=True)
        if "seeds" in variants:
            iterator = kwargs["training_state"].iterator

            def seeded_loss(*loss_args):
                # The SR step is mflux's iteration count when the loss is
                # built; the seed base is a graph input, nothing recompiles.
                variants["seeds"].set_step(iterator.num_iterations)
                return compute_loss(*loss_args)

            TrainingTrainer.compute_loss = staticmethod(seeded_loss)
        return train(**kwargs)

    TrainingTrainer.train = staticmethod(int8_train)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fused",
                        action="store_true",
                        help="Turn on every elementwise fusion.")
    parser.add_argument("--no-unpack-proj",
                        action="store_true",
                        help="With --fused, keep the single-stream projection "
                        "split (the 346e117 headline arm).")
    parser.add_argument("--no-keep-lora-h",
                        action="store_true",
                        help="With --fused, recompute x @ A in the LoRA "
                        "backward (before 0ae4b2b).")
    parser.add_argument("--lora-epilogue",
                        action="store_true",
                        help="LoRA products in the int8 GEMM epilogues "
                        "(needs --fused).")
    parser.add_argument("--bf16-attention",
                        action="store_true",
                        help="Run the attention in bf16.")
    parser.add_argument("--own-attn-bwd",
                        action="store_true",
                        help="Attention forward / backward of "
                        "tinytune.ops.attn_bwd (needs --fused "
                        "--bf16-attention; bf16-level numerics change).")
    parser.add_argument("--smooth-calib",
                        help="SmoothQuant: h200 calib_*.safetensors (#10).")
    parser.add_argument("--smooth-alpha", type=float, default=0.5)
    parser.add_argument("--grad-rounding",
                        choices=("nearest", "stochastic"),
                        default="nearest",
                        help="dY rounding; stochastic seeds from the "
                        "training seed, step and layer (quant.sr_seed).")
    own, rest = parser.parse_known_args()
    assert own.fused or not own.lora_epilogue, "--lora-epilogue needs --fused"
    assert own.fused or not own.no_unpack_proj, "--no-unpack-proj needs --fused"
    assert own.fused or not own.no_keep_lora_h, "--no-keep-lora-h needs --fused"
    assert not own.own_attn_bwd or (own.fused and own.bf16_attention and
                                    not own.no_unpack_proj), (
                                        "--own-attn-bwd needs --fused "
                                        "--bf16-attention (with unpack)")
    sys.argv[1:] = rest
    _install_int8_base(own)
    mflux_baseline.main(
        arm={
            "base_linears": "int8",
            "fused": own.fused,
            "bf16_attention": own.bf16_attention,
            "lora_epilogue": own.lora_epilogue,
            "unpack_proj": own.fused and not own.no_unpack_proj,
            "keep_lora_h": own.fused and not own.no_keep_lora_h,
            "smooth_calib": own.smooth_calib,
            "grad_rounding": own.grad_rounding,
        })
