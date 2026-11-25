"""DA's mflux baseline run with W8A8G8 base linears (``tinytune.lora``).

Takes the same arguments and writes the same outputs as
``benchmark/mflux_baseline.py`` (per-step loss CSV, step times, gpustat,
final LoRA under ``--run-root``). The only change: when mflux enters
``TrainingTrainer.train`` (data encoded, LoRA injected), every linear in
the double- and single-stream blocks becomes an ``Int8BaseLinear``; the
LoRA branch, attention and elementwise ops stay stock unless ``--fused``
switches on every elementwise fusion (``tinytune.lora.set_fusions``). The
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


def _install_int8_base(fused):
    train = TrainingTrainer.train

    def int8_train(**kwargs):
        start = time.monotonic()
        transformer = kwargs["adapter"].transformer()
        count = lora.convert_base_linears(transformer, "int8")
        lora.set_fusions(transformer, fused)
        print(
            f"int8_baseline: {count} block linears converted in "
            f"{time.monotonic() - start:.1f} s, fusions {fused}",
            flush=True)
        return train(**kwargs)

    TrainingTrainer.train = staticmethod(int8_train)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fused",
                        action="store_true",
                        help="Turn on every elementwise fusion.")
    own, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    _install_int8_base(own.fused)
    mflux_baseline.main()
