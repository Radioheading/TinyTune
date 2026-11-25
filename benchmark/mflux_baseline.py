#!/usr/bin/env python3
"""Benchmark one mflux DreamBooth LoRA training run.

Runs mflux's own TrainingRunner with a config whose step count, quantization,
gradient checkpointing and low-RAM mode can be overridden, and records the wall
time of every training step (from the iterator), the setup time before the first
step, the total wall time and peak memory.

Three opt-in switches leave mflux's trainer as is and change the transformer
once it starts training (data encoded, LoRA injected): ``--bf16-linear``
makes every block linear a ``tinytune.lora.Bf16BaseLinear`` (input cast to
bf16, bf16 GEMM, custom vjp; same base weights, no quantization) instead of
mflux's fp32 GEMM on the fp32 residual stream, and ``--bf16-attention`` casts
q / k / v to bf16 at the attention (``tinytune.lora.set_bf16_attention``).
Both are numerics changes, off by default. ``--fused-elementwise`` switches on
the elementwise fusions that do not depend on int8 (the single-stream
attention read in place with q / k RMSNorm + RoPE and SwiGLU, the double
blocks' RMSNorm + RoPE and SwiGLUs, every LayerNorm + modulation and gated
residual): with ``--bf16-linear --bf16-attention`` it is the F arm of
``int8_baseline.py --fused`` without int8, the LoRA glue fused into the int8
kernels and the kept LoRA ``h``. The fused RMSNorm + RoPE rounds once, so it
is a bf16-level numerics change too; off by default.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import resource
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mflux.models.common.training.dataset.iterator import Iterator
from mflux.models.common.training.runner import TrainingRunner
from mflux.models.common.training.trainer import TrainingTrainer
from mflux.models.flux2.training_adapter.flux2_training_adapter import (
    Flux2TrainingAdapter,)
from mlx import nn
from mlx.utils import tree_flatten
from tinytune import lora
from tinytune.sched.memory import drop_weights, phys_footprint

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_SWAP_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}


def _swap_used_bytes() -> int:
    """Read the used swap size from vm.swapusage (macOS)."""
    output = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                            capture_output=True,
                            check=True).stdout.decode()
    used = output.split("used = ")[1].split()[0]
    number, unit = float(used[:-1]), used[-1]
    return int(number * _SWAP_UNITS[unit])


def _powermode() -> str:
    """Return the pmset powermode line (macOS power-mode setting)."""
    output = subprocess.run(["pmset", "-g"], capture_output=True,
                            check=False).stdout.decode()
    return next(
        (line.strip() for line in output.splitlines() if "powermode" in line),
        "")


def _on_off(value: str) -> bool:
    if value not in ("on", "off"):
        raise argparse.ArgumentTypeError("expected 'on' or 'off'")
    return value == "on"


def _quantize(value: str) -> int | None:
    if value == "none":
        return None
    if value not in ("4", "8"):
        raise argparse.ArgumentTypeError("expected 'none', '4' or '8'")
    return int(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config",
                        required=True,
                        help="Base mflux training config.")
    parser.add_argument("--data",
                        required=True,
                        help="Data directory (images + matching .txt prompts).")
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help="Training steps; must be a multiple of the image count.")
    parser.add_argument("--quantize",
                        type=_quantize,
                        default=None,
                        help="Override quantize (none/4/8).")
    parser.add_argument("--gradient-checkpointing",
                        type=_on_off,
                        default=None,
                        help="Override gradient checkpointing.")
    parser.add_argument("--low-ram",
                        type=_on_off,
                        default=None,
                        help="Override low-RAM mode.")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1,
        help="Leading steps excluded from the timed statistics.")
    parser.add_argument("--seed", type=int, help="Override the training seed.")
    parser.add_argument(
        "--sigma-grid-steps",
        type=int,
        help="Steps of the scheduler grid the training sigmas are drawn from "
        "(index uniform on it); default --steps. mflux shifts the Flux2 grid "
        "by its step count, so 500 puts the median sigma at 0.18 (#16).")
    parser.add_argument(
        "--loss-out",
        type=Path,
        help="Write per-step loss and seconds-since-start to this CSV.")
    parser.add_argument(
        "--drop-weights",
        action="store_true",
        help="After encoding the data, drop the text encoder and VAE weights.")
    parser.add_argument(
        "--bf16-linear",
        action="store_true",
        help="Block linears as bf16 GEMMs (tinytune.lora.Bf16BaseLinear).")
    parser.add_argument("--bf16-attention",
                        action="store_true",
                        help="Cast q / k / v to bf16 at the attention.")
    parser.add_argument("--fused-elementwise",
                        action="store_true",
                        help="Elementwise fusions that need no int8 (the "
                        "--fused of int8_baseline.py minus the LoRA linears).")
    parser.add_argument("--idle-s",
                        type=int,
                        default=0,
                        help="Idle sleep before loading the model.")
    parser.add_argument(
        "--gpustat",
        help="Path to tools/gpustat.sh; records for the whole run when given.")
    parser.add_argument(
        "--gpustat-sum",
        help=
        "Path to tools/gpustat_sum.py; summarizes the timed window when given.")
    parser.add_argument(
        "--tag",
        required=True,
        help="Run name used in the result and checkpoint folder.")
    parser.add_argument("--out",
                        required=True,
                        type=Path,
                        help="Result JSON path.")
    parser.add_argument("--run-root",
                        type=Path,
                        required=True,
                        help="Root directory for mflux checkpoint output.")
    return parser.parse_args()


def _make_config(args: argparse.Namespace) -> tuple[dict, int]:
    config = json.loads(Path(args.config).read_text())
    n_images = sum(1 for p in Path(args.data).iterdir()
                   if p.suffix.lower() in IMAGE_SUFFIXES)
    if n_images == 0:
        raise ValueError(f"no images in {args.data}")
    if args.steps % n_images:
        raise ValueError(
            f"steps={args.steps} is not a multiple of {n_images} images")
    config["data"] = str(Path(args.data).resolve())
    grid = args.sigma_grid_steps or args.steps
    config["steps"] = grid
    if args.seed is not None:
        config["seed"] = args.seed
    config["training_loop"]["num_epochs"] = args.steps // n_images
    config["training_loop"]["timestep_low"] = 0
    config["training_loop"]["timestep_high"] = grid
    config["checkpoint"]["output_path"] = str(args.run_root / args.tag)
    config["checkpoint"]["save_frequency"] = args.steps + 1
    # Monitoring would add validation forwards and preview generations to the
    # per-step series; the baseline is the training loop alone.
    config["monitoring"] = None
    if args.quantize is not None:
        config["quantize"] = args.quantize
    if args.gradient_checkpointing is not None:
        config["gradient_checkpointing"] = args.gradient_checkpointing
    if args.low_ram is not None:
        config["low_ram"] = args.low_ram
    return config, n_images


def _install_step_timer(events: list[float]) -> None:
    original_next = Iterator.__next__

    def timed_next(self):
        events.append(time.monotonic())
        return original_next(self)

    Iterator.__next__ = timed_next


def _install_loss_recorder(losses: list[float]) -> None:
    """Record the loss the trainer already materializes for statistics."""
    original = nn.value_and_grad

    def recording_value_and_grad(*args, **kwargs):
        step_function = original(*args, **kwargs)

        def recorded(*step_args, **step_kwargs):
            loss, grads = step_function(*step_args, **step_kwargs)
            losses.append(float(loss))
            return loss, grads

        return recorded

    nn.value_and_grad = recording_value_and_grad


def _install_weight_drop(n_images: int, info: dict) -> None:
    """Drop the text encoder and VAE once every image has been encoded."""
    original = Flux2TrainingAdapter.encode_data

    def encode_then_drop(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        info["encoded"] = info.get("encoded", 0) + 1
        if info["encoded"] == n_images:
            model = self.model()
            info["footprint_before_bytes"] = phys_footprint()
            start = time.monotonic()
            for component in (model.text_encoder, model.vae):
                drop_weights(
                    component,
                    [key for key, _ in tree_flatten(component.parameters())])
            info["drop_s"] = time.monotonic() - start
            info["footprint_after_bytes"] = phys_footprint()
        return result

    Flux2TrainingAdapter.encode_data = encode_then_drop


def _install_bf16(bf16_linear: bool, bf16_attention: bool,
                  fused_elementwise: bool) -> None:
    """Apply --bf16-linear / --bf16-attention / --fused-elementwise when mflux
    starts training."""
    train = TrainingTrainer.train

    def bf16_train(**kwargs):
        transformer = kwargs["adapter"].transformer()
        count = (lora.convert_base_linears(transformer, "bf16c")
                 if bf16_linear else 0)
        if fused_elementwise:
            # The fused attention classes take the bf16 flag, so they go first.
            lora.set_fused_single_attention(transformer, "unpack")
            lora.set_fused_double_blocks(transformer, True)
            lora.set_fused_norm_mod(transformer, True)
        lora.set_bf16_attention(transformer, bf16_attention)
        print(
            f"mflux_baseline: {count} block linears bf16c, "
            f"bf16 attention {bf16_attention}, "
            f"fused elementwise {fused_elementwise}",
            flush=True)
        return train(**kwargs)

    TrainingTrainer.train = staticmethod(bf16_train)


def _write_loss_csv(path: Path, losses: list[float], events: list[float],
                    step_times: list[float]) -> None:
    rows = ["step,t_start_s,t_end_s,step_s,loss"]
    for step, (loss, step_s) in enumerate(zip(losses, step_times), start=1):
        end_s = events[step] - events[0]
        rows.append(f"{step},{end_s - step_s:.6f},{end_s:.6f},{step_s:.6f},"
                    f"{loss:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n")


def _format_hms(wall_start: datetime.datetime, mono_start: float,
                event_mono: float) -> str:
    moment = wall_start + datetime.timedelta(seconds=event_mono - mono_start)
    return moment.strftime("%H:%M:%S.%f")[:-3]


def _step_statistics(times: list[float]) -> dict:
    return {
        "n": len(times),
        "median_s": statistics.median(times),
        "mean_s": statistics.mean(times),
        "stdev_s": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_s": min(times),
        "max_s": max(times),
    }


@contextlib.contextmanager
def _gpu_recording(gpustat: str | None, path: Path):
    """Record GPU frequency and power in the background during the run."""
    if gpustat is None:
        yield
        return
    with open(path, "w") as log:
        process = subprocess.Popen(  # pylint: disable=consider-using-with
            [gpustat, "--interval", "0.25", "--header", "--tag", path.stem],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            yield
        finally:
            process.terminate()
            process.wait()


def main(arm: dict | None = None) -> None:
    """Run and record one training run.

    ``arm`` describes a caller's own change to the model (int8_baseline.py)
    for the result JSON; without it the arm is this script's switches.
    """
    args = _parse_args()
    if arm is None:
        if args.bf16_linear or args.bf16_attention or args.fused_elementwise:
            _install_bf16(args.bf16_linear, args.bf16_attention,
                          args.fused_elementwise)
        arm = {
            "base_linears": "bf16c" if args.bf16_linear else "mflux",
            "bf16_attention": args.bf16_attention,
            "fused_elementwise": args.fused_elementwise,
        }
    else:
        assert not (args.bf16_linear or args.bf16_attention or
                    args.fused_elementwise), (
                        "the caller sets the arm; drop --bf16-linear / "
                        "--bf16-attention / --fused-elementwise")
    config, n_images = _make_config(args)
    config_path = args.out.parent / f"{args.tag}.config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=1) + "\n")

    if args.idle_s:
        time.sleep(args.idle_s)

    mx.metal.reset_peak_memory()
    swap_before = _swap_used_bytes()
    powermode = _powermode()
    events: list[float] = []
    losses: list[float] = []
    drop_info: dict = {}
    _install_step_timer(events)
    if args.loss_out:
        _install_loss_recorder(losses)
    if args.drop_weights:
        _install_weight_drop(n_images, drop_info)
    wall_start = datetime.datetime.now()
    mono_start = time.monotonic()
    with _gpu_recording(args.gpustat, args.out.parent / f"{args.tag}.gpustat"):
        TrainingRunner.train(config_path=str(config_path), resume_path=None)
        mono_end = time.monotonic()
        swap_after = _swap_used_bytes()

    step_times = [later - earlier for earlier, later in zip(events, events[1:])]
    if len(step_times) != args.steps:
        raise RuntimeError(
            f"observed {len(step_times)} step times, expected {args.steps}")
    timed = step_times[args.warmup_steps:]
    if args.loss_out:
        if len(losses) != args.steps:
            raise RuntimeError(
                f"recorded {len(losses)} losses, expected {args.steps}")
        _write_loss_csv(args.loss_out, losses, events, step_times)
    result = {
        "tag": args.tag,
        "arm": arm,
        "started_at": wall_start.isoformat(timespec="seconds"),
        "n_images": n_images,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "step_times_s": step_times,
        "timed_step_stats": _step_statistics(timed),
        "setup_s": events[0] - mono_start,
        "sum_step_times_s": sum(step_times),
        "total_s": mono_end - mono_start,
        "peak_metal_bytes": mx.metal.get_peak_memory(),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "swap_before_bytes": swap_before,
        "swap_after_bytes": swap_after,
        "powermode": powermode,
        "loss_path": str(args.loss_out) if args.loss_out else None,
        "drop_weights": drop_info if args.drop_weights else None,
        "step_window": [
            _format_hms(wall_start, mono_start, events[0]),
            _format_hms(wall_start, mono_start, events[-1])
        ],
        "timed_window": [
            _format_hms(wall_start, mono_start, events[args.warmup_steps]),
            _format_hms(wall_start, mono_start, events[-1]),
        ],
        "config_path": str(config_path),
        "mlx_version": mx.__version__,
    }
    if args.gpustat and args.gpustat_sum:
        summary = subprocess.run(
            [
                args.gpustat_sum,
                str(args.out.parent / f"{args.tag}.gpustat"),
                *result["timed_window"],
            ],
            capture_output=True,
            check=False,
        )
        result["gpu_summary_timed_window"] = {
            "rc": summary.returncode,
            "output": summary.stdout.decode().strip(),
        }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    stats = result["timed_step_stats"]
    print(f"{args.tag}: median {stats['median_s']:.3f} s/step, "
          f"mean {stats['mean_s']:.3f} s, setup {result['setup_s']:.1f} s, "
          f"total {result['total_s']:.1f} s, "
          f"peak metal {result['peak_metal_bytes'] / 1e9:.2f} GB, "
          f"peak rss {result['peak_rss_bytes'] / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
