#!/usr/bin/env python3
"""Summarize a 500-step ladder: what int8 and the fusions each add.

S = mflux's trainer with every free setting (encoders offloaded, no
checkpointing, block linears as bf16 GEMMs, attention in bf16;
``mflux_baseline.py --drop-weights --bf16-linear --bf16-attention``),
I = S with the block linears W8A8G8 and nothing fused
(``int8_baseline.py --drop-weights --bf16-attention``),
F = I with every fusion, our final configuration
(``int8_baseline.py --drop-weights --fused --bf16-attention``), and
optionally C = F's command on the s60 code (754ca6a, which records no arm),
to tell a code regression of F from noise: F / C near 1 means none.
The reversed ablation SJFFJS adds J = S with the int8-free fusions
(``mflux_baseline.py --drop-weights --bf16-linear --bf16-attention
--fused-elementwise``), so S / J is the fusions and J / F the int8 GEMM.
Each --run is one 500-step segment, in --pattern order (S I F F I S,
S I F C C F I S with C, or S J F F J S). Segment records
come from ``summarize_abba._load``; the ratios S / I (int8), I / F
(fusions), S / J (fusions), J / F (int8) and S / F (total) are whole-run
wall clock (measured), paired by seed, step sum, steady state and the
equal-frequency fold (an estimate). Every run's recorded arm, step count,
seed and config is asserted, and the two factors must multiply to the
total. ``--s60`` adds S against the s60 headline's A' and F against its
C' (other session: an estimate).

Example: python3 -m benchmark.summarize_ladder --run S0.json ... \
    --s60 results/s60_abccba.json --out results/ladder60.json
    python3 -m benchmark.summarize_ladder --pattern SJFFJS --commit 2cf7198 \
    --run S0.json J0.json F0.json F1.json J1.json S1.json \
    --out results/abl60.json
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import platform
import statistics
from pathlib import Path

from benchmark import summarize_abba

PATTERNS = ("SIFFIS", "SIFCCFIS", "SJFFJS")
ARMS = {
    "S": {
        "base_linears": "bf16c",
        "bf16_attention": True
    },
    "I": {
        "base_linears": "int8",
        "fused": False,
        "bf16_attention": True,
        "lora_epilogue": False,
        "unpack_proj": False,
        "keep_lora_h": False,
        "smooth_calib": None,
        "grad_rounding": "nearest",
    },
    "F": {
        "base_linears": "int8",
        "fused": True,
        "bf16_attention": True,
        "lora_epilogue": False,
        "unpack_proj": True,
        "keep_lora_h": True,
        "smooth_calib": None,
        "grad_rounding": "nearest",
    },
}
# Reversed ablation: J = S + the fusions that do not need int8, F unchanged.
REVERSED_ARMS = {
    "S": {
        "base_linears": "bf16c",
        "bf16_attention": True,
        "fused_elementwise": False,
    },
    "J": {
        "base_linears": "bf16c",
        "bf16_attention": True,
        "fused_elementwise": True,
    },
    "F": ARMS["F"],
}
NAMES = {
    "S": "mflux bf16c 线性 + bf16 attention",
    "I": "S + int8 W8A8G8(不融合)",
    "F": "I + 全部融合(最终配置)",
    "J": "S + kernel 融合(bf16 线性,不含 int8 和 LoRA 尾段)",
    "C": "F 的命令跑 s60 代码 754ca6a(s60 C′)",
}
REVERSED_NAMES = {
    "S": "mflux bf16c 线性 + bf16 attention",
    "J": "S + kernel 融合(bf16 线性,不含 int8 和 LoRA 尾段)",
    "F": "J + int8 W8A8G8(最终配置)",
}
PAIRS = (("S", "I"), ("I", "F"), ("S", "F"))
REVERSED_PAIRS = (("S", "J"), ("J", "F"), ("S", "F"))
C_PAIR = ("F", "C")
STEPS, WARMUP = 500, 40


def _arms(pattern: str) -> dict:
    return REVERSED_ARMS if pattern == "SJFFJS" else ARMS


def _names(pattern: str) -> dict:
    return REVERSED_NAMES if pattern == "SJFFJS" else NAMES


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run",
                        action="append",
                        required=True,
                        type=Path,
                        help="Run JSON, in --pattern order; repeat.")
    parser.add_argument("--pattern", choices=PATTERNS, default=PATTERNS[0])
    parser.add_argument("--s60", type=Path, help="results/s60_abccba.json.")
    parser.add_argument("--commit", required=True, help="Code commit.")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def _comparable_config(run: dict) -> dict:
    """The run's mflux config without what differs by segment."""
    config = json.loads(Path(run["config_path"]).read_text())
    del config["seed"]
    del config["checkpoint"]["output_path"]
    return config


def _loss_record(run: dict) -> dict:
    with open(run["loss_path"], encoding="utf-8") as f:
        losses = [float(row["loss"]) for row in csv.DictReader(f)]
    assert len(losses) == STEPS, run["loss_path"]
    assert all(math.isfinite(x) for x in losses), run["loss_path"]
    return {
        "loss_first5": losses[:5],
        "loss_last100_mean": statistics.mean(losses[-100:]),
    }


def _check_runs(pattern: str, paths: list[Path]) -> list[dict]:
    """Segment records of the runs after asserting what each one ran."""
    assert len(paths) == len(pattern), f"need {len(pattern)} --run"
    runs = [json.loads(path.read_text()) for path in paths]
    configs = [_comparable_config(run) for run in runs]
    records = []
    for label, path, run, config in zip(pattern, paths, runs, configs):
        assert run.get("arm") == _arms(pattern).get(label), (path,
                                                             run.get("arm"))
        assert run["steps"] == STEPS and run["warmup_steps"] == WARMUP, path
        assert run["drop_weights"] is not None, f"{path}: encoders resident"
        assert config == configs[0], f"{path}: config differs from run 1"
        assert run["powermode"] == runs[0]["powermode"], path
        records.append({**summarize_abba._load(path), **_loss_record(run)})  # pylint: disable=protected-access
    for label in set(pattern):
        seeds = sorted(
            r["seed"] for l, r in zip(pattern, records) if l == label)
        assert seeds == [0, 1], (label, seeds)
    assert configs[0]["gradient_checkpointing"] is False
    assert configs[0].get("quantize") is None
    return records


def _arm(pattern: str, records: list[dict], label: str) -> dict:
    group = [r for l, r in zip(pattern, records) if l == label]
    return {
        "name":
            _names(pattern)[label],
        "flags":
            _arms(pattern).get(label),
        "segments":
            group,
        "mean_total_s":
            statistics.mean(r["total_s"] for r in group),
        "mean_sum_step_s":
            statistics.mean(r["sum_step_s"] for r in group),
        "mean_steady_median_s":
            statistics.mean(r["steady_median_s"] for r in group),
        "mean_mhz":
            statistics.mean(r["mhz"] for r in group),
        "max_peak_metal_gb":
            max(r["peak_metal_gb"] for r in group),
    }


def _ratio(arms: dict, num: str, den: str) -> dict:
    """``num`` / ``den`` time ratios: how much faster ``den`` is."""
    a, b = arms[num], arms[den]
    by_seed = {r["seed"]: r["total_s"] for r in b["segments"]}
    total = a["mean_total_s"] / b["mean_total_s"]
    frequency = b["mean_mhz"] / a["mean_mhz"]
    return {
        "total_ratio": total,
        "paired_total_ratios": [
            r["total_s"] / by_seed[r["seed"]]
            for r in sorted(a["segments"], key=lambda r: r["seed"])
        ],
        "sum_step_ratio": a["mean_sum_step_s"] / b["mean_sum_step_s"],
        "steady_ratio": a["mean_steady_median_s"] / b["mean_steady_median_s"],
        "frequency_ratio": frequency,
        "equal_frequency_ratio": total / frequency,
    }


def _versus_s60(arms: dict, path: Path) -> dict:
    """S against the s60 A' and F against its C' (cross-session)."""
    s60 = json.loads(path.read_text())
    out = {"source": str(path), "kind": "估算(跨组,不同时段)"}
    for ours, theirs in (("S", "A"), ("F", "C")):
        other = s60["arms"][theirs]
        out[f"{theirs}_over_{ours}"] = {
            "s60_arm":
                other["name"],
            "total_ratio":
                other["mean_total_s"] / arms[ours]["mean_total_s"],
            "steady_ratio":
                other["mean_steady_median_s"] /
                arms[ours]["mean_steady_median_s"],
            "s60_mean_total_s":
                other["mean_total_s"],
            "s60_mean_steady_median_s":
                other["mean_steady_median_s"],
            "s60_mean_mhz":
                other["mean_mhz"],
        }
    return out


def _print(pattern: str, records: list[dict], arms: dict, ratios: dict,
           versus: dict | None) -> None:
    print("| 段 | 臂 | 种子 | 整段墙钟 s | 稳态 s/步 | MHz | 峰值 GB | "
          "swap 增量 MB | 前 5 步 loss |")
    print("|---|---|---|---|---|---|---|---|---|")
    for i, (label, r) in enumerate(zip(pattern, records), start=1):
        first = " ".join(f"{x:.4f}" for x in r["loss_first5"])
        print(f"| {i} | {label} | {r['seed']} | {r['total_s']:.2f} | "
              f"{r['steady_median_s']:.3f} | {r['mhz']:.0f} | "
              f"{r['peak_metal_gb']:.1f} | {r['swap_delta_mb']:+.0f} | "
              f"{first} |")
    print()
    print("| 对比 | 整段(实测) | 配对 种子 0 / 1 | 500 步之和 | 稳态 | "
          "平均 MHz 左臂 / 右臂 | 等频(估算) |")
    print("|---|---|---|---|---|---|---|")
    for key, r in ratios.items():
        num, den = key.split("/")
        paired = " / ".join(f"{x:.3f}" for x in r["paired_total_ratios"])
        print(f"| {num} / {den} | {r['total_ratio']:.3f}× | {paired} | "
              f"{r['sum_step_ratio']:.3f}× | {r['steady_ratio']:.3f}× | "
              f"{arms[num]['mean_mhz']:.1f} / {arms[den]['mean_mhz']:.1f} | "
              f"{r['equal_frequency_ratio']:.3f}× |")
    if versus:
        for key in ("A_over_S", "C_over_F"):
            v = versus[key]
            print(f"- s60 {key.replace('_over_', ' / ')}(估算,跨组):整段 "
                  f"{v['total_ratio']:.3f}×,稳态 {v['steady_ratio']:.3f}×"
                  f"(s60 {v['s60_mean_total_s']:.2f} s、"
                  f"{v['s60_mean_steady_median_s']:.3f} s/步)")


def main() -> None:
    args = _parse_args()
    records = _check_runs(args.pattern, args.run)
    labels = sorted(set(args.pattern), key="SJIFC".index)
    arms = {label: _arm(args.pattern, records, label) for label in labels}
    if args.pattern == "SJFFJS":
        pairs = REVERSED_PAIRS
    else:
        pairs = PAIRS + ((C_PAIR,) if "C" in arms else ())
    ratios = {f"{n}/{d}": _ratio(arms, n, d) for n, d in pairs}
    first, second = pairs[0], pairs[1]
    for key in ("total_ratio", "sum_step_ratio", "steady_ratio"):
        chained = (ratios[f"{first[0]}/{first[1]}"][key] *
                   ratios[f"{second[0]}/{second[1]}"][key])
        assert math.isclose(chained, ratios["S/F"][key], rel_tol=1e-12), key
    versus = _versus_s60(arms, args.s60) if args.s60 else None
    _print(args.pattern, records, arms, ratios, versus)
    result = {
        "generated_at":
            datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit":
            args.commit,
        "platform":
            platform.platform(),
        "pattern":
            args.pattern,
        "runs": [str(p.resolve()) for p in args.run],
        "arms":
            arms,
        "ratios":
            ratios,
        "versus_s60":
            versus,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
