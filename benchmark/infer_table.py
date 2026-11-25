#!/usr/bin/env python3
"""Tables added to the report's inference section, recomputed from results JSON.

Reads two M5 files already on main (#19 PI7 19:0x) and prints markdown:

* ``results/edit_speed.json`` (image edit, klein-base 1024^2, 28 steps;
  #1 K2f 13:3x): per-arm medians, A / O and its pairwise range recomputed
  from the per-image totals and asserted against the stored ratios; the same
  ratio without A's first image, which overlapped a CPU render (#1 DBf 13:3x).
* ``results/infer/vae_share1024.json`` (#18 K2f 13:4x): VAE decode time and
  its share of each 1024^2 image, asserted against the stored shares.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import statistics as st
from pathlib import Path

# A's first image ran while a demo render held the CPU (#1 DBf 13:3x).
RENDER_OVERLAP = "08_K2_edit_1_AOOA"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--edit",
                        type=Path,
                        default=Path("results/edit_speed.json"))
    parser.add_argument("--vae",
                        type=Path,
                        default=Path("results/infer/vae_share1024.json"))
    parser.add_argument("--out",
                        type=Path,
                        help="Write the tables here instead of stdout.")
    return parser.parse_args()


def _close(got: float, stored: float, where: str) -> None:
    assert abs(got - stored) < 1e-9, (where, got, stored)


def table_edit(path: Path) -> None:
    """Image-edit speed, A (mflux bf16) over O (int8 inference)."""
    data = json.loads(path.read_text())
    arms = data["per_arm"]
    for arm, side in arms.items():
        phases = [p["total_s"] for p in data["phases"] if p["arm"] == arm]
        assert phases == side["total_s"], arm
        _close(st.median(phases), side["median_total_s"], f"{arm} median")
        _close(st.mean(p["mhz"] for p in data["phases"] if p["arm"] == arm),
               side["mean_mhz"], f"{arm} mhz")
    a, o = arms["A"]["total_s"], arms["O"]["total_s"]
    ratio = st.median(a) / st.median(o)
    pairs = [x / y for x, y in itertools.product(a, o)]
    stored = data["ratio_A_over_O"]
    _close(ratio, stored["median_total"], "A/O")
    _close(min(pairs), stored["range_pairs"][0], "A/O min")
    _close(max(pairs), stored["range_pairs"][1], "A/O max")
    freq = arms["O"]["mean_mhz"] / arms["A"]["mean_mhz"]
    _close(ratio / freq, stored["equal_freq_estimate"], "A/O equal freq")

    first = data["phases"][0]
    assert first["item"] == RENDER_OVERLAP and first["arm"] == "A"
    rest = [p["total_s"] for p in data["phases"][1:] if p["arm"] == "A"]
    setup = data["setup"]
    print(f"### 改图速度(`edit_speed.json`,{setup['model']},{setup['size']}², "
          f"{setup['steps']} 步;同进程 A O O A + O A A O,每臂 "
          f"{len(a)} 张;代码 `{data['commit']}`)\n")
    print("| 臂 | 每张 s(按队列顺序) | 中位 s | 每步中位 s | 循环后 s | 平均 MHz | "
          "峰值 GB |")
    print("|---|---|---|---|---|---|---|")
    for arm, side in arms.items():
        print(f"| {arm} | {' / '.join(f'{t:.2f}' for t in side['total_s'])} | "
              f"{side['median_total_s']:.2f} | {side['median_step_s']:.3f} | "
              f"{side['median_after_loop_s']:.3f} | {side['mean_mhz']:.1f} | "
              f"{side['peak_gb']:.1f} |")
    print(
        f"\nA / O = {st.median(a):.2f} / {st.median(o):.2f} = **{ratio:.3f}×**"
        f"(实测;两两范围 {min(pairs):.3f}–{max(pairs):.3f}×;等频 "
        f"{ratio / freq:.3f}×,估算)。去掉与 CPU 渲染重叠的 A 第 1 张"
        f"(`{first['item']}` {first['start']}–{first['end']},"
        f"{first['total_s']:.2f} s):A 中位 {st.median(rest):.2f} s,"
        f"A / O = {st.median(rest) / st.median(o):.3f}×。")


def table_vae(path: Path) -> None:
    """VAE decode share of a 1024^2 txt2img image per arm."""
    data = json.loads(path.read_text())
    print(f"\n### VAE 解码占单张的比例(`vae_share1024.json`,1024²,28 步;"
          f"代码 `{data['commit']}`)\n")
    print("| 臂 | 张数 | VAE 解码 s | 单张 s | VAE 占比 |")
    print("|---|---|---|---|---|")
    for arm, side in data["per_arm"].items():
        shares = [v / t for v, t in zip(side["vae_decode_s"], side["total_s"])]
        for got, stored in zip(shares, side["vae_share"]):
            _close(got, stored, f"{arm} share")
        vae, total = side["vae_decode_s"], side["total_s"]
        print(f"| {arm} | {len(shares)} | {min(vae):.2f}–{max(vae):.2f} | "
              f"{min(total):.2f}–{max(total):.2f} | "
              f"{min(shares):.2%}–{max(shares):.2%} |")
    print(f"\n判决(JSON 的 verdict):{data['verdict']}")


def main() -> None:
    args = _parse_args()
    with contextlib.ExitStack() as stack:
        if args.out:
            stack.enter_context(
                contextlib.redirect_stdout(
                    stack.enter_context(args.out.open("w"))))
        table_edit(args.edit)
        table_vae(args.vae)


if __name__ == "__main__":
    main()
