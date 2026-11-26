#!/usr/bin/env python3
"""Tables of the report's training-speed section, recomputed from results JSON.

Reads M5 measurements already on main (#19 task book, PI6 14:4x) and prints
the markdown tables of ``results/report/speed_section.md``. No new timing:

* 500-step wall clock: the headline reversed ablation ``abl60`` (strong
  baseline S, + fusions J, + int8 F; S / J x J / F = S / F asserted), the
  attention-backward arm O against F (``k4_own_attn_bwd_full``), the earlier
  ladder ``ladder60`` as a retest (S / I x I / F = S / F asserted;
  ``ladder60_g1_noisy`` is the discarded first group), ``s60_abccba`` as the
  comparison on mflux's default numerics (fp32 GEMM, fp32 attention),
  ``f60_acca`` mflux's resident default as a footnote, ``final_abccba`` /
  ``strict_acca`` / ``gate2_abba_recheck`` for the old 100-layer config: each
  arm's means and every stored ratio are recomputed from the segments and
  asserted equal.
* Denominator choice (``mflux_baseline_512``): mflux's own options, steady
  state, powermode 2.
* Same-process steady-state ablations (``m5_three_arm_512``, ``fused_ops``,
  ``fused_step``, ``unpack_proj``, ``keep_lora_h``): stored speedups
  recomputed from the phase medians.
* Per-step split of F at 60 layers (``step_split60_F``), of the old int8 arm
  and kernel-level numbers (``step_split*``,
  ``int8_parts``, ``m5_three_arm_512`` split, ``sdpa_dtype``).
* Negative results (``flash_attn_bwd``, ``lora_in_quant_ops``,
  ``lora_epilogue``, ``step_split`` one-eval, ``attn_bwd_parts``,
  ``int8_group_cost``, ``int8_tile_sweep``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics as st
from pathlib import Path

# Headline reversed ablation (#1 M5 lead 17:2x; goal_tonight 11-26).
REVERSED = {
    "S": "S = mflux + bf16 线性 + bf16 attention",
    "J": "J = S + kernel 融合(不含 int8)",
    "F": "F = J + int8 W8A8G8(最终配置)",
}
REVERSED_ROWS = (
    ("**S / F(头条)**", "S", "F"),
    ("S / J(kernel 融合)", "S", "J"),
    ("J / F(int8 W8A8G8)", "J", "F"),
)

# Attention backward (K4, fused S dP), an extra row above F.
ATTN = {"F": "F", "O": "F + 自写注意力反向"}

# Earlier ladder, now a retest in the appendix (#19 PI6 16:5x, PI7 19:0x;
# numbers judged PI6 17:4x).
LADDER = {
    "S": "S = mflux + bf16 线性 + bf16 attention",
    "I": "I = S + int8 W8A8G8",
    "F": "F = I + 全部融合",
    "C": "C = F 的命令跑 s60 代码 `754ca6a`",
}
LADDER_ROWS = (
    ("**S / F**", "S", "F"),
    ("S / I(int8 W8A8G8)", "S", "I"),
    ("I / F(融合)", "I", "F"),
    ("F / C(有无代码回退)", "F", "C"),
)

# Arm labels used in the section (#1 M5 lead 02:5x / 03:3x, #4 DAc 03:40).
# Headline wording: both sides offload the text encoder (+ VAE) after the
# prompts are encoded (#19 PI6 15:4x); f60 is mflux's resident default.
S60 = {
    "A": "A′ mflux bf16 gc0",
    "B": "B′ int8 `--fused`",
    "C": "C′ int8 `--fused --bf16-attention`",
}
F60 = {
    "A": "A mflux bf16 gc0,编码器常驻",
    "C": "C* int8 `--fused --bf16-attention`,编码器常驻",
}

# Short names of the fused_step arms (descriptions in fused_step.json "arms").
FUSED_ARMS = {
    "G": "F + 双流 q/k norm_rope + FF SwiGLU(F = int8 + 单流两个融合)",
    "H": "G + LN 调制 + 门控残差(全部逐元素融合)",
    "I": "H + bf16 attention",
    "J": "H + 线性胶水并进 int8 kernel(= `--fused`)",
    "M": "J + bf16 attention(= `--fused --bf16-attention`)",
}

SPLIT_NAMES = {
    "int8_fwd": "int8 前向 GEMM(含量化)",
    "int8_dx": "int8 dX GEMM(含量化)",
    "attn_bwd": "attention 反向(MLX bf16 SDPA)",
    "lora": "LoRA 支路(bf16)",
    "elementwise": "其余逐元素(已融合后)",
    "attn_fwd": "attention 前向",
    "optimizer": "AdamW",
    "unclassified": "未归类(整步 − 各类之和)",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results",
                        type=Path,
                        default=Path("results"),
                        help="Directory holding the M5 JSON files.")
    parser.add_argument("--out",
                        type=Path,
                        help="Write the tables here instead of stdout.")
    return parser.parse_args()


def _load(root: Path, name: str) -> dict:
    return json.loads((root / f"{name}.json").read_text())


def _close(got: float, stored: float, where: str) -> None:
    assert abs(got - stored) < 1e-9, (where, got, stored)


def _x(value: float) -> str:
    return f"{value:.3f}×"


def abba_ratios(data: dict, base: str, arm: str) -> dict:
    """Base over arm: means of segment totals / step sums / steady medians."""
    a, b = data["arms"][base], data["arms"][arm]
    for side in (a, b):
        segs = side["segments"]
        _close(st.mean(s["total_s"] for s in segs), side["mean_total_s"],
               "total")
        _close(st.mean(s["sum_step_s"] for s in segs), side["mean_sum_step_s"],
               "sum_step")
        _close(st.mean(s["steady_median_s"] for s in segs),
               side["mean_steady_median_s"], "steady")
        _close(st.mean(s["mhz"] for s in segs), side["mean_mhz"], "mhz")
    total = a["mean_total_s"] / b["mean_total_s"]
    freq = b["mean_mhz"] / a["mean_mhz"]
    # Segments pair by seed (seed 0 with seed 0), as summarize_abba.py does.
    paired = [
        sa["total_s"] / sb["total_s"]
        for sa, sb in zip(sorted(a["segments"], key=lambda s: s["seed"]),
                          sorted(b["segments"], key=lambda s: s["seed"]))
    ]
    return {
        "total_ratio": total,
        "paired_total_ratios": paired,
        "sum_step_ratio": a["mean_sum_step_s"] / b["mean_sum_step_s"],
        "steady_ratio": a["mean_steady_median_s"] / b["mean_steady_median_s"],
        "frequency_ratio": freq,
        "equal_frequency_ratio": total / freq,
    }


def _check_stored(got: dict, stored: dict, where: str) -> None:
    for key, value in got.items():
        if key == "paired_total_ratios":
            for g, s in zip(value, stored[key]):
                _close(g, s, f"{where} {key}")
        else:
            _close(value, stored[key], f"{where} {key}")


def _segment_table(data: dict, labels: dict) -> None:
    print("| 段 | 臂 | 种子 | 整段墙钟 s | 500 步之和 s | 稳态 s/步(后 460 步中位) | "
          "MHz | 峰值 metal GB | swap 增量 MB |")
    print("|---|---|---|---|---|---|---|---|---|")
    segs = [
        (s, arm) for arm, side in data["arms"].items() for s in side["segments"]
    ]
    for seg, arm in sorted(segs, key=lambda x: x[0]["timed_window"][0]):
        print(f"| {seg['tag']} | {labels[arm]} | {seg['seed']} | "
              f"{seg['total_s']:.2f} | {seg['sum_step_s']:.1f} | "
              f"{seg['steady_median_s']:.3f} | {seg['mhz']:.0f} | "
              f"{seg['peak_metal_gb']:.1f} | {seg['swap_delta_mb']:+.0f} |")


def _ratio_header() -> None:
    print("| 对比 | 整段(实测) | 配对 种子 0 / 1 | 500 步之和 | 稳态 | "
          "平均 MHz 分母 / 分子 | 频率比 | 等频(估算) |")
    print("|---|---|---|---|---|---|---|---|")


def _ratio_row(name: str,
               data: dict,
               base: str,
               arm: str,
               stored: dict | None = None) -> dict:
    """One ratio row; asserts it against the JSON's stored ratio if given."""
    r = abba_ratios(data, base, arm)
    if stored is not None:
        _check_stored(r, stored, f"{name} {base}/{arm}")
    a, b = data["arms"][base], data["arms"][arm]
    paired = " / ".join(f"{p:.3f}" for p in r["paired_total_ratios"])
    print(f"| {name} | **{_x(r['total_ratio'])}** | {paired} | "
          f"{_x(r['sum_step_ratio'])} | {_x(r['steady_ratio'])} | "
          f"{a['mean_mhz']:.1f} / {b['mean_mhz']:.1f} | "
          f"{r['frequency_ratio']:.4f} | {_x(r['equal_frequency_ratio'])} |")
    return r


def _ladder_ratios(data: dict, rows: tuple) -> dict:
    """Ratio rows of a ladder; asserts S / I x I / F = S / F."""
    got = {
        (b, a): _ratio_row(n, data, b, a, data["ratios"][f"{b}/{a}"])
        for n, b, a in rows
    }
    si, i_f, sf = got[("S", "I")], got[("I", "F")], got[("S", "F")]
    for key in ("total_ratio", "equal_frequency_ratio", "sum_step_ratio",
                "steady_ratio"):
        _close(si[key] * i_f[key], sf[key], f"S/I x I/F {key}")
    for a, b, c in zip(si["paired_total_ratios"], i_f["paired_total_ratios"],
                       sf["paired_total_ratios"]):
        _close(a * b, c, "S/I x I/F paired")
    return got


def table_ablation_reversed(root: Path) -> None:
    """Headline reversed ablation S -> J -> F at 60 layers."""
    data = _load(root, "abl60")
    print(f"### 头条:倒序消融(`abl60.json`,{' '.join(data['pattern'])},"
          "每段 1 个进程、500 步;三臂都在编码完 prompt 后 offload 文本编码器 + VAE,"
          f"不开检查点;代码 `{data['commit']}`)\n")
    _segment_table(data, REVERSED)
    print()
    _ratio_header()
    got = {
        (b, a): _ratio_row(n, data, b, a, data["ratios"][f"{b}/{a}"])
        for n, b, a in REVERSED_ROWS
    }
    sj, jf, sf = got[("S", "J")], got[("J", "F")], got[("S", "F")]
    for key in ("total_ratio", "equal_frequency_ratio", "sum_step_ratio",
                "steady_ratio"):
        _close(sj[key] * jf[key], sf[key], f"S/J x J/F {key}")
    for a, b, c in zip(sj["paired_total_ratios"], jf["paired_total_ratios"],
                       sf["paired_total_ratios"]):
        _close(a * b, c, "S/J x J/F paired")
    arms = data["arms"]
    print("\n峰值 metal GB(各臂两段最大):" + ",".join(
        f"{k} {arms[k]['max_peak_metal_gb']:.2f}" for k in REVERSED) + "。")


def table_attention_bwd(root: Path) -> None:
    """F against F with our fused attention backward (K4), 60 layers."""
    data = _load(root, "k4_own_attn_bwd_full")
    print(f"\n### 附加行:注意力反向(`k4_own_attn_bwd_full.json`,"
          f"{' '.join(data['pattern'])},每段 1 个进程、500 步;代码 "
          f"`{data['commit']}`;这一行不进 1.699× 头条)\n")
    _segment_table(data, ATTN)
    print()
    _ratio_header()
    _ratio_row("F / O(注意力反向)", data, "F", "O", data["ratios"]["O"])
    print("\nO 的 LoRA 与 F 的 loss 差:见 `k4_own_attn_bwd_loss.json`;"
          "端到端画质(DINO / CLIP-I / CLIP-T)待 K4h 测。")


def table_ladder(root: Path) -> None:
    """Earlier ladder S -> I -> F at 60 layers, now a retest appendix."""
    data = _load(root, "ladder60")
    print(f"\n### 附录 B:复测阶梯(`ladder60.json`,{' '.join(data['pattern'])},"
          "每段 1 个进程、500 步;四臂都在编码完 prompt 后 offload 文本编码器 + VAE,"
          f"不开检查点;代码 `{data['commit']}`)\n")
    _segment_table(data, LADDER)
    print()
    _ratio_header()
    _ladder_ratios(data, LADDER_ROWS)
    arms = data["arms"]
    print("\n峰值 metal GB(各臂两段最大):" +
          ",".join(f"{k} {arms[k]['max_peak_metal_gb']:.2f}" for k in LADDER) +
          "。")

    by_seed = {
        arm: sorted(arms[arm]["segments"], key=lambda g: g["seed"])
        for arm in ("F", "C")
    }
    for f, c in zip(by_seed["F"], by_seed["C"]):
        for key in ("loss_first5", "loss_last100_mean"):
            assert f[key] == c[key], (f["tag"], c["tag"], key)
    print("\nF 与 C 同种子的 loss(前 5 步、后 100 步均值)逐位相同。")

    s60 = _load(root, "s60_abccba")["arms"]
    vs = data["versus_s60"]
    for key, s60_arm, arm in (("A_over_S", "A", "S"), ("C_over_F", "C", "F")):
        _close(s60[s60_arm]["mean_total_s"] / arms[arm]["mean_total_s"],
               vs[key]["total_ratio"], key)
    print(f"\n跨组参考,{vs['kind']}:s60 的 A′ / 本组 S = "
          f"{s60['A']['mean_total_s']:.2f} / {arms['S']['mean_total_s']:.2f} = "
          f"{_x(vs['A_over_S']['total_ratio'])};s60 的 C′ / 本组 F = "
          f"{s60['C']['mean_total_s']:.2f} / {arms['F']['mean_total_s']:.2f} = "
          f"{_x(vs['C_over_F']['total_ratio'])}。")

    noisy = _load(root, "ladder60_g1_noisy")
    print(f"\n### 附录 A:作废的第 1 组(`ladder60_g1_noisy.json`,"
          f"{' '.join(noisy['pattern'])},同一代码 `{noisy['commit']}`;"
          "作废原因见正文)\n")
    _ratio_header()
    _ladder_ratios(noisy, LADDER_ROWS[:3])


def table_headline(root: Path) -> None:
    """mflux default numerics (s60) and the resident-default footnote."""
    s60 = _load(root, "s60_abccba")
    print("\n### 对照:mflux 默认数值路径(fp32 GEMM、fp32 attention)"
          "(`s60_abccba.json`,A′ B′ C′ C′ B′ A′,每段 1 个进程、500 步、"
          "段前空闲 60 s;三臂都在编码完 prompt 后 offload 文本编码器 + VAE)\n")
    _segment_table(s60, S60)
    print()
    _ratio_header()
    _ratio_row("**A′ / C′**", s60, "A", "C", s60["ratios"]["C"])
    _ratio_row("**A′ / B′**", s60, "A", "B", s60["ratios"]["B"])
    _ratio_row("B′ / C′(bf16 attention 单独)", s60, "B", "C")
    print(f"\n配置:{s60['note']};生成器 commit `{s60['commit']}`。")

    f60 = _load(root, "f60_acca")
    print("\n### 脚注:mflux 默认常驻(`f60_acca.json`,A C* C* A,两臂都不 "
          "offload 编码器,A 换页)\n")
    _segment_table(f60, F60)
    print()
    _ratio_header()
    _ratio_row("A / C\\*", f60, "A", "C", f60["ratios"]["C"])
    print(f"\n配置:{f60['note']};生成器 commit `{f60['commit']}`。")

    cross = (f60["arms"]["A"]["mean_total_s"] /
             s60["arms"]["A"]["mean_total_s"])
    print(f"\n跨组参考(不同时段、不同项,不是 A B B A):A 整段均值 / A′ 整段均值 = "
          f"{f60['arms']['A']['mean_total_s']:.2f} / "
          f"{s60['arms']['A']['mean_total_s']:.2f} = {_x(cross)};"
          f"C* / C′ = {f60['arms']['C']['mean_total_s']:.2f} / "
          f"{s60['arms']['C']['mean_total_s']:.2f} s。")


def table_old(root: Path) -> None:
    """Old 100-layer config: extra rows, same 500-step protocol."""
    print("\n### 附加行:旧 100 层配置(同样 500 步整段,每臂 2 段;"
          "\"常驻\" = 两臂都不 offload 编码器,\"offload\" = 都 offload)\n")
    print("| 文件(模式,JSON 的 commit 字段) | 对比 | 整段(实测) | 配对 种子 0 / 1 | "
          "稳态 | 频率比 | 等频(估算) | "
          "分母臂整段均值 s | 分子臂整段均值 s |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = (
        ("gate2_abba_recheck", "A", "B", "常驻:A / int8 gc0 不融合"),
        ("final_abccba", "A", "B", "常驻:A / int8 `--fused`"),
        ("final_abccba", "A", "C", "常驻:A / int8 `--fused --bf16-attention`"),
        ("final_abccba", "B", "C", "常驻:`--fused` / `--fused --bf16-attention`"),
        ("strict_acca", "A", "C",
         "offload:A′ / int8 `--fused --bf16-attention`"),
    )
    for name, base, arm, label in rows:
        data = _load(root, name)
        r = abba_ratios(data, base, arm)
        if base == "A":
            _check_stored(r, data["ratios"][arm], f"{name} {arm}")
        paired = " / ".join(f"{p:.3f}" for p in r["paired_total_ratios"])
        print(
            f"| `{name}`({data['pattern']},`{data['commit']}`) | {label} | "
            f"{_x(r['total_ratio'])} | {paired} | {_x(r['steady_ratio'])} | "
            f"{r['frequency_ratio']:.4f} | {_x(r['equal_frequency_ratio'])} | "
            f"{data['arms'][base]['mean_total_s']:.2f} | "
            f"{data['arms'][arm]['mean_total_s']:.2f} |")


def table_denominator(root: Path) -> None:
    """mflux's own options at 512², powermode 2 (why bf16 gc0 is the base)."""
    data = _load(root, "mflux_baseline_512")
    print("\n### 分母怎么选(`mflux_baseline_512.json`,mflux 官方选项,powermode 2,"
          "80 步取后 40 步中位,每格 1 次)\n")
    print("| tag | 底座 | 检查点 | low_ram | 稳态 s/步 | 峰值 metal GB | swap 增量 MB |")
    print("|---|---|---|---|---|---|---|")
    rows = [
        r for r in data["runs"]
        if r["powermode"].endswith("2") and r["steps"] == 80
    ]
    for r in sorted(rows, key=lambda r: r["median_s"]):
        base = "bf16" if r["quantize"] is None else f"q{r['quantize']}"
        if r["drop_weights"]:
            base += "(编码后 offload 编码器)"
        print(f"| {r['tag']} | {base} | "
              f"{'开' if r['gradient_checkpointing'] else '关'}"
              f" | {'开' if r['low_ram'] else '关'} | {r['median_s']:.3f} | "
              f"{r['peak_metal_gb']:.1f} | {r['swap_delta_mb']:+.0f} |")
    full = data["full_runs"]
    print("\n500 步整段(mflux 默认,编码器常驻):" + ";".join(
        f"{r['tag']} {r['total_s']:.1f} s(稳态 {r['median_s']:.3f} s/步,"
        f"swap {r['swap_delta_mb']:+.0f} MB)" for r in full) + "。")


def _speedup(phases: list, key: str, base: str, arm: str) -> float:
    """Mean of base-phase medians over mean of arm-phase medians."""

    def mean(a):
        return st.mean(p[key] for p in phases if p["arm"] == a)

    return mean(base) / mean(arm)


def table_ablation(root: Path) -> None:
    """Same-process steady-state ablations on the old 100-layer config."""
    print("\n### 同进程分项(旧 100 层配置,每臂 1 组;每行的分母和分子在同一个进程里交替)\n")
    print("| 比较(分母 → 分子) | 文件 / 队列项 | 设置 | 倍数(实测) | 等频(估算) |")
    print("|---|---|---|---|---|")

    three = _load(root, "m5_three_arm_512")
    arms = three["timing"]["per_arm_median_s"]
    stock, bf16c, int8 = (st.mean(v) for v in arms.values())
    stored = three["timing"]["speedup_vs_stock"]
    names = list(arms)
    _close(stock / bf16c, stored[names[1]], "g1 bf16c")
    _close(stock / int8, stored[names[2]], "g1 int8")
    g1 = (f"`m5_three_arm_512` g1(`{three['timing']['queue_item']}`)",
          "ds_pet 512²,开检查点,冷 GPU,每段 3 步")
    print(f"| 原样 → 自定义 vjp(bf16 GEMM) | {g1[0]} | {g1[1]} | "
          f"{_x(stock / bf16c)} | — |")
    print(f"| 自定义 vjp → int8 | 同上 | 同上 | {_x(bf16c / int8)} | — |")
    print(f"| 原样 → int8 | 同上 | 同上 | {_x(stock / int8)} | — |")
    for sec, setting in (("steady_dog512_gc1", "dog 512²,开检查点,offload 编码器"),
                         ("headline_dog512_gc0", "dog 512²,不开检查点,offload 编码器")):
        part = three[sec]
        for arm in [a for a in part["speedup_vs_A_measured"] if a != "A"]:
            got = _speedup(part["phases"], "median_total_s", "A", arm)
            _close(got, part["speedup_vs_A_measured"][arm], f"{sec} {arm}")
            label = {"B": "原样 → 自定义 vjp", "C": "原样 → int8"}[arm]
            print(f"| {label} | `m5_three_arm_512` `{part['queue_item']}` | "
                  f"{setting},60 s 热 + 10 步 | {_x(got)} | — |")
        if "B" in part["speedup_vs_A_measured"]:
            got = _speedup(part["phases"], "median_total_s", "B", "C")
            print(f"| 自定义 vjp → int8 | `m5_three_arm_512` "
                  f"`{part['queue_item']}` | "
                  f"{setting},60 s 热 + 10 步 | {_x(got)} | — |")

    ops = _load(root, "fused_ops")
    for key, label in (("step_level", "int8 → + 单流 swiglu_concat"),
                       ("step_level_both",
                        "int8 → + 单流 swiglu_concat + q/k norm_rope")):
        part = ops[key]
        arm = [a for a in part["arms"] if a != "C"][0]
        got = _speedup(part["phases"], "median_total_s", "C", arm)
        _close(got, part["speedup_measured"], key)
        eq = part.get("speedup_equal_freq")
        print(f"| {label} | `fused_ops` `{part['queue_item']}` | "
              f"dog 512² int8 gc0,60 s 热 + 10 步 | {_x(got)} | "
              f"{'—' if eq is None else _x(eq)} |")

    step = _load(root, "fused_step")
    for key, item in step["items"].items():
        base, arm = key[0], key[1]
        got = _speedup(item["phases"], "median_s", base, arm)
        ratio = item["ratios"][arm]
        _close(got, ratio["measured"], key)
        eq = got * item["ratios"][base]["mean_mhz"] / ratio["mean_mhz"]
        _close(eq, ratio["equal_freq"], f"{key} equal_freq")
        print(f"| {base} → {arm}:{FUSED_ARMS[arm]} | `fused_step` "
              f"`{item['queue_item']}` | {key},60 s 热 + 10 步 | {_x(got)} | "
              f"{_x(eq)} |")

    unpack = _load(root, "unpack_proj")["step"]
    got = _speedup(unpack["phases"], "median_s", "M", "P")
    _close(1 / got, unpack["ratios"]["M"]["measured"], "unpack")
    eq = 1 / unpack["ratios"]["M"]["equal_freq"]
    print(f"| `--fused --bf16-attention` → + 单流 proj 原地解包 | `unpack_proj` "
          f"`{unpack['queue_item']}` | {unpack['pattern']},60 s 热 + 10 步 | "
          f"{_x(got)} | {_x(eq)} |")

    keep = _load(root, "keep_lora_h")["step"]
    got = _speedup(keep["phases"], "total_s", "P", "Q")
    ratio = keep["ratio_Q_over_P"]
    assert round(got, 3) == ratio["measured"], (got, ratio)
    print(
        f"| + proj 解包 → + LoRA 反向复用 h | `keep_lora_h` `{keep['queue_item']}` | "
        f"{keep['pattern']},逐位相同 | {_x(got)} | {ratio['equal_freq']:.3f}×"
        f"(JSON 存 3 位) |")


def table_split60(root: Path) -> None:
    """Op classes of F at 60 layers: single ops x count, two runs."""
    data = _load(root, "step_split60_F")
    step = data["step"]
    _close(
        st.mean(p["median_s"] for p in step["phases"]) * 1e3, step["median_ms"],
        "split60 step")
    runs = data["ops"]
    for name, run in runs.items():
        classes = run["classes_ms_per_step"]
        _close(sum(classes.values()), step["median_ms"], f"split60 {name}")
        _close(classes["unclassified"], run["unclassified_ms"], name)
    print(f"\n### F 一步的拆分(60 层,`step_split60_F.json`;整步 "
          f"`{step['queue_item']}` {step['median_ms']:.1f} ms 实测,"
          f"{len(step['phases'])} 相中位的均值,{step['mean_mhz']:.1f} MHz;"
          "各类 = 单算子 batched 计时 × 每步次数,估算,不算重叠;"
          "未归类 = 整步 − 各类之和)\n")
    print("| 类 | " + " | ".join(
        f"`{r['queue_item']}` ms / 步({r['mhz']} MHz)" for r in runs.values()) +
          " | 占整步(" + "、".join(runs) + ") |")
    print("|---|" + "---|" * (len(runs) + 1))
    first = next(iter(runs.values()))["classes_ms_per_step"]
    for key in sorted(first, key=lambda k: (k == "unclassified", -first[k])):
        cells = [r["classes_ms_per_step"][key] for r in runs.values()]
        print(f"| {SPLIT_NAMES[key]} | " +
              " | ".join(f"{c:.1f}" for c in cells) + " | " +
              " / ".join(f"{c / step['median_ms']:.1%}" for c in cells) + " |")


def table_split(root: Path) -> None:
    """Per-step split of the old int8 arm, then kernel-level numbers."""
    split = _load(root, "step_split_unpack")
    keep = _load(root, "keep_lora_h")["step"]
    measured = st.mean(p["total_s"] for p in keep["phases"] if p["arm"] == "P")
    total = sum(split["classes_ms_per_step"].values())
    _close(total, split["sum_ms_per_step"], "split sum")
    print(
        f"\n### 旧 int8 臂一步的拆分(100 层,`step_split_unpack.json`,`{split['queue_item']}`,"
        f"{split['arm']};单算子 batched 计时 × 每步次数,估算,不算重叠)\n")
    print("| 类 | ms / 步(估算) | 占合计 |")
    print("|---|---|---|")
    for key, ms in sorted(split["classes_ms_per_step"].items(),
                          key=lambda kv: -kv[1]):
        print(f"| {SPLIT_NAMES[key]} | {ms:.1f} | {ms / total:.1%} |")
    print(f"| 合计 | {total:.1f} | |")
    print(f"\n同一臂(`--fused --bf16-attention` 含 proj 解包)整步实测 "
          f"{measured:.3f} s(`keep_lora_h.json` 的 P 两段均值,"
          f"`{keep['queue_item']}`)。")

    parts = _load(root, "int8_parts")
    rates = [
        v["batched"]["rate"]
        for k, v in parts["rows"].items()
        if k.split("/")[1].startswith("gemm")
    ]
    per = parts["per_step_ms"]
    print(f"\nint8 GEMM 本身(`int8_parts.json`,`{parts['queue_item']}`,batched):"
          f"各形状 {min(rates):.0f}–{max(rates):.0f} TOPS;每步 GEMM 前向 "
          f"{per['gemm_fwd/batched']:.1f} + dX {per['gemm_dx/batched']:.1f} ms,"
          f"量化 前向 {per['quant_fwd/batched']:.1f} + dX "
          f"{per['quant_dx/batched']:.1f} ms(估算)。")

    lin = _load(root, "m5_three_arm_512")["split"]
    print("\n真实层形状的底座线性层前向 + 反向(`m5_three_arm_512` split,每臂 1 次,ms 中位)\n")
    print("| 形状 | 原样(fp32 GEMM) | 自定义 vjp(bf16) | int8 | 原样 / bf16 | "
          "bf16 / int8 |")
    print("|---|---|---|---|---|---|")
    for shape, ms in lin["bf16"]["real_linear_median_ms"].items():
        if not shape.startswith("base"):
            continue
        c = lin["bf16c"]["real_linear_median_ms"][shape]
        q = lin["int8"]["real_linear_median_ms"][shape]
        print(f"| {shape[5:]} | {ms:.3f} | {c:.3f} | {q:.3f} | "
              f"{ms / c:.2f}× | {c / q:.2f}× |")

    sdpa = _load(root, "sdpa_dtype")["rows"]
    print(f"\nattention 单算子前向 + 反向(`sdpa_dtype.json`,MLX 0.32.4):N=1536 fp32 "
          f"{sdpa['1536/fp32']['ms']:.2f} ms → bf16 "
          f"{sdpa['1536/bf16']['ms']:.2f} ms"
          f"({sdpa['1536/fp32']['ms'] / sdpa['1536/bf16']['ms']:.2f}×);"
          f"× 25 个 block 估算每步 {sdpa['1536/fp32']['per_step_ms']:.0f} → "
          f"{sdpa['1536/bf16']['per_step_ms']:.0f} ms。")


def table_negative(root: Path) -> None:
    """Tried and dropped: kernel-level and step-level numbers."""
    print("\n### 负结果(做了、没进头条)\n")
    print("| 尝试 | 文件 | 结果(实测,另标估算) | 止损线 / 决定 |")
    print("|---|---|---|---|")
    fa = _load(root, "flash_attn_bwd")
    cells = []
    for row in fa["abba"]:
        got = st.mean(row["mlx_ms"]) / st.mean(row["ours_ms"])
        assert abs(got - row["speedup"]) < 5e-4, (got, row["speedup"])
        cells.append(f"N={row['n']} {row['speedup']:.3f}×")
    print(f"| 自写 flash attention 反向(Metal)对 MLX SDPA VJP | "
          f"`flash_attn_bwd.json` | "
          f"只计反向:{'、'.join(cells)} | N=8704 < 1.1× 即停;未接入训练 |")

    lq = _load(root, "lora_in_quant_ops")["runs"]
    saved = "、".join(f"{k} {v['saved_ms_per_step']:.1f}" for k, v in lq.items())
    for k, v in lq.items():
        t = v["totals_ms_per_step"]
        got = t["fwd.sep"] + t["bwd.sep"] - t["fwd.fused"] - t["bwd.fused"]
        assert abs(got - v["saved_ms_per_step"]) < 2e-3, (k, got)
    print(f"| LoRA 的 x·A / dY·Bᵀ 并进量化那一遍(60 层) | `lora_in_quant_ops.json` | "
          f"单算子省 {saved} ms / 步(两轮) | < 10 ms / 步即停;代码保留、默认关 |")

    ep = _load(root, "lora_epilogue")
    got = 1 / _speedup(ep["step"]["phases"], "median_s", "N", "M")
    _close(1 / got, ep["step"]["ratios"]["M"]["measured"], "epilogue")
    eq = 1 / ep["step"]["ratios"]["M"]["equal_freq"]
    pso = ep["single_op"]["per_step_ms"]
    print(f"| LoRA rank-16 乘积放进 int8 GEMM 尾段 | `lora_epilogue.json` | 整步 "
          f"{_x(got)},等频 {_x(eq)}(估算);单算子 {pso['addend']:.0f} → "
          f"{pso['epilogue']:.0f} ms / 步(估算) | 不逐位相同、收益小,未并进 `--fused` |")

    one = _load(root, "step_split")["one_eval_step"]
    got = _speedup(one["phases"], "median_s", "M", "O")
    _close(1 / got, one["ratios"]["M"]["measured"], "one eval")
    print(f"| 反向一次 eval(不按 block 分组同步) | `step_split.json` one_eval_step | "
          f"整步 {_x(got)},等频 {_x(1 / one['ratios']['M']['equal_freq'])}(估算) | "
          f"噪声内,不改 |")

    blk = _load(root, "attn_bwd_parts")["block_abba"]
    got = _speedup(blk, "bwd_ms", "A", "B")
    print(
        f"| MLX SDPA VJP tile 2048(环境变量) | `attn_bwd_parts.json` block_abba | "
        f"attention 反向单算子 {_x(got)}(A B B A × 2) | 整步约 1%(估算)、"
        f"靠未公开环境变量,不用 |")

    grp = _load(root, "int8_group_cost")["rows"]
    print(
        "| int8 GEMM 按 K 分组 scale(组 512 / 256 / 128) | "
        "`int8_group_cost.json` | "
        "对 bf16 前向含量化:" + "、".join(
            f"g{g} {min(r['speedup_vs_bf16'][f'g{g}/fwd'] for r in grp):.2f}–"
            f"{max(r['speedup_vs_bf16'][f'g{g}/fwd'] for r in grp):.2f}×"
            for g in (512, 256, 128)) +
        f"(现行按 token g0 {min(r['speedup_vs_bf16']['g0/fwd'] for r in grp):.2f}–"
        f"{max(r['speedup_vs_bf16']['g0/fwd'] for r in grp):.2f}×) | "
        "组 ≤ 256 比 bf16 还慢,不再优化 |")

    tiles = _load(root, "int8_tile_sweep")["tiles"]
    current = "128,128,128,8,8"
    gaps = []
    for shape, value in tiles[current].items():
        if shape.endswith("bf16_mlx"):
            continue
        best = min(tiles, key=lambda t, s=shape: tiles[t][s]["ms"])
        gap = value["ms"] / tiles[best][shape]["ms"]
        gaps.append(
            f"{shape} {'最快' if best == current else f'{gap:.2f}×({best} 最快)'}")
    print(f"| int8 GEMM tile 扫描({len(tiles)} 个配置,每个 tile 一个进程) | "
          f"`int8_tile_sweep.json` | 现行 {current} 对各形状最快配置的耗时比:"
          f"{'; '.join(gaps)} | 按形状分别选 tile 估算整步 < 1%,不调 |")


def main() -> None:
    args = _parse_args()
    with contextlib.ExitStack() as stack:
        if args.out:
            stack.enter_context(
                contextlib.redirect_stdout(
                    stack.enter_context(args.out.open("w"))))
        table_ablation_reversed(args.results)
        table_attention_bwd(args.results)
        table_headline(args.results)
        table_old(args.results)
        table_denominator(args.results)
        table_ablation(args.results)
        table_split60(args.results)
        table_split(args.results)
        table_negative(args.results)
        table_ladder(args.results)


if __name__ == "__main__":
    main()
