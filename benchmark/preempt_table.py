#!/usr/bin/env python3
"""Tables of the report's preemption section, recomputed from results JSON.

Reads three files already on main and prints the markdown tables of
``results/report/preempt_section.md``:

* ``results/preempt_final_24gb.json`` (24 GB final table, #6 K1d 04:2x): the
  TTFT multiples are recomputed from the per-request TTFTs (baseline p50 over
  row p50; range = min / max over all baseline / row pairs) and asserted equal
  to the stored ``ratio_cold`` / ``ratio_hot``.
* ``results/preempt_naive_48gb.json`` (48 GB vs naive, #5): the same
  recomputation from ``cells[arm][cell].summary.ttft_raw``, asserted equal to
  the stored ``multiples``.
* ``results/preempt_share_negative.json`` (#6 DBd 06:0x): ANE prefill under
  training, the decode-parallel slices (K1d summaries copied into the JSON),
  and Splash's minimum memory.
* ``results/overlap_probe.json`` (#6 K2f 11:5x): why decode and training do
  not overlap. Per window, S = x_a + x_b with x = rate while co-running over
  the median rate alone; recomputed from the segments and asserted equal to
  the stored ``table``. Decode bandwidth = tokens/s x bytes per token.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import statistics as st
from pathlib import Path

GIB = 2**30
POSITIONS = (0.1, 0.4, 0.7, 0.95)
# Row names of the 24 GB table; the JSON stores run names only (#6 K1d 04:0x).
ROWS_24GB = {
    "n1": "f2:B + keep 3.5",
    "n2": "f1:P2 + keep 3.5",
    "n3": "g4:B + int8 + keep 8.5",
    "n4+n6": "**g3:P2 + int8 + keep 8.5**",
}
NAIVE_48GB = {
    "step": "整步让出(N1′)",
    "suspend": "SIGSTOP(N2)",
    "bare": "裸同跑(不让出)",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final",
                        type=Path,
                        default=Path("results/preempt_final_24gb.json"))
    parser.add_argument("--naive",
                        type=Path,
                        default=Path("results/preempt_naive_48gb.json"))
    parser.add_argument("--share",
                        type=Path,
                        default=Path("results/preempt_share_negative.json"))
    parser.add_argument("--overlap",
                        type=Path,
                        default=Path("results/overlap_probe.json"))
    parser.add_argument("--out",
                        type=Path,
                        help="Write the tables here instead of stdout.")
    return parser.parse_args()


def ratio(baseline: list[float], row: list[float]) -> dict:
    """Baseline TTFT over the row's: p50 of each side, pairwise min / max."""
    pairs = [b / r for b, r in itertools.product(baseline, row)]
    return {
        "p50": st.median(baseline) / st.median(row),
        "min": min(pairs),
        "max": max(pairs),
    }


def _assert_close(got: dict, stored: dict, where: str) -> None:
    for key, value in got.items():
        assert abs(value - stored[key]) < 1e-9, (where, key, value, stored[key])


def _fmt(r: dict) -> str:
    return f"{r['p50']:.2f} [{r['min']:.2f}–{r['max']:.2f}]"


def _span(values: list[float]) -> str:
    return f"{min(values):.2f}–{max(values):.2f}"


def table_24gb(path: Path) -> None:
    """Final 24 GB table: rows x arrival positions, cold / hot multiples."""
    data = json.loads(path.read_text())
    rows = data["rows"]
    base = {}
    for pos in POSITIONS:
        pooled = [
            r for r in rows if r["run"] in data["baseline"] and r["pos"] == pos
        ]
        assert len(pooled) == len(data["baseline"]), pos
        base[pos] = {
            tag: [v for r in pooled for v in r[tag]] for tag in ("cold", "hot")
        }

    print("对 B = " + " + ".join(data["baseline"]) +
          " 的 TTFT 倍数,冷 / 热 p50 [两两范围](到达 10 / 40 / 70 / 95%)\n")
    print("| 行 | n 冷 / 热每格 | " +
          " | ".join(f"{int(p * 100)}%" for p in POSITIONS) + " | 冷范围 | 热范围 |")
    print("|---|---|" + "---|" * (len(POSITIONS) + 2))
    for run, label in ROWS_24GB.items():
        cells, colds, hots = [], [], []
        for pos in POSITIONS:
            (row,) = [r for r in rows if r["run"] == run and r["pos"] == pos]
            cold = ratio(base[pos]["cold"], row["cold"])
            hot = ratio(base[pos]["hot"], row["hot"])
            _assert_close(cold, row["ratio_cold"], f"{run} {pos} cold")
            _assert_close(hot, row["ratio_hot"], f"{run} {pos} hot")
            cells.append(f"{_fmt(cold)} / {_fmt(hot)}")
            colds.append(cold["p50"])
            hots.append(hot["p50"])
        n = f"{len(row['cold'])} / {len(row['hot'])}"
        print(f"| {label}({run}) | {n} | " + " | ".join(cells) +
              f" | {_span(colds)} | {_span(hots)} |")

    print("\nTTFT p50 s(冷 / 热)、训练暂停 s(冷 / 热)、footprint 最大与超限采样\n")
    print("| run | " + " | ".join(f"{int(p * 100)}% TTFT" for p in POSITIONS) +
          " | 暂停 冷 | 暂停 热 | footprint 最大 GiB | 超限 / 采样 |")
    print("|---|" + "---|" * (len(POSITIONS) + 4))
    for run in list(data["baseline"]) + list(ROWS_24GB):
        own = [r for r in rows if r["run"] == run]
        ttft = []
        for pos in POSITIONS:
            (row,) = [r for r in own if r["pos"] == pos]
            ttft.append(f"{st.median(row['cold']):.2f} / "
                        f"{st.median(row['hot']):.2f}")
        budget = own[0]["budget"]
        pause_cold = [r["pause_cold"] for r in own]
        pause_hot = [r["pause_hot"] for r in own]
        print(f"| {run} | " + " | ".join(ttft) +
              f" | {_span(pause_cold)} | {_span(pause_hot)} | "
              f"{budget['max_gib']:.2f} | {budget['over']} / "
              f"{budget['samples']} |")
    (limit,) = {r["budget"]["limit_gib"] for r in rows}
    print(f"\n上限 {limit} GiB(两个进程树 footprint 之和)。")


def table_48gb(path: Path) -> None:
    """48 GB: ours vs each naive arm, cold / hot multiples per position."""
    data = json.loads(path.read_text())
    cells = data["cells"]
    print("\nours(按 block 让出)对 naive 的 TTFT 倍数,p50 [两两范围]\n")
    print("| 对 | 冷/热 | " + " | ".join(f"{int(p * 100)}%" for p in POSITIONS) +
          " |")
    print("|---|---|" + "---|" * len(POSITIONS))
    for arm, label in NAIVE_48GB.items():
        for temp in ("cold", "hot"):
            out = []
            for pos in POSITIONS:
                key = f"{pos}_{temp}"
                got = ratio(cells[arm][key]["summary"]["ttft_raw"],
                            cells["ours"][key]["summary"]["ttft_raw"])
                stored = data["multiples"][key][arm]["ttft"]
                _assert_close(got, dict(zip(("p50", "min", "max"), stored)),
                              f"48gb {arm} {key}")
                out.append(_fmt(got))
            print(f"| {label} | {'冷' if temp == 'cold' else '热'} | " +
                  " | ".join(out) + " |")

    print("\nTTFT p50 s(冷 / 热),每格 n 次\n")
    print("| 臂 | " + " | ".join(f"{int(p * 100)}%" for p in POSITIONS) + " |")
    print("|---|" + "---|" * len(POSITIONS))
    for arm in ("ours",) + tuple(NAIVE_48GB):
        out = []
        for pos in POSITIONS:
            cold = cells[arm][f"{pos}_cold"]["summary"]
            hot = cells[arm][f"{pos}_hot"]["summary"]
            out.append(f"{cold['ttft_p50']:.2f} / {hot['ttft_p50']:.2f}"
                       f"(n {cold['n']} / {hot['n']})")
        print(f"| {arm} | " + " | ".join(out) + " |")
    solo = cells["solo"]
    print(f"| solo(无训练) | 冷 {solo['None_cold']['summary']['ttft_p50']:.2f}"
          f" / 热 {solo['None_hot']['summary']['ttft_p50']:.2f}"
          f"(n {solo['None_cold']['summary']['n']}),不分到达位置 | | | |")


def table_share(path: Path) -> None:
    """Negative results: ANE prefill, decode-parallel slices, Splash minimum."""
    data = json.loads(path.read_text())
    entries = {e["id"]: e for e in data["entries"]}

    print("\nANE prefill 共驻(训练不让出,48 GB 机器),TTFT p50 s,各 n 次\n")
    print("| 条件 | 冷 | 热 | n |")
    print("|---|---|---|---|")
    on, off = entries["ane1_on"]["phases"], entries["ane2_off"]["phases"]
    for label, phase in (("无训练,ANE 开", on["solo"]), ("无训练,`--disable-ane`",
                                                     off["solo"]),
                         ("有训练,ANE 开", on["bare"]), ("有训练,`--disable-ane`",
                                                     off["bare"])):
        print(f"| {label} | {phase['ttft_cold_s']['p50']:.2f} | "
              f"{phase['ttft_hot_s']['p50']:.3f} | "
              f"{phase['ttft_cold_s']['n']} / {phase['ttft_hot_s']['n']} |")
    slower = (on["bare"]["ttft_cold_s"]["p50"] /
              off["bare"]["ttft_cold_s"]["p50"])
    print(f"\n有训练时冷 TTFT:ANE 开 / 关 = {slower:.3f}。")

    # d2's solo step is slower than d1's (0.98 vs 0.82 s), so its sum is not
    # comparable to d1's (#6 K1d 04:1x).
    print("\ndecode 期间并行训练(48 GB,每臂 n 次;速率按单独跑归一)\n")
    print("| 实验 | 臂 | decode tok/s 中位 | decode / yield | 训练 / 单独 | 和 | n |")
    print("|---|---|---|---|---|---|---|")
    for name in ("d1_slices", "d2_bgqos"):
        arms = data["references"][name]["content"]["arms"]
        yield_tok = arms["yield"]["decode_tok_s"]
        for arm, value in arms.items():
            dec = value["decode_tok_s"] / yield_tok
            train = value["train_rate"]
            total = "—" if arm == "yield" else f"{dec + train:.3f}"
            print(f"| {name} | {arm} | {value['decode_tok_s']:.1f} | "
                  f"{dec:.2f} | {train:.2f} | {total} | {value['n']} |")

    print("\nSplash 单跑(language-only)在内存上限下\n")
    print("| 上限 | 起服务 | 需要 GiB | 失败阶段 |")
    print("|---|---|---|---|")
    for key in ("p2mem_16G", "p2m_17G", "p2m_18G"):
        entry = entries[key]
        failure = entry["failure"]
        need = failure.get(
            "required_bytes",
            entry["splash_planned_memory"].get("minimum_required"))
        print(f"| {entry['cap']} | {entry['served']} | {need / GIB:.2f} | "
              f"{failure['stage']} |")
    plan = entries["p2m_18G"]["splash_planned_memory"]
    print(f"\n18G 内存计划:fixed runtime {plan['fixed_runtime'] / GIB:.2f} GiB,"
          f"弹性 state/KV {plan['elastic_state_kv'] / GIB:.2f} GiB,"
          f"context {plan['context_tokens']} tokens。")


OVERLAP_RUNS = {
    "thread_DT": "同进程(两线程、两个 stream) | D + T",
    "proc_DT": "跨进程 | D + T",
    "proc_D_trainer": "跨进程,整步 | D + 真 trainer(F)",
    "thread_SS": "对照:同进程 | 小 kernel S + S",
    "proc_SS": "对照:跨进程 | 小 kernel S + S",
}


def _co_run(run: dict) -> dict:
    """Per co-run window: x of each side and S, from the segment rates."""
    alone = {
        side:
            st.median(seg["rates"][side]["rate"]
                      for seg in run["segments"]
                      if seg["cell"] == side) for side in ("a", "b")
    }
    x = {side: [] for side in ("a", "b")}
    for seg in run["segments"]:
        if seg["cell"] == "ab":
            for side in ("a", "b"):
                x[side].append(seg["rates"][side]["rate"] / alone[side])
    s_all = [xa + xb for xa, xb in zip(x["a"], x["b"])]
    return {"alone": alone, "x": x, "S": s_all}


def _mid_range(values: list[float], digits: int = 3) -> str:
    return (f"{st.median(values):.{digits}f} [{min(values):.{digits}f}, "
            f"{max(values):.{digits}f}]")


def table_overlap(path: Path) -> None:
    """Decode + training co-run: S per pairing, decode bandwidth, clocks."""
    data = json.loads(path.read_text())
    gb_per_token = data["meta"]["D_bytes_per_token"] / 1e9
    print("\ndecode 和训练能否重叠(每格 3 个窗口,a b ab ab b a a b ab 交错;"
          "S = x_dec + x_train,x = 同跑速率 / 单跑中位)\n")
    print("| 组 | 负载 | x_dec 中位 [范围] | x_train 中位 [范围] | S 中位 [范围] |")
    print("|---|---|---|---|---|")
    for name, label in OVERLAP_RUNS.items():
        got = _co_run(data["runs"][name])
        stored = data["table"][name]
        for key, values in (("x_a", got["x"]["a"]), ("x_b", got["x"]["b"]),
                            ("S", got["S"])):
            for g, ref in zip(values, stored[key]["all"]):
                assert abs(g - ref) < 1e-9, (name, key, g, ref)
        print(f"| {label} | {_mid_range(got['x']['a'])} | "
              f"{_mid_range(got['x']['b'])} | **{_mid_range(got['S'])}** |")

    print("\ndecode(D,4-bit GEMV)有效带宽 = tok/s × "
          f"{gb_per_token:.2f} GB / token\n")
    print("| 组 | 单跑中位 GB/s | 同跑各窗口 GB/s |")
    print("|---|---|---|")
    for name in ("thread_DT", "proc_DT", "proc_D_trainer"):
        run = data["runs"][name]
        got = _co_run(run)
        co = [
            seg["rates"]["a"]["rate"] * gb_per_token
            for seg in run["segments"]
            if seg["cell"] == "ab"
        ]
        print(f"| {OVERLAP_RUNS[name].split(' |')[0]} | "
              f"{got['alone']['a'] * gb_per_token:.1f} | "
              f"{min(co):.1f}–{max(co):.1f} |")

    print("\nGPU 频率(gpustat 0.25 s,每窗口平均 MHz)\n")
    print("| 组 | D 单跑 | 训练单跑 | 同跑 |")
    print("|---|---|---|---|")
    for name in ("thread_DT", "proc_DT", "proc_D_trainer"):
        cells = {}
        for seg in data["runs"][name]["segments"]:
            cells.setdefault(seg["cell"], []).append(seg["gpu"]["mhz"])
        print(f"| {OVERLAP_RUNS[name].split(' |')[0]} | " +
              " | ".join(f"{min(cells[c]):.0f}–{max(cells[c]):.0f}"
                         for c in ("a", "b", "ab")) + " |")
    alt = data["meta"]["proc_D_trainer_alt"]
    print(f"\n整步组前两段 D 单跑在 GPU 刚起来时测(见上表最低值);只用 trainer "
          f"退出后的两段当单跑速率({alt['r_dec']:.2f} tok/s)时 S = " +
          " / ".join(f"{v:.3f}" for v in alt["S"]) + "(JSON `meta`)。")


def main() -> None:
    args = _parse_args()
    with contextlib.ExitStack() as stack:
        if args.out:
            stack.enter_context(
                contextlib.redirect_stdout(
                    stack.enter_context(args.out.open("w"))))
        table_24gb(args.final)
        table_48gb(args.naive)
        table_share(args.share)
        table_overlap(args.overlap)


if __name__ == "__main__":
    main()
