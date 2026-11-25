"""Tables for preemption runs: cells, naive multiples, H1 frequency drop.

Usage:
  analyze_preempt.py --run smoke1=/path/smoke1 --gpusum /path/to/gpustat_sum.py

A run directory holds ``switch.jsonl`` and either one ``trainer/`` directory
(the single-process campaign: step events carry ``arm`` and ``mode``) or one
sub-directory per arm with its own ``trainer.jsonl`` (the older per-arm runs,
e.g. B3). ``--gpustat NAME=FILE`` attaches a recording; otherwise
``<DIR.parent>/<NAME>_gpustat.txt`` is used when present.

Every number is measured. Cells list median [min-max]; TTFT also gets p50/p90.
Multiples are ratios of medians with the min-max over the value pairs. H1 is
the mean GPU frequency in the 1 s before arrival vs the 1 s after the yield
(the window in which Splash starts prefill), flagged when it drops >10%.
"""
# benchmark/ is ignored by .pylintrc, but format.sh lints it explicitly.
# pylint: disable=line-too-long,consider-using-f-string
# pylint: disable=subprocess-run-check,consider-using-with
# pylint: disable=use-dict-literal,unnecessary-lambda-assignment
import argparse
import json
import re
import statistics as st
import subprocess
import time
from pathlib import Path

GPUSUM = "gpustat_sum.py"
SAMPLES = {}
ARM_ORDER = {
    "solo": 0,
    "bare": 1,
    "ours": 2,
    "step": 3,
    "suspend": 4,
    "ours_first": 5,
    "release_all": 6,
    "restart": 7
}
ARM_ALIAS = {
    "ours_done": "ours",
    "n1": "step",
    "n2": "suspend",
    "solo2": "solo"
}


def canonical(arm):
    return ARM_ALIAS.get(arm, arm)


def floor_day(t):
    return time.mktime(time.localtime(t)[:3] + (0, 0, 0, 0, 0, -1))


def sod(t):
    """Seconds since local midnight."""
    return time.mktime(time.localtime(t)) - floor_day(t)


def gpu_window(gpustat, gpusum, t0, t1):
    """Mean frequency / power over [t0, t1] via gpustat_sum.py."""
    if gpustat is None or t1 <= t0:
        return None
    a, b = sod(t0), sod(t1)
    assert a <= b, (gpustat, t0, t1)  # runs are short and do not cross midnight
    key = (str(gpustat), round(a, 2), round(b, 2))
    if key in SAMPLES:
        return SAMPLES[key]
    hms = lambda s: "%02d:%02d:%06.3f" % (int(s // 3600) % 24,
                                          int(s % 3600 // 60), s % 60)
    proc = subprocess.run(
        [gpusum, str(gpustat), hms(a), hms(b)], capture_output=True, text=True)
    out = None
    if proc.returncode == 0:
        found = dict(re.findall(r"(\w+)=([0-9.]+)~?", proc.stdout))
        out = {k: float(v) for k, v in found.items() if k != "n"}
        out["n"] = int(re.search(r"n=(\d+)", proc.stdout).group(1))
    SAMPLES[key] = out
    return out


def add_trainer_events(steps, yields, path, default_arm, default_mode):
    if not path.exists():
        return
    for line in open(path):
        event = json.loads(line)
        event.setdefault("arm", default_arm)
        event.setdefault("mode", default_mode)
        if event["kind"] == "step":
            event.setdefault("start", event["wall"] - event["s"])
            steps.append(event)
            for y in event.get("yields") or []:
                yields.append(
                    dict(y,
                         arm=event["arm"],
                         mode=event["mode"],
                         step=event["k"]))
        elif event["kind"] == "yield":
            yields.append(event)


def load_run(name, directory, gpustat, gpusum):
    events = [json.loads(line) for line in open(directory / "switch.jsonl")]
    steps, yields, trainers = [], [], []
    single = directory / "trainer"
    if (single / "trainer.jsonl").exists():
        trainers.append(single)
        add_trainer_events(steps, yields, single / "trainer.jsonl", "", "")
    else:  # old layout: one trainer per arm sub-directory
        for sub in sorted(p for p in directory.iterdir() if p.is_dir()):
            if (sub / "trainer.jsonl").exists():
                trainers.append(sub)
                add_trainer_events(steps, yields, sub / "trainer.jsonl",
                                   canonical(sub.name), "stock")
    # Old trainers log a yield both in the step event and standalone; keep one.
    unique = []
    for yield_event in yields:
        key = (yield_event.get("arm"), yield_event.get("where"),
               round(yield_event["seen"], 2), round(yield_event["resumed"], 2))
        if key not in {k for k, _ in unique}:
            unique.append((key, yield_event))
    yields = [event for _, event in unique]
    reqs = [e for e in events if e["kind"] == "request" and e["tag"] != "warm"]
    for req in reqs:
        req["arm"] = canonical(req["arm"])
    # Solo requests have no arrival event; pair the others by order and time.
    arrivals = sorted((e for e in events if e["kind"] == "arrive"),
                      key=lambda e: e["wall"])
    index = 0
    solo_seen = 0
    for req in sorted(reqs, key=lambda e: e["t0"]):
        if (index < len(arrivals) and
                0 <= req["t0"] - arrivals[index]["wall"] < 5 and
                arrivals[index]["tag"] == req["tag"]):
            req["pos"], req["rep"] = arrivals[index].get(
                "pos"), arrivals[index].get("rep")
            index += 1
        else:
            req["pos"], req["rep"] = None, solo_seen // 2
            solo_seen += 1
    run = dict(name=name,
               dir=directory,
               gpustat=gpustat,
               gpusum=gpusum,
               events=events,
               reqs=reqs,
               steps=steps,
               yields=yields,
               trainers=trainers)
    return run


def add_metrics(run):
    # Baseline per arm: request-free steps inside that arm's windows.
    for req in run["reqs"]:
        arm = req["arm"]
        arm_steps = [s for s in run["steps"] if s["arm"] == arm]
        windows = [(r["t0"] - 0.05, r["t_done"] + 0.05)
                   for r in run["reqs"]
                   if r["arm"] == arm]
        free = [
            s["s"]
            for s in arm_steps
            if not any(a <= s["wall"] and s["start"] <= b for a, b in windows)
        ]
        base = st.median(free) if free else None
        req["base"] = base
        hit = [s for s in arm_steps if s["start"] <= req["t0"] <= s["wall"]]
        step = min(hit, key=lambda s: s["wall"] - s["start"]) if hit else None
        req["step_s"] = step["s"] if step else None
        req["pos_actual"] = (req["t0"] -
                             step["start"]) / base if step and base else None
        req["stretch"] = step["s"] - base if step and base else None
        # A yield belongs to the request whose arrival opened the flag: seen is
        # written at the checkpoint between arrival and the end of the answer.
        overlapping = [
            y for y in run["yields"] if y["arm"] == arm and req["t0"] -
            0.02 <= y["seen"] <= req["t_done"] + 0.05
        ]
        if arm in ("ours", "step", "ours_first", "release_all"):
            req["pause"] = sum(y["resumed"] - y["seen"] for y in overlapping)
        elif arm == "suspend":
            stops = [
                e for e in run["events"] if e["kind"] == "sigstop" and
                canonical(e["arm"]) == arm and e["wall"] <= req["t0"] + 0.5
            ]
            conts = [
                e for e in run["events"] if e["kind"] == "sigcont" and
                canonical(e["arm"]) == arm and e["wall"] >= req["t0"]
            ]
            first = max(stops, key=lambda e: e["wall"]) if stops else None
            last = min(conts, key=lambda e: e["wall"]) if conts else None
            req["pause"] = last["wall"] - first[
                "wall"] if first and last else None
        elif arm == "restart":
            events = [
                e for e in run["events"] if e["kind"] == "restart" and
                e["arm"] == arm and req["t0"] <= e["wall"] <= req["t_done"] + 60
            ]
            event = min(events, key=lambda e: e["wall"]) if events else None
            req["pause"] = (event["kill_s"] + event["answer_s"] +
                            event["relaunch_s"]) if event else None
            req["lost_s"] = event["lost_s"] if event else None
            req["lost_steps"] = event["lost_steps"] if event else None
        else:
            req["pause"] = 0.0
        if arm == "restart":
            req["train_added"] = (req["pause"] +
                                  req["lost_s"] if req["pause"] is not None and
                                  req["lost_s"] is not None else None)
        else:
            req["train_added"] = req["pause"] if arm in (
                "step", "ours_first", "release_all") else req["stretch"]
        req["f_pre"] = gpu_window(run["gpustat"], run["gpusum"],
                                  req["t0"] - 1.0, req["t0"])
        if arm in ("ours", "step", "ours_first", "release_all"):
            start = min((y["seen"] for y in overlapping), default=None)
        elif arm == "suspend":
            start = min(
                (e["wall"] for e in run["events"] if e["kind"] == "sigstop" and
                 canonical(e["arm"]) == arm and e["wall"] >= req["t0"] - 0.5),
                default=req["t0"])
        else:
            start = req["t0"]
        req["f_post"] = gpu_window(run["gpustat"], run["gpusum"], start, start +
                                   1.0) if start else None
        req["f_ans"] = gpu_window(run["gpustat"], run["gpusum"], req["t0"],
                                  req["t_done"])


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def show(values, digits=3):
    if not values:
        return "-"
    return f"{st.median(values):.{digits}f}"


def span(values, digits=2):
    if not values:
        return "-"
    return f"{st.median(values):.{digits}f} [{min(values):.{digits}f}-{max(values):.{digits}f}]"


def ratio(numer, denom, key):
    a = [r[key] for r in numer if r.get(key) is not None]
    b = [r[key] for r in denom if r.get(key) is not None]
    if not a or not b:
        return None
    pairs = [x / y for x in a for y in b]
    return st.median(a) / st.median(b), min(pairs), max(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--gpustat",
                    action="append",
                    default=[],
                    metavar="NAME=FILE")
    ap.add_argument("--gpusum",
                    default=GPUSUM,
                    help="path to the team's gpustat_sum.py")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    gps = {}
    for item in args.gpustat:
        name, path = item.split("=", 1)
        gps[name] = Path(path)
    runs = []
    for item in args.run:
        name, path = item.split("=", 1)
        path = Path(path)
        gp = gps.get(name)
        if gp is None:
            candidate = path.parent / f"{name}_gpustat.txt"
            gp = candidate if candidate.exists() else None
        run = load_run(name, path, gp, args.gpusum)
        add_metrics(run)
        runs.append(run)
    assert runs, "no --run given"

    print("== runs ==")
    for run in runs:
        arms = sorted({r["arm"] for r in run["reqs"]},
                      key=lambda a: ARM_ORDER.get(a, 99))
        print(
            f"  {run['name']:14s} requests={len(run['reqs']):3d} steps={len(run['steps']):4d} "
            f"arms={','.join(arms)} gpustat={'yes' if run['gpustat'] else 'no'}"
        )

    cells = {}
    for run in runs:
        for pos in sorted({r["pos"] for r in run["reqs"]},
                          key=lambda x: (x is None, x)):
            for tag in ("cold", "hot"):
                rows = [
                    r for r in run["reqs"]
                    if r["pos"] == pos and r["tag"] == tag
                ]
                for arm in sorted({r["arm"] for r in rows},
                                  key=lambda a: ARM_ORDER.get(a, 99)):
                    cells.setdefault(
                        (pos, tag, arm),
                        []).extend(r for r in rows if r["arm"] == arm)

    print(
        "\n== cells: TTFT and decode median [min-max] with p50/p90; training cost and H1 =="
    )
    print(
        f"{'arm':11s} {'pos':>4s} {'tag':4s} {'n':>2s} {'TTFT s p50 [p90]':>22s} "
        f"{'dec tok/s p50 [p90]':>20s} {'ptok':>5s} {'cached':>6s} {'stretch':>7s} "
        f"{'pause':>6s} {'train+':>6s} {'MHz pre->post':>16s} {'H1 %':>6s}")
    out = {"runs": {}, "cells": {}, "multiples": {}, "h1": {}}
    for (pos, tag, arm), rows in sorted(
            cells.items(),
            key=lambda kv:
        (kv[0][0] is None, kv[0][0], kv[0][1], ARM_ORDER.get(kv[0][2], 99))):
        ttft = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
        dec = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] is not None]
        ptw = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
        cached = [
            r["cached_tokens"] for r in rows if r["cached_tokens"] is not None
        ]
        pre = [r["f_pre"]["gpu_mhz"] for r in rows if r.get("f_pre")]
        post = [r["f_post"]["gpu_mhz"] for r in rows if r.get("f_post")]
        pre_m, post_m = st.median(pre) if pre else None, st.median(
            post) if post else None
        drop = (post_m / pre_m - 1) * 100 if pre_m and post_m else None
        print(
            f"{arm:11s} {('-' if pos is None else f'{pos:.2f}'):>4s} {tag:4s} {len(rows):>2d} "
            f"{f'{st.median(ttft):.2f} [{percentile(ttft, 90):.2f}]' if ttft else '-':>22s} "
            f"{f'{st.median(dec):.1f} [{percentile(dec, 90):.1f}]' if dec else '-':>20s} "
            f"{st.median(ptw) if ptw else 0:>5.0f} {show(cached, 0):>6s} "
            f"{show([r['stretch'] for r in rows if r['stretch'] is not None], 2):>7s} "
            f"{show([r['pause'] for r in rows if r['pause'] is not None], 2):>6s} "
            f"{show([r['train_added'] for r in rows if r['train_added'] is not None], 2):>6s} "
            f"{f'{pre_m:.0f}->{post_m:.0f}' if pre_m and post_m else '-':>16s} "
            f"{f'{drop:+.1f}' if drop is not None else '-':>6s}")
        key = f"{pos}_{tag}"
        out["cells"].setdefault(arm, {}).setdefault(key, {})["summary"] = dict(
            n=len(rows),
            ttft_p50=st.median(ttft) if ttft else None,
            ttft_p90=percentile(ttft, 90),
            ttft_raw=ttft,
            decode_p50=st.median(dec) if dec else None,
            decode_p90=percentile(dec, 90),
            decode_raw=dec,
            prompt_tokens=st.median(ptw) if ptw else None,
            cached_tokens=st.median(cached) if cached else None,
            stretch=st.median([
                r["stretch"] for r in rows if r["stretch"] is not None
            ]) if any(r["stretch"] is not None for r in rows) else None,
            pause=st.median(
                [r["pause"] for r in rows if r["pause"] is not None]) if any(
                    r["pause"] is not None for r in rows) else None,
            train_added=st.median([
                r["train_added"] for r in rows if r["train_added"] is not None
            ]) if any(r["train_added"] is not None for r in rows) else None,
            h1_pre_mhz=pre_m,
            h1_post_mhz=post_m,
            h1_delta_pct=drop)
        out["cells"][arm][key]["raw"] = [
            dict(rep=r["rep"],
                 pos_actual=r["pos_actual"],
                 ttft_s=r["ttft_s"],
                 decode_tok_s=r["decode_tok_s"],
                 step_s=r["step_s"],
                 stretch=r["stretch"],
                 pause=r["pause"],
                 train_added=r["train_added"],
                 gpu_mhz_pre=(r.get("f_pre") or {}).get("gpu_mhz"),
                 gpu_mhz_post=(r.get("f_post") or {}).get("gpu_mhz"))
            for r in rows
        ]

    print(
        "\n== multiples (TTFT: naive / ours; decode: ours / naive; >1 = ours better) =="
    )
    columns = ("step TTFT", "step dec", "suspend TTFT", "suspend dec",
               "bare TTFT", "bare dec", "rel_all TTFT", "rel_all dec",
               "restart TTFT", "restart dec")
    print(f"  {'pos':>4s} {'tag':4s}  " +
          "  ".join(f"{name:>16s}" for name in columns))
    for (pos, tag) in sorted({(k[0], k[1]) for k in cells},
                             key=lambda x: (x[0] is None, x[0], x[1])):
        arms = {
            arm: rows
            for (p, t, arm), rows in cells.items()
            if p == pos and t == tag
        }
        if "ours" not in arms:
            continue
        line, mult = [], {}
        for other in ("step", "suspend", "bare", "release_all", "restart"):
            if other not in arms:
                mult[other] = None
                line += ["-", "-"]
                continue
            ttft = ratio(arms[other], arms["ours"], "ttft_s")
            decode = ratio(arms["ours"], arms[other], "decode_tok_s")
            mult[other] = dict(ttft=ttft, decode=decode)
            line.append("-" if ttft is None else
                        f"{ttft[0]:.2f} [{ttft[1]:.2f}-{ttft[2]:.2f}]")
            line.append("-" if decode is None else
                        f"{decode[0]:.2f} [{decode[1]:.2f}-{decode[2]:.2f}]")
        print(f"  pos {str(pos):>4s} {tag:4s}  " +
              "  ".join(f"{x:>16s}" for x in line))
        out["multiples"][f"{pos}_{tag}"] = mult

    print(
        "\n== H1: GPU frequency before arrival vs after the yield (>10% drop = flagged) =="
    )
    for (pos, tag, arm), rows in sorted(
            cells.items(),
            key=lambda kv:
        (kv[0][0] is None, kv[0][0], kv[0][1], ARM_ORDER.get(kv[0][2], 99))):
        pre = [r["f_pre"]["gpu_mhz"] for r in rows if r.get("f_pre")]
        post = [r["f_post"]["gpu_mhz"] for r in rows if r.get("f_post")]
        if not pre or not post or arm == "solo":
            continue
        pre_m, post_m = st.median(pre), st.median(post)
        drop = (post_m / pre_m - 1) * 100 if pre_m else None
        print(
            f"  {arm:11s} pos {str(pos):>4s} {tag:4s}: {pre_m:.0f} -> {post_m:.0f} MHz "
            +
            (f"({drop:+.1f}%)" +
             ("  DROP>10%" if drop < -10 else "") if drop is not None else ""))
        out["h1"][f"{arm}_{pos}_{tag}"] = dict(pre=pre_m,
                                               post=post_m,
                                               delta_pct=drop)

    print(
        "\n== frequency mix across arms (median MHz while answering; >3% = MIXED) =="
    )
    out["frequency_mix"] = {}
    for (pos, tag) in sorted({(k[0], k[1]) for k in cells},
                             key=lambda x: (x[0] is None, x[0], x[1])):
        arms = {
            arm: rows
            for (p, t, arm), rows in cells.items()
            if p == pos and t == tag
        }
        mhz = {}
        for arm, rows in arms.items():
            values = [r["f_ans"]["gpu_mhz"] for r in rows if r.get("f_ans")]
            if values:
                mhz[arm] = st.median(values)
        if "ours" not in mhz:
            continue
        entry = {}
        for other in ("step", "suspend", "bare", "release_all", "restart"):
            if other not in mhz:
                continue
            diff = abs(mhz["ours"] - mhz[other]) / (
                (mhz["ours"] + mhz[other]) / 2)
            entry[other] = dict(mhz_ours=mhz["ours"],
                                mhz_other=mhz[other],
                                diff_pct=diff * 100,
                                mixed=diff > 0.03)
            print(
                f"  pos {str(pos):>4s} {tag:4s}: ours {mhz['ours']:.0f} vs {other} "
                f"{mhz[other]:.0f} MHz, {diff * 100:+.1f}%" +
                ("  MIXED" if diff > 0.03 else ""))
        out["frequency_mix"][f"{pos}_{tag}"] = entry

    print("\n== process memory (from trainer events) ==")
    gb = lambda event, key: ("-" if event.get(key) is None else
                             f"{event[key]:.2f}") if event else "-"
    for run in runs:
        for sub in run["trainers"]:
            for line in open(sub / "trainer.jsonl"):
                event = json.loads(line)
                if event["kind"] == "setup":
                    run["setup"] = event
                elif event["kind"] == "done":
                    run["done"] = event
        if "setup" in run:
            setup = run["setup"]
            print(
                f"  {run['name']:14s} setup footprint={gb(setup, 'footprint_gb')} GB "
                f"active={gb(setup, 'active_gb')} GB items={setup.get('items')} "
                f"swap={setup.get('swap')}")
        summary = run["dir"] / "budget_summary.json"
        if summary.exists():
            budget = json.loads(summary.read_text())
            print(
                f"  {run['name']:14s} budget: max={budget['max_gib']:.2f} GiB "
                f"over={budget['over']}/{budget['samples']} (limit {budget['limit_gib']} GiB)"
            )
        if "done" in run:
            done = run["done"]
            print(
                f"  {run['name']:14s} done peak_mx={gb(done, 'peak_gb')} GB "
                f"peak_footprint={gb(done, 'peak_footprint_gb')} GB swap={done.get('swap')}"
            )
        out["runs"][run["name"]] = dict(
            requests=len(run["reqs"]),
            steps=len(run["steps"]),
            setup={
                k: v
                for k, v in (run.get("setup") or {}).items()
                if k.endswith("_gb") or k in ("items", "swap")
            },
            done={
                k: v
                for k, v in (run.get("done") or {}).items()
                if k.endswith("_gb") or k == "swap"
            })
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
