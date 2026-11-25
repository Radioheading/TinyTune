#!/usr/bin/env python3
"""Generate one A B B A timing group as adjacent queue items (issue #4).

Each segment is one process writing the usual JSON, per-step loss CSV, gpustat
recording and final LoRA; by default each segment is its own queue item. Items
share a prefix and carry a sequence number, so the runner (which sorts by file
name) runs them back to back. Use --single-item to put every segment of a
group into one short item (the 20-step smoke, kind=c).

Arms are given as ``--arm LABEL=key=value;...``. Keys: name, runner (mflux or
int8), drop, gc, low_ram (on/off), quantize (none/4/8), fused (int8 only;
passes --fused to benchmark/int8_baseline.py), bf16_attention (int8 only,
needs fused=on; passes --bf16-attention), rounding (int8 only, e.g.
stochastic), smooth_calib and smooth_alpha (int8 only, SmoothQuant), repo
and python (per-arm overrides).

``--runner-arg`` appends an extra flag to every segment (e.g. a sigma grid
shared by all arms).

Example (four arms, 20 steps, one item):
  python benchmark/gen_abba_queue.py --single-item --group smoke_arms20 \
    --prefix 05_DA --steps 20 --kind c --timeout 240 --idle 2 --warmup 0 \
    --arm "A=name=bf16res;runner=mflux;drop=off" \
    --arm "B=name=bf16drop;runner=mflux;drop=on" \
    --arm "C=name=int8drop;runner=int8;drop=on" \
    --arm "D=name=int8res;runner=int8;drop=off" \
    --pattern ABCD --seeds 0,0,0,0 \
    --work-root /Users/Shared/dev/scratch/inkling/work/DA/smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shlex
import subprocess
from pathlib import Path

_RUNNERS = {"mflux": "mflux_baseline.py", "int8": "int8_baseline.py"}
_ARM_KEYS = {
    "name", "runner", "drop", "gc", "low_ram", "quantize", "fused",
    "bf16_attention", "rounding", "smooth_calib", "smooth_alpha", "repo",
    "python"
}
_ROUNDINGS = {"nearest", "stochastic"}


@dataclasses.dataclass(frozen=True)
class Arm:
    """One timing arm: which entry point and which conditions it runs."""
    label: str
    name: str
    runner: str
    drop: bool
    gc: bool
    low_ram: bool
    quantize: str
    fused: bool
    bf16_attention: bool
    rounding: str
    smooth_calib: str | None
    smooth_alpha: str | None
    repo: str
    python: str


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm",
                        action="append",
                        required=True,
                        metavar="LABEL=SPEC",
                        help="Arm definition; repeat.")
    parser.add_argument("--pattern",
                        required=True,
                        help="One arm label per segment, e.g. ABBA.")
    parser.add_argument("--seeds",
                        required=True,
                        help="One seed per segment, e.g. 0,0,1,1.")
    parser.add_argument("--group", required=True, help="Group name.")
    parser.add_argument("--prefix",
                        default="10_DA",
                        help="Queue item prefix (default 10_DA).")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--timeout",
                        type=int,
                        default=900,
                        help="Per-item timeout in seconds.")
    parser.add_argument("--kind", default="t", choices=("c", "t"))
    parser.add_argument("--idle",
                        type=int,
                        default=60,
                        help="Idle seconds before loading the model.")
    parser.add_argument("--warmup",
                        type=int,
                        default=40,
                        help="Leading steps excluded from statistics.")
    parser.add_argument(
        "--config", default="examples/dreambooth/mflux_klein_base4b_512.json")
    parser.add_argument(
        "--data",
        default="/Users/Shared/dev/scratch/inkling/work/DA/data/dog512")
    parser.add_argument("--work-root",
                        type=Path,
                        required=True,
                        help="Root for this group's out/, loss/ and runs/.")
    parser.add_argument("--queue",
                        type=Path,
                        default=Path("/Users/Shared/dev/scratch/inkling/queue"))
    parser.add_argument("--repo", default="/Users/Shared/dev/scratch/tt_DA")
    parser.add_argument("--python",
                        default=("/Users/Shared/dev/scratch/inkling/work/W4/"
                                 "venv_mflux/bin/python"))
    parser.add_argument("--hf-cache",
                        default="/Users/Shared/dev/scratch/inkling/work/WF/hf")
    parser.add_argument("--runner-arg",
                        action="append",
                        default=[],
                        metavar="ARG",
                        help="Extra argument appended to every segment, e.g. "
                        "--runner-arg '--sigma-grid-steps 28'; repeat.")
    parser.add_argument("--single-item",
                        action="store_true",
                        help="Put all segments in one item (smoke).")
    parser.add_argument("--note", default="", help="Manifest note.")
    parser.add_argument("--dry-run",
                        action="store_true",
                        help="Print the items without writing them.")
    return parser.parse_args()


def _split_arm(text: str) -> tuple[str, dict[str, str]]:
    assert "=" in text, f"arm {text!r} needs LABEL=key=value;..."
    label, rest = text.split("=", 1)
    spec = {}
    for part in rest.split(";"):
        if not part:
            continue
        assert "=" in part, f"arm {label}: {part!r} is not key=value"
        key, value = part.split("=", 1)
        assert key in _ARM_KEYS, f"arm {label}: unknown key {key!r}"
        assert key not in spec, f"arm {label}: repeated key {key!r}"
        spec[key] = value
    return label, spec


def _binary(value: str, key: str) -> bool:
    assert value in ("on", "off"), f"{key} must be on or off, got {value!r}"
    return value == "on"


def _make_arm(text: str, args: argparse.Namespace) -> Arm:
    label, spec = _split_arm(text)
    assert label, "empty arm label"
    runner = spec.get("runner", "mflux")
    assert runner in _RUNNERS, f"arm {label}: runner must be mflux or int8"
    quantize = spec.get("quantize", "none")
    assert quantize in ("none", "4", "8"), f"arm {label}: bad quantize"
    if runner == "int8":
        assert quantize == "none", (
            f"arm {label}: int8 arm replaces the linears itself; keep "
            "quantize=none")
    fused = _binary(spec.get("fused", "off"), "fused")
    bf16_attention = _binary(spec.get("bf16_attention", "off"),
                             "bf16_attention")
    rounding = spec.get("rounding", "nearest")
    smooth_calib = spec.get("smooth_calib")
    smooth_alpha = spec.get("smooth_alpha")
    if runner == "mflux":
        assert (not fused and not bf16_attention and rounding == "nearest" and
                smooth_calib is None), (
                    f"arm {label}: fused/bf16_attention/rounding/smooth need "
                    "runner=int8")
    assert not bf16_attention or fused, (
        f"arm {label}: bf16_attention needs the fused attention path")
    assert (smooth_calib is None) == (smooth_alpha is None), (
        f"arm {label}: give both smooth_calib and smooth_alpha")
    assert rounding in _ROUNDINGS, f"arm {label}: bad rounding {rounding!r}"
    return Arm(label=label,
               name=spec.get("name", label),
               runner=runner,
               drop=_binary(spec.get("drop", "off"), "drop"),
               gc=_binary(spec.get("gc", "off"), "gc"),
               low_ram=_binary(spec.get("low_ram", "off"), "low_ram"),
               quantize=quantize,
               fused=fused,
               bf16_attention=bf16_attention,
               rounding=rounding,
               smooth_calib=smooth_calib,
               smooth_alpha=smooth_alpha,
               repo=spec.get("repo", args.repo),
               python=spec.get("python", args.python))


def _arm_flags(arm: Arm) -> list[str]:
    flags = [
        f"--quantize {arm.quantize}",
        f"--gradient-checkpointing {'on' if arm.gc else 'off'}",
        f"--low-ram {'on' if arm.low_ram else 'off'}",
    ]
    if arm.drop:
        flags.append("--drop-weights")
    if arm.fused:
        flags.append("--fused")
    if arm.bf16_attention:
        flags.append("--bf16-attention")
    if arm.rounding != "nearest":
        flags.append(f"--grad-rounding {arm.rounding}")
    if arm.smooth_calib:
        flags.append(f"--smooth-calib {shlex.quote(arm.smooth_calib)}")
        flags.append(f"--smooth-alpha {arm.smooth_alpha}")
    return flags


def _segment_command(arm: Arm, args: argparse.Namespace, tag: str,
                     seed: int) -> str:
    work = args.work_root.resolve()
    parts = [
        f"{shlex.quote(arm.python)} -u benchmark/{_RUNNERS[arm.runner]}",
        f"--config {shlex.quote(args.config)}",
        f"--data {shlex.quote(args.data)}",
        f"--steps {args.steps}",
        *_arm_flags(arm),
        *args.runner_arg,
        f"--seed {seed}",
        f"--warmup-steps {args.warmup}",
        f"--idle-s {args.idle}",
        f"--gpustat {shlex.quote(str(args.queue.parent / 'tools/gpustat.sh'))}",
        "--gpustat-sum " +
        shlex.quote(str(args.queue.parent / "tools/gpustat_sum.py")),
        f"--loss-out {shlex.quote(str(work / 'loss' / (tag + '.csv')))}",
        f"--tag {shlex.quote(tag)}",
        f"--out {shlex.quote(str(work / 'out' / (tag + '.json')))}",
        f"--run-root {shlex.quote(str(work / 'runs'))}",
    ]
    return " \\\n  ".join(parts)


def _segment_block(arm: Arm, command: str) -> str:
    return "\n".join([
        f"export PYTHONPATH={shlex.quote(arm.repo)}",
        f"cd {shlex.quote(arm.repo)}",
        command,
        "rc=$?",
        '[ "$rc" -eq 0 ] || exit "$rc"',
    ])


def _item_text(args: argparse.Namespace, segments: list[dict], first: int,
               item_names: list[str]) -> str:
    lines = [
        f"# timeout={args.timeout}",
        f"# kind={args.kind}",
        f"# {args.group}: {args.steps} steps, {args.pattern}, "
        f"segments {first + 1}-{first + len(segments)}; see #4.",
        f"export HF_HUB_CACHE={shlex.quote(args.hf_cache)}",
        "export HF_HUB_OFFLINE=1",
        "pmset -g | grep powermode",
    ]
    if first:
        previous = item_names[first - 1]
        lines.append(
            f"[ -e {shlex.quote(str(args.queue / 'done' / previous))} ] || "
            f"{{ echo {shlex.quote(previous + ' not done')}; exit 1; }}")
    for segment in segments:
        lines.append("")
        lines.append(_segment_block(segment["arm"], segment["command"]))
    return "\n".join(lines) + "\n"


def _check_free(args: argparse.Namespace, name: str) -> None:
    for folder in ("items", "done", "fail"):
        path = args.queue / folder / (name +
                                      (".sh" if folder == "items" else ""))
        assert not path.exists(), (
            f"{path} already exists; rerun under a new --group")


def main() -> None:
    args = _parse_args()
    pattern = list(args.pattern)
    seeds = [int(value) for value in args.seeds.split(",")]
    assert len(seeds) == len(pattern), (
        f"{len(pattern)} pattern letters but {len(seeds)} seeds")
    arms = {}
    for text in args.arm:
        arm = _make_arm(text, args)
        assert arm.label not in arms, f"duplicate arm {arm.label}"
        arms[arm.label] = arm
    assert set(pattern) <= set(arms), (
        f"pattern {args.pattern} uses undefined arms {set(pattern) - set(arms)}"
    )
    names = [arm.name for arm in arms.values()]
    assert len(set(names)) == len(names), f"arm names repeat: {names}"
    args.work_root.mkdir(parents=True, exist_ok=True)

    segments = []
    for position, (label, seed) in enumerate(zip(pattern, seeds), start=1):
        arm = arms[label]
        tag = f"{args.group}_{position:02d}_{arm.name}_s{seed}"
        segments.append({
            "position": position,
            "label": label,
            "tag": tag,
            "seed": seed,
            "arm": arm,
            "command": _segment_command(arm, args, tag, seed),
        })

    items = []
    if args.single_item:
        name = f"{args.prefix}_{args.group}"
        items.append({"name": name, "segments": segments, "first": 0})
    else:
        for position, segment in enumerate(segments):
            item = f"{args.prefix}_{segment['tag']}"
            items.append({
                "name": item,
                "segments": [segment],
                "first": position
            })
    item_names = [item["name"] for item in items]
    for item in items:
        name = item["name"]
        _check_free(args, name)
        text = _item_text(args, item["segments"], item["first"], item_names)
        if args.dry_run:
            print(f"=== {name}.sh\n{text}")
            continue
        target = args.queue / "items" / (name + ".sh")
        tmp = target.with_name("." + target.name + ".tmp")
        tmp.write_text(text)
        tmp.chmod(0o755)
        tmp.replace(target)
        print(f"queued {target}")

    manifest = {
        "group":
            args.group,
        "pattern":
            args.pattern,
        "seeds":
            seeds,
        "steps":
            args.steps,
        "idle_s":
            args.idle,
        "warmup_steps":
            args.warmup,
        "config":
            args.config,
        "data":
            args.data,
        "work_root":
            str(args.work_root.resolve()),
        "queue":
            str(args.queue.resolve()),
        "commit":
            subprocess.run(["git", "-C", args.repo, "rev-parse", "HEAD"],
                           capture_output=True,
                           check=True).stdout.decode().strip(),
        "note":
            args.note,
        "runner_args":
            args.runner_arg,
        "items": [{
            "name":
                item["name"],
            "segments": [{
                "tag": segment["tag"],
                "arm": segment["label"],
                "name": segment["arm"].name,
                "runner": segment["arm"].runner,
                "seed": segment["seed"],
                "repo": segment["arm"].repo,
                "command": segment["command"],
            } for segment in item["segments"]],
        } for item in items],
    }
    if not args.dry_run:
        path = args.work_root / f"abba_{args.group}.json"
        path.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
