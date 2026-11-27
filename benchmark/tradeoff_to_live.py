#!/usr/bin/env python3
"""Convert tradeoff.py segments to demo v6's live JSON (demo/v6/LIVE_FORMAT.md).

usage: to_live.py OUT.json --turns 1 2 SEG_DIR...
Each SEG_DIR is one tradeoff.py segment (one arm); the first segment of each
arm given wins. Clock 0 = the start of the segment's training-alone window
(for no_train: the request phase start minus the same lead), so every arm's
turns keep the same send offsets; demo aligns the windows by t_send anyway.
Tokens are the server's stream chunks (one chunk per decoded token for
Splash; checked: chunk count vs completion_tokens is printed).
"""
import argparse
import json
from pathlib import Path

NAME = {
    "notrain": "no_train",
    "bare": "concurrent",
    "step": "step_yield",
    "ours": "block_yield"
}


def segment_events(seg):
    events = [
        json.loads(line)
        for line in (seg / "segment.jsonl").read_text().splitlines()
    ]
    return {e["kind"]: e for e in events}, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("segments", nargs="+")
    ap.add_argument("--turns", type=int, nargs="+", default=[1, 2])
    args = ap.parse_args()
    arms = {}
    meta = None
    for seg in map(Path, args.segments):
        first, _ = segment_events(seg)
        req = json.loads((seg / "requests.json").read_text())
        name = NAME[req["arm"]]
        if name in arms:
            continue
        start_args = first["start"]["args"]
        solo_end = first.get("solo_end")
        t_p0 = req["t_p0"]
        # Training-alone window start; no_train: the same lead before t_p0.
        zero = (solo_end["wall"] - solo_end["s"]
                if solo_end else t_p0 - start_args["solo_s"])
        train_steps = []
        log_path = seg / "trainer" / "trainer.jsonl"
        if log_path.exists():
            n = 0
            for line in log_path.read_text().splitlines():
                event = json.loads(line)
                if event["kind"] == "step" and event["wall"] >= zero:
                    n += 1
                    train_steps.append([round(event["wall"] - zero, 3), n])
        requests = []
        for turn in req["turns"]:
            if turn["k"] not in args.turns:
                continue
            tokens = [[round(t + t_p0 - zero, 4), text]
                      for t, text in turn["chunks"]]
            print(f"{seg.name}: turn {turn['k']} chunks {len(tokens)} vs "
                  f"completion_tokens {turn['completion_tokens']}")
            requests.append({
                "prompt": turn["question"],
                "t_send": round(turn["sent"] + t_p0 - zero, 4),
                "t_first": tokens[0][0] if tokens else None,
                "t_done": tokens[-1][0] if tokens else None,
                "tokens": tokens,
            })
        arms[name] = {
            "total_steps": 500,
            "train_steps": train_steps,
            "requests": requests,
            "segment": str(seg),
        }
        meta = meta or {
            "llm": "mlx-community/Qwen3.8-27B-4bit, Splash (splash-tt-k1)",
            "max_tokens": start_args["max_tokens"],
            "trainer": ("tinytune.sched.trainer --base int8 --fused "
                        "--big-kernels fo --big-any-mode (F+O), monster512"),
            "clock": "seconds from the start of the training-alone window",
        }
    out = {"meta": dict(meta, segments=args.segments), "arms": arms}
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("wrote", args.out, sorted(arms))


if __name__ == "__main__":
    main()
