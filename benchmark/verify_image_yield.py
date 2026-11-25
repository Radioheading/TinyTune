"""Independent recount of the chat-while-generating runs (#1, demo v3 beat 4).

Reads only the raw logs that ``bench_image_yield.py run`` leaves in each run
directory and none of its code:

* ``bench.jsonl`` ``request`` events: the driver's TTFT per request.
* ``gen/gen.jsonl`` ``step`` events (wall time each denoising step starts)
  and ``image`` events.

A step lasts from its start to the next step start of the same image, so the
last step of an image (which runs into the VAE decode) and step 0 (prompt
encoding, warm-up) are never used. The baseline step is the median of the
remaining steps that overlap no request window ``[t0, t_done]``. The
generator seconds lost to a request are ``sum(duration - baseline)`` over
the steps that overlap its window (yield pauses and GPU sharing both land
there). A request whose window runs past the last step with a known end is
marked ``covered: false``.

Example: python benchmark/verify_image_yield.py --out check.json RUN_DIR...
"""
import argparse
import json
import statistics
from pathlib import Path


def read_events(path):
    """Events of one jsonl log."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def step_spans(gen_events):
    """(image, step, start, end) of every step with a following step."""
    steps = [e for e in gen_events if e["kind"] == "step"]
    spans = []
    for this, nxt in zip(steps, steps[1:]):
        if nxt["image"] == this["image"] and this["step"] >= 1:
            spans.append((this["image"], this["step"], this["at"], nxt["at"]))
    return spans


def overlaps(span, request):
    return span[2] < request["t_done"] and span[3] > request["t0"]


def check_run(run_dir):
    """Per request TTFT and lost generator seconds for one run."""
    bench = read_events(run_dir / "bench.jsonl")
    gen = read_events(run_dir / "gen" / "gen.jsonl")
    requests = [
        e for e in bench
        if e["kind"] == "request" and e["arm"] not in ("warm", "solo")
    ]
    solo = [e for e in bench if e["kind"] == "request" and e["arm"] == "solo"]
    spans = step_spans(gen)
    free = [
        s[3] - s[2] for s in spans if not any(overlaps(s, r) for r in requests)
    ]
    base = statistics.median(free) if free else None
    rows = []
    for r in requests:
        hit = [s for s in spans if overlaps(s, r)]
        rows.append({
            "tag": r["tag"],
            "pos": r["pos"],
            "rep": r["rep"],
            "mode": r["mode"],
            "ttft_s": r["ttft_s"],
            "steps_overlapped": len(hit),
            # False when the window runs past the last step with a known end.
            "covered": bool(spans) and spans[-1][3] >= r["t_done"],
            "lost_s": sum(s[3] - s[2] - base for s in hit) if hit else 0.0,
        })
    images = [e for e in gen if e["kind"] == "image"]
    return {
        "run":
            run_dir.name,
        "base_step_s":
            base,
        "free_steps":
            len(free),
        "requests":
            rows,
        "solo_ttft_s": {
            tag: [e["ttft_s"] for e in solo if e["tag"] == tag]
            for tag in ("cold", "hot")
        },
        "images": [{
            "image": e["image"],
            "total_s": e["total_s"],
            "paused_s": e.get("paused_s"),
        } for e in images],
    }


def table(runs):
    """Median TTFT and lost seconds per (mode, pos, tag)."""
    cells = {}
    for run in runs:
        for r in run["requests"]:
            cells.setdefault((r["mode"], r["pos"], r["tag"]), []).append(r)
    out = []
    for (mode, pos, tag), rows in sorted(cells.items(),
                                         key=lambda kv: str(kv[0])):
        out.append({
            "mode": mode,
            "pos": pos,
            "tag": tag,
            "n": len(rows),
            "ttft_s_median": statistics.median(r["ttft_s"] for r in rows),
            "ttft_s": [r["ttft_s"] for r in rows],
            "lost_s_median": statistics.median(r["lost_s"] for r in rows),
            "uncovered": sum(not r["covered"] for r in rows),
            "lost_s": [r["lost_s"] for r in rows],
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = [check_run(run) for run in args.runs]
    result = {"runs": runs, "table": table(runs)}
    Path(args.out).write_text(json.dumps(result, indent=1))
    for row in result["table"]:
        print(f"{row['mode']:5s} pos {row['pos']} {row['tag']:4s} "
              f"n={row['n']} ttft {row['ttft_s_median']:.3f} s "
              f"lost {row['lost_s_median']:.2f} s")


if __name__ == "__main__":
    main()
