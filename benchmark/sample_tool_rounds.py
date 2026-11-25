"""Agent rounds for ``bench_elastic.py agent``: tool durations from real runs.

Reads S1's ``gaps.csv`` (one row per tool execution of a mini-swe-agent
trajectory: instance, turn ``k``, ``tool_exec_s``) and picks windows of ``n``
consecutive tool calls from one trajectory, so the durations keep their
order. Calls longer than 2 s are 0.6% of all, so a random window almost never
holds one; ``--long`` keeps only windows with exactly that many calls over
``--long-s`` (and none over ``--cap-s``), which the report must state.
Prints one JSON object per round: source, instance, first k, durations.

usage: sample_tool_rounds.py GAPS_CSV [--n 10] [--rounds 3] [--long 1]
"""
import argparse
import csv
import json
import random


def trajectories(path):
    """{(src, tag, group, iid): [tool_exec_s in turn order]}."""
    runs = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["src"], row["tag"], row["group"], row["iid"])
            runs.setdefault(key, []).append(
                (int(row["k"]), float(row["tool_exec_s"])))
    return {key: [s for _, s in sorted(turns)] for key, turns in runs.items()}


def windows(runs, n, long, long_s, cap_s):
    out = []
    for key, durations in sorted(runs.items()):
        for start in range(len(durations) - n + 1):
            window = durations[start:start + n]
            if (sum(s > long_s for s in window) == long and
                    max(window) <= cap_s):
                out.append((key, start, window))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gaps_csv")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--long", type=int, default=1)
    ap.add_argument("--long-s", type=float, default=2.0)
    ap.add_argument("--cap-s", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pool = windows(trajectories(args.gaps_csv), args.n, args.long, args.long_s,
                   args.cap_s)
    picks = random.Random(args.seed).sample(pool, args.rounds)
    for key, start, window in picks:
        print(
            json.dumps({
                "source": list(key),
                "first_k": start,
                "pool": len(pool),
                "tools_s": [round(s, 4) for s in window],
            }))


if __name__ == "__main__":
    main()
