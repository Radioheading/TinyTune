"""M4 loss check (#16 criterion 3): M5 paired per-step loss differences.

For each training seed, C - A (official-denominator group f60) and B' - A'
(strict group s60) are taken step by step on M5 (same seed, same noise) and
averaged over all 500 steps and over the last 50. Directories are the
60-layer relay layout of #16 (QX4 09:0x); ``A2loss`` holds only the loss csv
of A', whose adapter is bit-identical to A; without it A stands in for A'
(recorded as ``A2_source``). The
same statistics of h200 dog naive - none (``gate1/dog``, seeds 0-2) sit next
to them. Writes one JSON.

usage: python benchmark/m4_loss.py --m4 DIR --gate1 DIR --out OUT_JSON
"""
import argparse
import csv
import json
import os

M5_ARMS = {"A": "A", "C": "C", "A2": "A2loss", "B2": "B2"}
STEPS = 500
TAIL = 50


def read_jsonl(path):
    """Per-step loss of an h200 run (loss.jsonl)."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["loss"] for line in f]


def read_csv(path):
    """Per-step loss of an M5 run (one row per step)."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [float(r["loss"]) for r in rows]


def paired(x, y):
    """Mean of x - y over all steps and over the last TAIL steps."""
    assert len(x) == len(y) == STEPS, (len(x), len(y))
    d = [a - b for a, b in zip(x, y)]
    return {"mean500": sum(d) / STEPS, "mean_last50": sum(d[-TAIL:]) / TAIL}


def m5_loss(m4, arm, seed):
    """Loss of one M5 run from the single csv in its relay directory."""
    run = os.path.join(m4, f"{M5_ARMS[arm]}_s{seed}")
    csvs = [f for f in os.listdir(run) if f.endswith(".csv")]
    assert len(csvs) == 1, (run, csvs)
    return read_csv(os.path.join(run, csvs[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m4", required=True)
    parser.add_argument("--gate1", required=True, help="gate1/dog directory")
    parser.add_argument("--m5_seeds", default="0,1")
    parser.add_argument("--h200_seeds", default="0,1,2")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    m5 = {}
    for seed in map(int, args.m5_seeds.split(",")):
        a = m5_loss(args.m4, "A", seed)
        a2_dir = M5_ARMS["A2"]
        have_a2 = os.path.isdir(os.path.join(args.m4, f"{a2_dir}_s{seed}"))
        a2 = m5_loss(args.m4, "A2", seed) if have_a2 else a
        m5[f"s{seed}"] = {
            "C-A": paired(m5_loss(args.m4, "C", seed), a),
            "B2-A2": paired(m5_loss(args.m4, "B2", seed), a2),
            "A2-A": paired(a2, a) if have_a2 else None,
            "A2_source": "A2loss" if have_a2 else "A (adapter bit-identical)",
            "mean_A": sum(a) / len(a),
        }
    h200 = {}
    for seed in map(int, args.h200_seeds.split(",")):
        none = read_jsonl(
            os.path.join(args.gate1, f"none_s{seed}", "loss.jsonl"))
        naive = read_jsonl(
            os.path.join(args.gate1, f"w8a8g8_s{seed}", "loss.jsonl"))
        h200[f"s{seed}"] = {
            "naive-none": paired(naive, none),
            "mean_none": sum(none) / len(none),
        }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"m5": m5, "h200_dog": h200}, f, indent=1)


if __name__ == "__main__":
    main()
