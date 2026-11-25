"""Compare regenerated report files with the committed ones (#7, PI4 09:4x).

For each path relative to ``results/``: byte-equal, or for a JSON file the
same structure with every float within ``--tol`` (``args.out`` is ignored,
since it names the output path). Prints one line per file and exits 1 if any
file differs.

usage: python benchmark/compare_results.py --new DIR [--tol 1e-6] PATH ...
"""
import argparse
import filecmp
import json
import os
import sys


def json_diff(a, b, path=""):
    """Max |a - b| over the floats; raises AssertionError on other changes."""
    if isinstance(a, dict):
        assert set(a) == set(b), (path, sorted(set(a) ^ set(b)))
        worst = 0.0
        for k in a:
            if path == "" and k == "args":
                assert ({
                    x: y for x, y in a[k].items() if x != "out"
                } == {
                    x: y for x, y in b[k].items() if x != "out"
                }), path
                continue
            worst = max(worst, json_diff(a[k], b[k], f"{path}/{k}"))
        return worst
    if isinstance(a, list):
        assert len(a) == len(b), (path, len(a), len(b))
        return max((json_diff(x, y, path) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b)
    assert a == b, (path, a, b)
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", required=True, help="regenerated results/")
    parser.add_argument("--old", default="results")
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    bad = 0
    for p in args.paths:
        old, new = os.path.join(args.old, p), os.path.join(args.new, p)
        if not os.path.exists(new):
            print(f"MISSING {p}")
            bad += 1
        elif filecmp.cmp(old, new, shallow=False):
            print(f"BYTE-EQUAL {p}")
        elif p.endswith(".json"):
            with open(old, encoding="utf-8") as f, open(new,
                                                        encoding="utf-8") as g:
                try:
                    worst = json_diff(json.load(f), json.load(g))
                except AssertionError as e:
                    print(f"DIFF {p}: {e}")
                    bad += 1
                    continue
            ok = worst <= args.tol
            bad += not ok
            verdict = "NUMERIC-EQUAL" if ok else "DIFF"
            print(f"{verdict} {p} "
                  f"(max |diff| {worst:.3g}, tol {args.tol:g})")
        else:
            print(f"DIFF {p}")
            bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
