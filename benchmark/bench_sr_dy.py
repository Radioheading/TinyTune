"""Cost of stochastic rounding in the dY quantization (SR_DY, issue #10).

Times ``int8_gemm.quantize_rows(dY, s_w)`` with nearest vs stochastic
rounding on the dY shapes ``[M, N]`` of klein's 100 base linears, A B B A in
one process with a short idle before each segment (cold GPU, short segments:
a kernel-cost check, not the full timing protocol). The per-step difference
sums every layer's dY quantization once:

* 5 double-stream blocks, image and text stream each: q, k, v, out (N=3072),
  ff in (N=18432), ff out (N=3072);
* 20 single-stream blocks on all tokens: qkv + mlp in (N=27648), out (N=3072).
"""
import argparse
import json
import time

import mlx.core as mx

from tinytune import quant
from tinytune.ops import int8_gemm

CONFIGS = {"512": (1024, 512), "1024_edit": (8192, 512)}  # image, text tokens


def layer_shapes(image, text):
    """``{(M, N): dY quantizations per step}`` of the 100 base linears."""
    counts = {}
    for m, n, c in ((image, 3072, 5 * 5), (image, 18432, 5),
                    (text, 3072, 5 * 5), (text, 18432, 5),
                    (image + text, 27648, 20), (image + text, 3072, 20)):
        counts[m, n] = counts.get((m, n), 0) + c
    return counts


def _segment_ms(fn, reps):
    mx.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


def bench_shape(m, n, reps, idle):
    """A B B A mean ms per call of nearest (A) and stochastic (B) rounding."""
    dy = (mx.random.normal((m, n)) * 1e-3).astype(mx.bfloat16)
    s_w = mx.random.uniform(1e-3, 1e-2, (n,)).astype(mx.float32)
    seed = quant.sr_seed(0, 1, 2)
    arms = {
        "nearest": lambda: int8_gemm.quantize_rows(dy, s_w),
        "stochastic": lambda: int8_gemm.quantize_rows(dy, s_w, seed=seed),
    }
    for fn in arms.values():
        mx.eval(fn())
    ms = {"nearest": [], "stochastic": []}
    for arm in ("nearest", "stochastic", "stochastic", "nearest"):
        time.sleep(idle)
        ms[arm].append(round(_segment_ms(arms[arm], reps), 4))
    return ms


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--reps",
                        type=int,
                        default=50,
                        help="calls per segment")
    parser.add_argument("--idle",
                        type=float,
                        default=2.0,
                        help="seconds before each segment")
    parser.add_argument("--out", default="results/sr_dy_cost.json")
    args = parser.parse_args()
    result = {"reps_per_segment": args.reps, "idle_s": args.idle, "configs": {}}
    for name, (image, text) in CONFIGS.items():
        rows, step = [], {"nearest": 0.0, "stochastic": 0.0}
        for (m, n), count in layer_shapes(image, text).items():
            ms = bench_shape(m, n, args.reps, args.idle)
            mean = {arm: sum(v) / len(v) for arm, v in ms.items()}
            for arm in step:
                step[arm] += count * mean[arm]
            rows.append({
                "m":
                    m,
                "n":
                    n,
                "per_step":
                    count,
                "ms":
                    ms,
                "sr_over_nearest":
                    round(mean["stochastic"] / mean["nearest"], 3)
            })
            print(json.dumps({"config": name, **rows[-1]}), flush=True)
        result["configs"][name] = {
            "shapes": rows,
            "per_step_ms": {
                arm: round(v, 3) for arm, v in step.items()
            },
            "per_step_extra_ms": round(step["stochastic"] - step["nearest"], 3),
        }
        print(json.dumps({
            "config": name,
            **result["configs"][name]["per_step_ms"]
        }),
              flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
