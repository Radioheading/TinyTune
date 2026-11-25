"""Do decode-like and training-like GPU work overlap on the M5? (#6, PI6 15:5x)

Two workloads run alone and together, in an interleaved order of cells
(default ``a b ab ab b a a b ab``: every cell three times). Each worker loops
synchronous iterations during the windows it is given; its rate in a window
counts the iterations that start after ``--warm-s`` and end inside the
window. ``x = rate together / median rate alone`` per worker and
``S = x_a + x_b`` per together-window.

Workloads (``--pair A B``):

* ``D``: decode stand-in. ``--dec-layers`` layers of two 4-bit (group 64)
  ``mx.quantized_matmul`` GEMVs at batch 1 (``[h] -> [2f + h + kv]`` and
  ``[f + h] -> [h]``), chained; one pass over all weights = one token.
  Default shapes are 26.4e9 parameters, about 14.8 GB with scales / biases.
* ``T``: training stand-in. W8A8G8 forward (quantize + int8 GEMM) and dX
  (quantize with the ``s_w`` fold + int8 GEMM) for each klein 512^2 linear
  shape of ``bench_int8_gemm.KLEIN_512``; one pass = one iteration.
* ``S``: low-occupancy control. One threadgroup of 32 threads runs a
  dependent FMA chain of ``--spin`` steps, so one kernel uses one GPU core.

Modes:

* ``thread``: one process, one Python thread per worker. Each thread makes
  its own stream with ``mx.new_stream(mx.gpu)`` inside the thread and evals
  synchronously under ``mx.stream``. In MLX 0.32 every GPU stream owns a
  ``CommandEncoder`` with its own ``MTLCommandQueue``
  (``backend/metal/device.cpp``), registered in the creating thread's encoder
  map, and ``mx.eval`` releases the GIL, so the two threads submit to two
  queues independently.
* ``proc``: one process per worker (this script with ``--worker``); the
  driver hands both the same wall-clock window.
* ``--trainer-cmd``: worker B is a real trainer process
  (``benchmark/int8_baseline.py`` with ``--loss-out``) that steps without
  pause; the ``a`` cells run before it starts and after it exits, the ``b`` /
  ``ab`` cells while it runs. Its rate per window comes from the loss CSV.

``--gpustat FILE`` (recorded by the caller) adds the mean MHz / W / max die
temperature of every window. ``--collect`` merges run JSONs into one file.

Example: python benchmark/overlap_probe.py --mode thread --pair D T \
    --out run.json --gpustat gpustat.txt
"""
import argparse
import datetime
import json
import queue
import shlex
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx

from benchmark.bench_int8_gemm import KLEIN_512
from tinytune.ops import int8_gemm

SPIN_SOURCE = """
    float v = x[thread_position_in_grid.x];
    for (uint i = 0; i < spin[0]; ++i) {
        v = fma(v, 0.999f, 0.001f);
    }
    out[thread_position_in_grid.x] = v;
"""


def make_decode(args):
    """4-bit GEMV chain over ~27B parameters; returns (step, info)."""
    h, f, kv = args.dec_hidden, args.dec_ffn, args.dec_kv
    shapes = ((2 * f + h + kv, h), (h, f + h))
    layers = []
    nbytes = 0
    for _ in range(args.dec_layers):
        layer = []
        for n, k in shapes:
            w = mx.random.randint(0, 2**31 - 1, (n, k // 8),
                                  dtype=mx.int32).view(mx.uint32)
            scales = mx.random.uniform(0, 0.01,
                                       (n, k // 64)).astype(mx.bfloat16)
            biases = mx.random.uniform(-0.01, 0,
                                       (n, k // 64)).astype(mx.bfloat16)
            mx.eval(w, scales, biases)
            nbytes += w.nbytes + scales.nbytes + biases.nbytes
            layer.append((w, scales, biases))
        layers.append(layer)
    x0 = mx.random.normal((1, h)).astype(mx.bfloat16)
    mx.eval(x0)

    def step():
        x = x0
        for (w1, s1, b1), (w2, s2, b2) in layers:
            y = mx.quantized_matmul(x, w1, s1, b1, group_size=64, bits=4)
            x = mx.quantized_matmul(y[:, :f + h],
                                    w2,
                                    s2,
                                    b2,
                                    group_size=64,
                                    bits=4)
        return x

    params = args.dec_layers * sum(n * k for n, k in shapes)
    return step, {"params": params, "bytes_per_iter": nbytes}


def make_train(_):
    """W8A8G8 forward + dX GEMMs on the klein 512^2 shapes."""
    ops = []
    for _, m, k, n in KLEIN_512:
        x = mx.random.normal((m, k)).astype(mx.bfloat16)
        dy = mx.random.normal((m, n)).astype(mx.bfloat16)
        w_q, s_w = int8_gemm.quantize_rows((mx.random.normal(
            (n, k)) * 0.02).astype(mx.bfloat16))
        ones = mx.ones((k,), dtype=mx.float32)
        mx.eval(x, dy, w_q, s_w, ones)
        ops.append((x, dy, w_q, s_w, ones))

    def step():
        outs = []
        for x, dy, w_q, s_w, ones in ops:
            x_q, s_x = int8_gemm.quantize_rows(x)
            outs.append(int8_gemm.gemm(x_q, w_q, s_x, s_w))
            g_q, s_g = int8_gemm.quantize_rows(dy, s_w)
            outs.append(int8_gemm.gemm(g_q, w_q, s_g, ones, transpose_b=False))
        return outs

    flops = sum(4 * m * k * n for _, m, k, n in KLEIN_512)
    return step, {"int_ops_per_iter": flops}


def make_spin(args):
    """One 32-thread threadgroup spinning on a dependent FMA chain."""
    kernel = mx.fast.metal_kernel(name="overlap_spin",
                                  input_names=["x", "spin"],
                                  output_names=["out"],
                                  source=SPIN_SOURCE)
    x = mx.ones((32,), dtype=mx.float32)
    spin = mx.array([args.spin], dtype=mx.uint32)
    mx.eval(x, spin)

    def step():
        return kernel(inputs=[x, spin],
                      grid=(32, 1, 1),
                      threadgroup=(32, 1, 1),
                      output_shapes=[(32,)],
                      output_dtypes=[mx.float32])[0]

    return step, {"threadgroups": 1, "spin": args.spin}


WORKLOADS = {"D": make_decode, "T": make_train, "S": make_spin}


def run_window(step, t0, t1):
    """Loop ``step`` from wall time t0 to t1; [(start, end)] per iteration."""
    while time.time() < t0:
        time.sleep(0.001)
    iters = []
    while time.time() < t1:
        start = time.time()
        mx.eval(step())
        iters.append((start, time.time()))
    return iters


def thread_worker(kind, args, inbox, outbox):
    """Thread mode: own stream; windows from ``inbox``, results out."""
    stream = mx.new_stream(mx.gpu)
    with mx.stream(stream):
        step, info = WORKLOADS[kind](args)
        mx.eval(step())
        outbox.put(info)
        for window in iter(inbox.get, None):
            outbox.put(run_window(step, *window))
    outbox.put({"peak_bytes": mx.get_peak_memory()})


def proc_worker(kind, args):
    """Proc mode: the same protocol as JSON lines on stdin / stdout."""
    step, info = WORKLOADS[kind](args)
    mx.eval(step())
    print(json.dumps(info), flush=True)
    for line in sys.stdin:
        window = json.loads(line)
        if window is None:
            break
        print(json.dumps(run_window(step, *window)), flush=True)
    print(json.dumps({"peak_bytes": mx.get_peak_memory()}), flush=True)


class ThreadHandle:
    """Driver side of a thread worker."""

    def __init__(self, kind, args):
        self.inbox, self.outbox = queue.Queue(), queue.Queue()
        self.thread = threading.Thread(target=thread_worker,
                                       args=(kind, args, self.inbox,
                                             self.outbox))
        self.thread.start()

    def send(self, window):
        self.inbox.put(window)

    def recv(self):
        return self.outbox.get()

    def close(self):
        self.inbox.put(None)
        result = self.recv()
        self.thread.join()
        return result


class ProcHandle:
    """Driver side of a worker process."""

    def __init__(self, kind, argv):
        cmd = [sys.executable, "-u", __file__, "--worker", kind] + argv
        self.proc = subprocess.Popen(  # pylint: disable=consider-using-with
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True)

    def send(self, window):
        self.proc.stdin.write(json.dumps(window) + "\n")
        self.proc.stdin.flush()

    def recv(self):
        line = self.proc.stdout.readline()
        assert line, f"worker exited with {self.proc.wait()}"
        return json.loads(line)

    def close(self):
        self.send(None)
        result = self.recv()
        assert self.proc.wait() == 0, "worker failed"
        return result


def window_rate(iters, t0, warm_s):
    """Iterations per second over the iterations that start after warm-up."""
    kept = [(a, b) for a, b in iters if a >= t0 + warm_s]
    assert len(kept) >= 2, f"only {len(kept)} iterations in the window"
    return {
        "rate": len(kept) / (kept[-1][1] - kept[0][0]),
        "n": len(kept),
        "iter_s_median": statistics.median(b - a for a, b in kept),
    }


def trainer_steps(out_json, loss_csv):
    """[(start, end)] wall time of every trainer step from int8_baseline."""
    result = json.loads(Path(out_json).read_text())
    day = datetime.date.fromisoformat(result["started_at"][:10])
    first = datetime.datetime.combine(
        day, datetime.time.fromisoformat(result["step_window"][0]))
    base = first.timestamp()
    rows = Path(loss_csv).read_text().splitlines()[1:]
    return [(base + float(r.split(",")[1]), base + float(r.split(",")[2]))
            for r in rows]


def trainer_rate(steps, t0, t1, warm_s):
    """Steps per second over the steps that lie inside [t0 + warm, t1]."""
    kept = [(a, b) for a, b in steps if a >= t0 + warm_s and b <= t1]
    assert len(kept) >= 2, f"only {len(kept)} trainer steps in the window"
    return {
        "rate": len(kept) / (kept[-1][1] - kept[0][0]),
        "n": len(kept),
        "iter_s_median": statistics.median(b - a for a, b in kept),
    }


def _num(row, key):
    return float(row[key].rstrip("~"))


def gpu_stats(path, t0, t1):
    """Mean active MHz, mean W and max die C of gpustat lines in [t0, t1]."""
    day = datetime.datetime.fromtimestamp(t0).date()
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        stamp, *fields = line.split()
        t = datetime.datetime.combine(
            day, datetime.time.fromisoformat(stamp)).timestamp()
        if t0 <= t <= t1:
            rows.append(dict(f.split("=", 1) for f in fields))
    if not rows:
        return None
    active = [(1 - _num(r, "idle_pct") / 100, _num(r, "gpu_mhz")) for r in rows]
    return {
        "n":
            len(rows),
        "mhz":
            sum(a * m for a, m in active) /
            max(1e-9, sum(a for a, _ in active)),
        "idle_pct":
            statistics.mean(_num(r, "idle_pct") for r in rows),
        "gpu_w":
            statistics.mean(_num(r, "gpu_w") for r in rows),
        "die_c_max":
            max(_num(r, "die_c_max") for r in rows),
    }


def swap_used_mb():
    """``vm.swapusage`` used, in MB."""
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                         capture_output=True,
                         text=True,
                         check=True).stdout
    return float(out.split("used = ")[1].split("M")[0])


def _spread(values):
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values)
    }


def summarize(segments, warm_names):
    """Alone medians, x per together-window, S median / range."""
    alone = {}
    for name in warm_names:
        rates = [
            s["rates"][name]["rate"] for s in segments if s["cell"] == name
        ]
        alone[name] = {"median": statistics.median(rates), "all": rates}
    together = [s for s in segments if s["cell"] == "ab"]
    xs = {
        name: [
            s["rates"][name]["rate"] / alone[name]["median"] for s in together
        ] for name in warm_names
    }
    total = [sum(v) for v in zip(*xs.values())]
    return {
        "alone": alone,
        "x": {
            name: _spread(v) | {
                "all": v
            } for name, v in xs.items()
        },
        "S": _spread(total) | {
            "all": total
        },
    }


def drive(args, workload_argv):
    """Run the schedule; returns the result dict."""
    a_kind, b_kind = args.pair
    if args.mode == "thread":
        handles = {
            "a": ThreadHandle(a_kind, args),
            "b": ThreadHandle(b_kind, args)
        }
    else:
        handles = {"a": ProcHandle(a_kind, workload_argv)}
        if not args.trainer_cmd:
            handles["b"] = ProcHandle(b_kind, workload_argv)
    info = {name: h.recv() for name, h in handles.items()}
    swap_before = swap_used_mb()
    time.sleep(args.lead_idle_s)

    segments = []
    trainer = None
    for cell in args.order:
        if args.trainer_cmd and "b" in cell and trainer is None:
            trainer = subprocess.Popen(  # pylint: disable=consider-using-with
                shlex.split(args.trainer_cmd),
                stdout=sys.stderr)
            time.sleep(args.trainer_guard_s)
        if args.trainer_cmd and cell == "a" and trainer is not None:
            assert trainer.wait() == 0, "trainer failed"
            time.sleep(args.idle_s)
        t0 = time.time() + args.idle_s
        t1 = t0 + args.seg_s
        active = [n for n in cell if n in handles]
        for name in active:
            handles[name].send((t0, t1))
        while time.time() < t1:
            time.sleep(0.01)
        iters = {name: handles[name].recv() for name in active}
        segments.append({
            "cell": cell,
            "t0": t0,
            "t1": t1,
            "local": [
                datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-3]
                for t in (t0, t1)
            ],
            "rates": {
                n: window_rate(v, t0, args.warm_s) for n, v in iters.items()
            },
        })
    if trainer is not None:
        assert trainer.wait() == 0, "trainer failed"
        steps = trainer_steps(args.trainer_out, args.trainer_loss)
        for seg in segments:
            if "b" in seg["cell"]:
                seg["rates"]["b"] = trainer_rate(steps, seg["t0"], seg["t1"],
                                                 args.warm_s)
                assert steps[-1][1] > seg["t1"], "trainer ended inside a window"
    peaks = {name: h.close() for name, h in handles.items()}
    if args.gpustat:
        for seg in segments:
            seg["gpu"] = gpu_stats(args.gpustat, seg["t0"] + args.warm_s,
                                   seg["t1"])
            seg["gpu_idle_before"] = gpu_stats(args.gpustat,
                                               seg["t0"] - args.idle_s + 0.3,
                                               seg["t0"] - 0.1)
    return {
        "mode": args.mode,
        "pair": {
            "a": a_kind,
            "b": "trainer" if args.trainer_cmd else b_kind
        },
        "trainer_cmd": args.trainer_cmd,
        "order": args.order,
        "seg_s": args.seg_s,
        "idle_s": args.idle_s,
        "warm_s": args.warm_s,
        "workloads": info,
        "peak_bytes": peaks,
        "swap_mb": [swap_before, swap_used_mb()],
        "mlx": mx.__version__,
        "segments": segments,
        "summary": summarize(segments, ("a", "b")),
    }


def collect(out, paths):
    """Merge run JSONs (``label=path``) into one file with a short table."""
    runs = {}
    for item in paths:
        label, path = item.split("=", 1)
        runs[label] = json.loads(Path(path).read_text())
    table = {
        label: {
            "S": r["summary"]["S"],
            "x_a": r["summary"]["x"]["a"],
            "x_b": r["summary"]["x"]["b"],
            "pair": r["pair"],
            "mode": r["mode"],
        } for label, r in runs.items()
    }
    Path(out).write_text(json.dumps({"table": table, "runs": runs}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("thread", "proc"), default="thread")
    ap.add_argument("--pair",
                    nargs=2,
                    choices=tuple(WORKLOADS),
                    default=("D", "T"))
    ap.add_argument("--order",
                    nargs="+",
                    default="a b ab ab b a a b ab".split())
    ap.add_argument("--seg-s", type=float, default=6.0)
    ap.add_argument("--idle-s", type=float, default=2.0)
    ap.add_argument("--warm-s", type=float, default=0.5)
    ap.add_argument("--lead-idle-s", type=float, default=10.0)
    ap.add_argument("--dec-layers", type=int, default=80)
    ap.add_argument("--dec-hidden", type=int, default=5120)
    ap.add_argument("--dec-ffn", type=int, default=17408)
    ap.add_argument("--dec-kv", type=int, default=2048)
    ap.add_argument("--spin", type=int, default=1 << 20)
    ap.add_argument("--trainer-cmd", default="")
    ap.add_argument("--trainer-out", help="the trainer's --out JSON")
    ap.add_argument("--trainer-loss", help="the trainer's --loss-out CSV")
    ap.add_argument("--trainer-guard-s", type=float, default=30.0)
    ap.add_argument("--gpustat", default="")
    ap.add_argument("--out")
    ap.add_argument("--worker", choices=tuple(WORKLOADS))
    ap.add_argument("--collect", nargs="+", metavar="LABEL=PATH")
    args = ap.parse_args()
    if args.worker:
        proc_worker(args.worker, args)
        return
    if args.collect:
        collect(args.out, args.collect)
        return
    assert not args.trainer_cmd or args.mode == "proc", "trainer needs proc"
    workload_argv = [
        f"--dec-layers={args.dec_layers}", f"--dec-hidden={args.dec_hidden}",
        f"--dec-ffn={args.dec_ffn}", f"--dec-kv={args.dec_kv}",
        f"--spin={args.spin}"
    ]
    result = drive(args, workload_argv)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
