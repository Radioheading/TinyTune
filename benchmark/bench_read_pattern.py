"""Read throughput of Splash's restore read pattern on an MLX 4-bit checkpoint.

Splash stages each MLX quantized tensor in tasks of about 1 MiB of image rows:
one pread of the codes and two small preads of the scales and biases (BF16,
1/16 of the codes each), on a thread per core, with F_NOCACHE (#6). This
times, over the same tensors of one checkpoint and the same thread count:
  triplet   that pattern
  codes     the codes reads alone
  merged    the codes, scales and biases of a whole tensor read in 4 MiB
            pieces (what staging the small tensors in one read would cost)
Before each pattern the page cache is pushed out by reading --evict files.

Example: python benchmark/bench_read_pattern.py DIR --evict A B --out r.json
"""
import argparse
import concurrent.futures
import fcntl
import json
import os
import struct
import threading
import time
from pathlib import Path

F_NOCACHE = 48
MIB = 1 << 20


def tensors(path):
    """(codes, scales, biases) byte ranges of each quantized tensor."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    base = 8 + size
    found = []
    for name, entry in header.items():
        if not name.endswith(".weight") or entry["dtype"] != "U32":
            continue
        stem = name[:-len(".weight")]
        parts = [
            header.get(stem + s) for s in (".weight", ".scales", ".biases")
        ]
        if None in parts:
            continue
        found.append([(base + p["data_offsets"][0],
                       p["data_offsets"][1] - p["data_offsets"][0])
                      for p in parts])
    return found


def tasks(found, pattern):
    """Lists of (offset, bytes) reads, one list per task."""
    out = []
    for (c_at, c_len), (s_at, s_len), (b_at, b_len) in found:
        if pattern == "merged":
            for at, length in ((c_at, c_len), (s_at, s_len), (b_at, b_len)):
                out += [[(at + o, min(4 * MIB, length - o))]
                        for o in range(0, length, 4 * MIB)]
            continue
        pieces = max(1, c_len // MIB)
        for i in range(pieces):
            c0, c1 = c_len * i // pieces, c_len * (i + 1) // pieces
            s0, s1 = s_len * i // pieces, s_len * (i + 1) // pieces
            reads = [(c_at + c0, c1 - c0)]
            if pattern == "triplet":
                reads += [(s_at + s0, s1 - s0), (b_at + s0, s1 - s0)]
            out.append(reads)
    return out


def run(fd, work, threads):
    """Seconds and bytes to run every task's preads on `threads` threads."""
    largest = max(n for t in work for _, n in t)
    local = threading.local()

    def task(reads):
        if not hasattr(local, "buffer"):
            local.buffer = memoryview(bytearray(largest))
        for at, n in reads:
            os.preadv(fd, [local.buffer[:n]], at)
        return sum(n for _, n in reads)

    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(task, work))
    return time.monotonic() - start, total


def evict(paths):
    """Read `paths` through the page cache to push the checkpoint out."""
    for path in paths:
        with open(path, "rb", buffering=0) as f:
            while f.read(64 * MIB):
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("--evict", nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--patterns",
                        nargs="+",
                        default=["triplet", "codes", "merged", "triplet"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    files = sorted(Path(args.model_dir, "target").glob("*.safetensors"))
    rows = []
    for pattern in args.patterns:
        evict(args.evict)
        seconds = total = 0.0
        for path in files:
            fd = os.open(path, os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            s, n = run(fd, tasks(tensors(path), pattern), args.threads)
            os.close(fd)
            seconds += s
            total += n
        rows.append({
            "pattern": pattern,
            "seconds": seconds,
            "gb": total / 1e9,
            "gb_s": total / 1e9 / seconds
        })
        print(json.dumps(rows[-1]), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "measured once per pattern",
                "threads": args.threads,
                "rows": rows
            },
            f,
            indent=1)


if __name__ == "__main__":
    main()
