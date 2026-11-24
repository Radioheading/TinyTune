"""Cold SSD read bandwidth: the restore cost when the page cache is gone.

Reads a file that has not been touched recently with F_NOCACHE, in large
chunks, and reports GB/s. Pick a file larger than the read size that no
process has opened since boot (e.g. an unused model shard).

Usage: python benchmark/bench_ssd_read.py FILE [--gb 8]
"""
import argparse
import fcntl
import json
import os
import time

_CHUNK = 64 << 20


def read_uncached(path, nbytes):
    """Read nbytes from the start of path bypassing the page cache: seconds."""
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    buf = bytearray(_CHUNK)
    view = memoryview(buf)
    done = 0
    start = time.perf_counter()
    while done < nbytes:
        n = os.readv(fd, [view[:min(_CHUNK, nbytes - done)]])
        assert n > 0, f"{path} is shorter than {nbytes} bytes"
        done += n
    elapsed = time.perf_counter() - start
    os.close(fd)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file")
    parser.add_argument("--gb", type=float, default=8.0)
    args = parser.parse_args()
    nbytes = int(args.gb * 1e9)
    seconds = read_uncached(args.file, nbytes)
    print(
        json.dumps({
            "file": args.file,
            "gb": args.gb,
            "seconds": seconds,
            "gb_per_s": args.gb / seconds
        }))


if __name__ == "__main__":
    main()
