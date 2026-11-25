"""Cold SSD read bandwidth with N concurrent F_NOCACHE readers.

Each level reads the same byte total (the model's restore bytes, 17.35 GB in
the P3-0 case) split into `threads` contiguous ranges: one thread per range,
each with its own file descriptor opened with F_NOCACHE, pread in 4 MiB
blocks. Before a level, `--evict-files` are read whole through the page cache
(no F_NOCACHE), so none of the model's pages can be resident. No sudo purge.

Usage:
  python benchmark/bench_ssd_parallel.py FILE... --total-bytes 17346609152 \
      --threads 1 2 4 8 --evict-files OTHER...
"""

# pylint: disable=consider-using-with

import argparse
import fcntl
import json
import os
import threading
import time

_CHUNK = 4 << 20


def read_whole(path, chunk=8 << 20):
    """Reads a file through the page cache, evicting what it displaces."""
    total = 0
    with open(path, "rb", buffering=0) as stream:
        while True:
            data = stream.read(chunk)
            if not data:
                break
            total += len(data)
    return total


def read_range(path, offset, length):
    """Reads [offset, offset + length) with F_NOCACHE; returns the bytes."""
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        buffer = bytearray(min(_CHUNK, length))
        view = memoryview(buffer)
        done = 0
        while done < length:
            want = min(len(buffer), length - done)
            count = os.preadv(fd, [view[:want]], offset + done)
            if count <= 0:
                raise OSError(f"{path} is shorter than its range")
            done += count
        return done
    finally:
        os.close(fd)


def ranges(files, total_bytes, threads):
    """`threads` contiguous ranges over the files' bytes, up to total_bytes."""
    result = [[] for _ in range(threads)]
    remaining = total_bytes
    for path in files:
        size = os.stat(path).st_size
        take = min(size, remaining)
        for index in range(threads):
            start = index * take // threads
            end = (index + 1) * take // threads
            if end > start:
                result[index].append((path, start, end - start))
        remaining -= take
        if remaining <= 0:
            break
    return result


def read_level(files, total_bytes, threads):
    """The wall time and GB/s of `threads` readers over the same byte total."""
    work = ranges(files, total_bytes, threads)
    errors = []
    start = threading.Barrier(threads + 1)

    def reader(parts):
        try:
            start.wait()
            for path, offset, length in parts:
                read_range(path, offset, length)
        except BaseException as error:  # surfaced on the main thread
            errors.append(error)

    workers = [threading.Thread(target=reader, args=(parts,)) for parts in work]
    for worker in workers:
        worker.start()
    began = time.perf_counter()
    start.wait()
    for worker in workers:
        worker.join()
    elapsed = time.perf_counter() - began
    if errors:
        raise errors[0]
    return {"threads": threads, "bytes": total_bytes, "seconds": elapsed,
            "gb_per_s": total_bytes / 1e9 / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--total-bytes", type=int, required=True)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--evict-files", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    levels = []
    for threads in args.threads:
        evicted = 0
        started = time.perf_counter()
        for path in args.evict_files:
            evicted += read_whole(path)
        evict_s = time.perf_counter() - started
        level = read_level(args.files, args.total_bytes, threads)
        level["evict_bytes"] = evicted
        level["evict_s"] = evict_s
        levels.append(level)
        print(json.dumps(level), flush=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(levels, stream, indent=1)


if __name__ == "__main__":
    main()
