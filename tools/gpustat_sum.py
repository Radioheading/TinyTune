#!/usr/bin/env python3
"""Summarize a gpustat recording: gpustat_sum.py FILE [HH:MM:SS HH:MM:SS]   (optional time window; lines are 'HH:MM:SS.mmm key=value ...')
Prints one line: n, active-weighted mean gpu_mhz (a trailing ~ = estimated mapping), mean p_avg, mean/max gpu_w, mean cpu_w, share of time idle, max die temperature."""
import sys

def hms(s):
    h, m, x = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(x)

rows = []
for l in open(sys.argv[1]):
    if l.startswith("#") or not l.strip():
        continue
    t = l.split()[0]
    d = {k: v for k, v in (x.split("=", 1) for x in l.split()[1:] if "=" in x)}
    rows.append((hms(t), d))
if len(sys.argv) >= 4:
    a, b = hms(sys.argv[2]), hms(sys.argv[3])
    rows = [r for r in rows if a <= r[0] <= b]
if not rows:
    sys.exit("no samples in the window")
def f(d, k):
    v = d.get(k, "n/a").rstrip("~")
    return None if v == "n/a" else float(v)
est = any(d.get("gpu_mhz", "").endswith("~") for _, d in rows)
w = [(1 - f(d, "idle_pct") / 100, f(d, "gpu_mhz")) for _, d in rows if f(d, "gpu_mhz") is not None and f(d, "idle_pct") is not None]
mhz = sum(a * m for a, m in w) / max(1e-9, sum(a for a, _ in w))
pavg = [f(d, "p_avg") for _, d in rows if f(d, "p_avg") is not None]
gw = [f(d, "gpu_w") for _, d in rows if f(d, "gpu_w") is not None]
cw = [f(d, "cpu_w") for _, d in rows if f(d, "cpu_w") is not None]
idle = [f(d, "idle_pct") for _, d in rows if f(d, "idle_pct") is not None]
tm = [f(d, "die_c_max") for _, d in rows if f(d, "die_c_max") is not None]
print("n=%d gpu_mhz=%.0f%s p_avg=%.2f gpu_w=%.1f(max %.1f) cpu_w=%.1f idle_pct=%.1f die_c_max=%s" % (
    len(rows), mhz, "~" if est else "", sum(pavg) / max(1, len(pavg)), sum(gw) / max(1, len(gw)), max(gw or [0]), sum(cw) / max(1, len(cw)),
    sum(idle) / max(1, len(idle)), "%.1f" % max(tm) if tm else "n/a"))
