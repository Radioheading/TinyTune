"""goal_1127 §1.1: S F FO FO F S summary from work/M5/e1/out/*.json."""
import json, glob, statistics, re, sys
rows = {}
for p in sorted(glob.glob('/Users/Shared/dev/scratch/inkling/work/M5/e1/out/20_M5L_e1_*.json')):
    if p.endswith('.config.json'): continue
    d = json.load(open(p)); tag = d['tag']; arm = re.match(r'20_M5L_e1_\d_(\w+?)_s\d', tag).group(1)
    g = d.get('gpu_summary_timed_window', {}).get('output', '')
    print(f"{tag:22s} total {d['total_s']:7.1f} s  sum {d['sum_step_times_s']:7.1f}  median {d['timed_step_stats']['median_s']*1e3:6.1f} ms  peak {d['peak_metal_bytes']/1e9:5.2f} GB  | {g}")
    rows.setdefault(arm, []).append(d)
def m(arm, key): return statistics.mean(r[key] for r in rows[arm])
def med(arm): return statistics.mean(r['timed_step_stats']['median_s'] for r in rows[arm])
for a, b in (('S', 'FO'), ('S', 'F'), ('F', 'FO')):
    if a in rows and b in rows:
        pairs = [ra['total_s'] / rb['total_s'] for ra, rb in zip(rows[a], rows[b] if a=='S' else rows[b])]
        print(f"{a}/{b}: total {m(a,'total_s')/m(b,'total_s'):.4f}x  sum-steps {m(a,'sum_step_times_s')/m(b,'sum_step_times_s'):.4f}x  median {med(a)/med(b):.4f}x  (n={len(rows[a])},{len(rows[b])})")
