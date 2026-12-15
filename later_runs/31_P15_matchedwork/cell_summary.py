#!/usr/bin/env python3
"""Light summary for harness-cell jobs (31, 32, 35 style records).

usage: cell_summary.py <jsonl> <stage> <key1,key2,...>
Groups the stage's records by the key fields plus threads, takes medians over
reps, and prints speedup S_n = t_1/t_n, the total-energy ratio E_n/E_1 =
(P_n/P_1)/S_n and the dynamic ratio against the median in-session idle floor
P_r, ((P_n-P_r)/(P_1-P_r))/S_n. Medians only; intervals belong to the offline
analysis."""
import json
import statistics as st
import sys
from collections import defaultdict

path, stage, keys = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
recs = [json.loads(l) for l in open(path) if l.strip()]
idle = [r["P_mean_W"] for r in recs if r.get("stage") == "idle" and r.get("P_mean_W")]
cells = [r for r in recs if r.get("stage") == stage]
ok = [r for r in cells if "error" not in r and r.get("lat_median_ms")]
print("records: %d %s cells usable of %d; idle windows %d" % (len(ok), stage, len(cells), len(idle)))
pr = st.median(idle) if idle else None
if idle:
    print("idle floor P_r median %.4f W (min %.4f, max %.4f)" % (pr, min(idle), max(idle)))
errs = defaultdict(int)
for r in cells:
    if "error" in r:
        errs[r["error"][:80]] += 1
for e, n in errs.items():
    print("error x%d: %s" % (n, e))

g = defaultdict(lambda: defaultdict(list))
for r in ok:
    g[tuple(r.get(k) for k in keys)][r["threads"]].append(r)
for k in sorted(g, key=lambda x: tuple(str(v) for v in x)):
    d = g[k]
    if 1 not in d:
        continue
    t1 = st.median(r["lat_median_ms"] for r in d[1])
    p1 = st.median(r["P_mean_W"] for r in d[1] if "P_mean_W" in r) if any(
        "P_mean_W" in r for r in d[1]) else None
    row = ["%s=%s" % (kk, v) for kk, v in zip(keys, k)] + ["t1=%.2fms n=%d" % (t1, len(d[1]))]
    for th in sorted(d):
        if th == 1:
            continue
        tn = st.median(r["lat_median_ms"] for r in d[th])
        s = t1 / tn
        txt = "S%d=%.3f" % (th, s)
        if p1 and all("P_mean_W" in r for r in d[th]):
            pn = st.median(r["P_mean_W"] for r in d[th])
            txt += " Etot%d/E1=%.3f" % (th, (pn / p1) / s)
            if pr:
                txt += " Edyn%d/E1=%.3f" % (th, ((pn - pr) / (p1 - pr)) / s)
        row.append(txt)
    print("  " + "  ".join(row))
