#!/usr/bin/env python3
"""Light summary of results/slowmode.jsonl (runs on the Pi at the end of job 30,
or anywhere later). A repetition is 'slow' when its window median latency is at
least SLOW x the median of its cell (same arm, model, threads) across passes;
the paper's slow mode runs 1.26 to 1.79x."""
import json
import os
import statistics as st
import sys
from collections import defaultdict

SLOW = 1.20
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results", "slowmode.jsonl")
recs = [json.loads(l) for l in open(path) if l.strip()]
ok = [r for r in recs if "error" not in r and r.get("lat_median_ms")]
print("records %d, usable %d, errors %d" % (len(recs), len(ok), len(recs) - len(ok)))

cells = defaultdict(list)
for r in ok:
    cells[(r["arm"], r["model"], r["threads"])].append(r)

slow = defaultdict(list)
fast = defaultdict(list)
for k, rs in cells.items():
    med = st.median(r["lat_median_ms"] for r in rs)
    for r in rs:
        r["ratio"] = r["lat_median_ms"] / med
        (slow if r["ratio"] >= SLOW else fast)[k[0]].append(r)

for arm in ("sampler_on", "sampler_off"):
    n = len(slow[arm]) + len(fast[arm])
    ncell = len({(r["model"], r["threads"]) for r in slow[arm]})
    print("\n%s: %d of %d repetitions slow (>= %.2fx cell median), in %d model/thread cells"
          % (arm, len(slow[arm]), n, SLOW, ncell))
    if n:
        worst = max(slow[arm] + fast[arm], key=lambda r: r["ratio"])
        print("  worst ratio %.3f (%s t=%d pass %d)" % (worst["ratio"], worst["model"],
                                                       worst["threads"], worst["pass"]))
    by_pass = defaultdict(int)
    for r in slow[arm]:
        by_pass[r["pass"]] += 1
    print("  slow repetitions by pass:", dict(sorted(by_pass.items())))
    for lab, grp in (("slow", slow[arm]), ("fast", fast[arm])):
        if not grp:
            continue
        def med(key):
            v = [r[key] for r in grp if r.get(key) is not None]
            return st.median(v) if v else float("nan")
        print("  %s: n=%d busy_cores %.3f runq_wait_frac %.4f nvcs/s %.1f other_busy %.3f "
              "children_cpu_s %.3f P_W %.3f" % (
                  lab, len(grp), med("worker_busy_cores"), med("worker_runq_wait_frac"),
                  med("worker_nvcs_per_s"), med("other_busy_cores"),
                  med("children_cpu_s"), med("P_mean_W")))

print("\nper cell, threads, arm: median latency ms and max ratio")
for (arm, m, th), rs in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
    print("  %-22s t=%d %-11s n=%d med=%.2f max_ratio=%.3f" % (
        m, th, arm, len(rs), st.median(r["lat_median_ms"] for r in rs),
        max(r["ratio"] for r in rs)))
