#!/usr/bin/env python3
"""Light summary of results/packsync.jsonl. For each C and spin setting:
per-inference counts at 1 and 4 threads (medians over reps), the added count
delta = N4 - N1 per inference, and the added count per layer from the layer
contrast, (delta(L=48) - delta(L=8)) / 40. A per-layer added count that stays
flat as C grows points to per-region (synchronisation) overhead; one that grows
with C*C points to work-proportional overhead (packing or operand duplication)."""
import json
import os
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results", "packsync.jsonl")
recs = [json.loads(l) for l in open(path) if l.strip()]
ok = [r for r in recs if "error" not in r and "per_inf" in r]
print("records %d, usable %d" % (len(recs), len(ok)))
low = [(r["c"], r["layers"], r["threads"], r["spin"], k, v)
       for r in ok for k, v in r["pct_running"].items() if v < 99.0]
print("events below 99%% running (multiplexed): %d" % len(low))

g = defaultdict(list)
for r in ok:
    g[(r["c"], r["layers"], r["threads"], r["spin"])].append(r)


def med(c, L, th, s, ev):
    v = [r["per_inf"].get(ev) for r in g.get((c, L, th, s), []) if ev in r["per_inf"]]
    return st.median(v) if v else None


Cs = sorted({k[0] for k in g})
Ls = sorted({k[1] for k in g})
for ev in ("l2d_cache_refill", "instructions", "cycles", "stalled-cycles-backend",
           "bus_access", "context-switches"):
    print("\n== %s per inference" % ev)
    for s in ("1", "0"):
        for c in Cs:
            row = []
            d = {}
            for L in Ls:
                n1, n4 = med(c, L, 1, s, ev), med(c, L, 4, s, ev)
                if n1 is None or n4 is None:
                    continue
                d[L] = n4 - n1
                row.append("L=%d N1=%.4g N4=%.4g delta=%.4g (%+.1f%%)" % (
                    L, n1, n4, n4 - n1, 100.0 * (n4 - n1) / n1 if n1 else float("nan")))
            if len(d) == 2:
                lo, hi = min(d), max(d)
                row.append("added per layer=%.4g" % ((d[hi] - d[lo]) / (hi - lo)))
            print("  spin=%s C=%-3d %s" % (s, c, "  ".join(row)))
