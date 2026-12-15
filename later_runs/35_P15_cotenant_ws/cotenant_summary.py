#!/usr/bin/env python3
"""Light summary of results/cotenant_ws.jsonl: per condition, medians over reps
of inference latency, board power, DDR-rail power and co-tenant throughput;
inference slowdown against infer1_alone and co-tenant throughput against the
same co-tenant alone."""
import json
import os
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results", "cotenant_ws.jsonl")
recs = [json.loads(l) for l in open(path) if l.strip()]
idle = [r["P_mean_W"] for r in recs if r.get("stage") == "idle" and r.get("P_mean_W")]
c = defaultdict(list)
for r in recs:
    if r.get("stage") == "cotenant_ws" and "error" not in r:
        c[r["cond"]].append(r)
print("idle windows: %s" % ["%.3f" % x for x in idle])


def med(cond, key):
    v = [r[key] for r in c.get(cond, []) if r.get(key) is not None]
    return st.median(v) if v else None


base = med("infer1_alone", "lat_median_ms")
for cond in ("infer1_alone", "infer1_plus_cpu", "infer1_plus_matrix", "infer1_plus_stream",
             "cpu3_alone", "matrix3_alone", "stream3_alone", "infer4_alone"):
    lat = med(cond, "lat_median_ms")
    thr = med(cond, "throughput_ips")
    hog = med(cond, "hog_bogo_per_inst_s")
    txt = "%-20s n=%d" % (cond, len(c.get(cond, [])))
    if lat:
        txt += " lat %.2f ms ips %.2f" % (lat, thr)
        if base and cond.startswith("infer1_plus"):
            txt += " slowdown %+.1f%%" % (100.0 * (lat / base - 1.0))
    txt += " P %.3f W core %.3f W ddr %.3f W" % tuple(
        (med(cond, k) or float("nan")) for k in ("P_mean_W", "P_core_mean_W", "P_ddr_mean_W"))
    if hog:
        kind = cond.split("_plus_")[1] if "_plus_" in cond else cond[:-len("3_alone")]
        alone = med("%s3_alone" % kind, "hog_bogo_per_inst_s")
        txt += " cotenant %.1f bogo/inst/s" % hog
        if alone and "_plus_" in cond:
            txt += " (%.1f%% of alone)" % (100.0 * hog / alone)
    print(txt)
