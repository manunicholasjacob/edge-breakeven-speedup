#!/usr/bin/env python3
"""Light summary of results/floor_sessions.jsonl: distribution of the pinned and
ondemand idle floors across sessions, per-session P0* for ResNet-18 and
GoogLeNet, and how often P0* falls below that session's pinned floor."""
import json
import os
import statistics as st
import sys

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results", "floor_sessions.jsonl")
recs = [json.loads(l) for l in open(path) if l.strip()]
S = [r for r in recs if r.get("stage") == "session_summary"]
print("sessions summarised: %d" % len(S))


def dist(name, v):
    v = sorted(x for x in v if x is not None)
    if not v:
        print("%s: none" % name)
        return
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]   # noqa: E731
    print("%s: n=%d min %.4f p10 %.4f median %.4f p90 %.4f max %.4f (W)" % (
        name, len(v), v[0], q(0.1), st.median(v), q(0.9), v[-1]))


dist("floor pinned 2400 MHz", [r.get("floor_pinned_W") for r in S])
dist("floor ondemand", [r.get("floor_ondemand_W") for r in S])
for pre in ("rest", "load"):
    dist("floor pinned, precondition %s" % pre,
         [r.get("floor_pinned_W") for r in S if r.get("precondition") == pre])
for m in ("resnet18-v1-7", "googlenet-12"):
    rows = [r[m] for r in S if isinstance(r.get(m), dict)]
    dist("%s P0*" % m, [x.get("P0_star_W") for x in rows])
    dist("%s S4" % m, [x.get("S4") for x in rows])
    mg = [x.get("margin_vs_pinned_floor_W") for x in rows if x.get("margin_vs_pinned_floor_W") is not None]
    print("%s: P0* below the same session's pinned floor in %d of %d sessions" % (
        m, sum(1 for x in mg if x > 0), len(mg)))
fl = [r for r in recs if r.get("stage") == "floor"]
print("floor windows: %d; throttled flags seen: %s" % (
    len(fl), sorted({r["post"].get("vc_throttled") for r in fl if r.get("post")})))
