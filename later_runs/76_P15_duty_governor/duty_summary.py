#!/usr/bin/env python3
"""Job 76 analysis, run on the Pi at the end of run.sh. Implements the analysis
pre-registered in README.txt. Writes results/summary.txt and summary.json.

Prediction formula and inputs are the paper's (fill_numbers_v2.py, duty-cycle
section): T = t1 / d1, pred = (P0 T + (P4 - P0) t4) / (P0 T + (P1 - P0) t1),
with t1, t4, P1, P4 the 2400 MHz cell medians of E_threads + E_threads3 and the
measured ratio = median E/inf at 4 threads / median E/inf at 1 thread.
"""
import hashlib
import json
import os
import statistics as st
import sys
from collections import defaultdict

JOB = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("P15Q_RES", os.path.join(JOB, "results"))
D = os.environ.get("P15Q_DATA", os.path.join(os.path.expanduser("~"), "p15v2", "data"))
K = 2400000
NETS = ("resnet18-v1-7", "resnet50-v1-7", "googlenet-12", "squeezenet1.1-7")
SHORT = {"resnet18-v1-7": "ResNet-18", "resnet50-v1-7": "ResNet-50",
         "googlenet-12": "GoogLeNet", "squeezenet1.1-7": "SqueezeNet"}
DUTIES = (0.9, 0.6, 0.3)
ALIASED = (("squeezenet1.1-7", 0.6), ("squeezenet1.1-7", 0.3))
GOVS = ("ondemand", "schedutil")
PAPER_KEPT_MAX_ERR = 12.9          # numbers_v2.tex npDutyThreeErrMax
PAPER = {"npDutyThreeN": 10, "npDutyThreeErrMed": 2.3, "npDutyThreeErrMax": 12.9,
         "npDutyThreeNullMed": 8.6, "npDutyThreeFloor": 1.90, "npDutyAllN": 12,
         "npDutyAllErrMed": 4.8, "npDutyAllErrMax": 36.8, "npDutyAllNullMed": 11.3,
         "npFloorGov": 1.74}

L = []
J = {}


def p(s=""):
    L.append(s)


def load(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        out.append(json.loads(ln))
                    except Exception:
                        pass
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def sha(path):
    if not os.path.exists(path):
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def pred(P0, t1, t4, p1, p4, d1):
    T = (t1 / 1000.0) / d1
    return (P0 * T + (p4 - P0) * t4 / 1000.0) / (P0 * T + (p1 - P0) * t1 / 1000.0)


def implied_floor(r, t1, t4, p1, p4, d1):
    """P0 that would make pred equal the measured ratio r (absorbs any change
    on the burst side too, so it is a diagnostic, not a floor measurement)."""
    T = (t1 / 1000.0) / d1
    den = r * (T - t1 / 1000.0) - (T - t4 / 1000.0)
    if abs(den) < 1e-9:
        return None
    return (p4 * t4 / 1000.0 - r * p1 * t1 / 1000.0) / den


def f(x, nd=3):
    return "n/a" if x is None else ("%.*f" % (nd, x))


# ------------------------------------------------------------ inputs ------
th = [r for fn in ("E_threads.jsonl", "E_threads3.jsonl") for r in load(os.path.join(D, fn))
      if r.get("freq_khz") == K and "lat_median_ms" in r and "P_mean_W" in r]
by = defaultdict(list)
for r in th:
    by[(r["model"], r["threads"])].append(r)


def cell(m, t, fld):
    return med([r.get(fld) for r in by[(m, t)]])


MAIN = {m: {"t1": cell(m, 1, "lat_median_ms"), "t4": cell(m, 4, "lat_median_ms"),
            "p1": cell(m, 1, "P_mean_W"), "p4": cell(m, 4, "P_mean_W")} for m in NETS}
gov_rows = [r for r in load(os.path.join(D, "E_idlegov.jsonl"))
            if r.get("mode") in GOVS and "P_mean_W" in r]
GFLOOR = med([r["P_mean_W"] for r in gov_rows])

rows = load(os.path.join(RES, "duty_gov.jsonl"))
duty = [r for r in rows if r.get("stage") == "duty" and "error" not in r
        and "energy_per_inf_mJ" in r]
idle = [r for r in rows if r.get("stage") == "idle" and "error" not in r and "P_mean_W" in r]
sat = [r for r in rows if r.get("stage") == "sat" and "error" not in r and "P_mean_W" in r]
errs_logged = [r for r in rows if "error" in r]
end = [r for r in rows if r.get("stage") == "session_end"]
complete = bool(end and end[-1].get("complete"))

# ------------------------------------------------------------ header ------
p("Job 76_P15_duty_governor: summary computed on the Pi by duty_summary.py")
p("Status: %s; duty cells %d, idle windows %d, sat cells %d, records with error %d"
  % ("COMPLETE" if complete else "INCOMPLETE (deadline or crash; partial data below)",
     len(duty), len(idle), len(sat), len(errs_logged)))
if end:
    p("Session minutes: %.1f" % (end[-1]["elapsed_s"] / 60.0))
p("Inputs (sha256/16): E_threads %s, E_threads3 %s, E_idlegov %s, E_duty3 %s"
  % tuple(sha(os.path.join(D, x)) for x in ("E_threads.jsonl", "E_threads3.jsonl",
                                            "E_idlegov.jsonl", "E_duty3.jsonl")))
p("Main-sweep 2400 MHz terms (median of E_threads + E_threads3):")
for m in NETS:
    q = MAIN[m]
    p("  %-10s t1 %s ms  t4 %s ms  P1 %s W  P4 %s W  S4 %s"
      % (SHORT[m], f(q["t1"], 2), f(q["t4"], 2), f(q["p1"]), f(q["p4"]),
         f(q["t1"] / q["t4"] if q["t1"] and q["t4"] else None)))
p("Governor floor as published (median of E_idlegov ondemand + schedutil): %s W (paper %.2f)"
  % (f(GFLOOR), PAPER["npFloorGov"]))

# ------------------------------------------------- 1. self-check (T3) -----
p()
p("1. SELF-CHECK: paper Table tab:duty recomputed from E_duty3.jsonl with this script's formula")
d3 = [r for r in load(os.path.join(D, "E_duty3.jsonl")) if r.get("model") != "__idle__"
      and "P_mean_W" in r]
d3i = [r for r in load(os.path.join(D, "E_duty3.jsonl")) if r.get("model") == "__idle__"
       and "P_mean_W" in r]
P0d3 = med([r["P_mean_W"] for r in d3i])


def aliased_rule(r):
    si = 1000.0 * r["pmic_span_s"] / r["n_pmic_samples"]
    ratio = r["period_ms"] / si
    return (abs(ratio - round(ratio)) < 0.06 and round(ratio) >= 1
            and r["lat_median_ms"] / si < 1.0)


d3b = defaultdict(lambda: defaultdict(list))
excl = set()
for r in d3:
    d3b[(r["model"], r["one_thread_duty"])][r["threads"]].append(r)
    if aliased_rule(r):
        excl.add((r["model"], r["one_thread_duty"]))
PAPER_MEAS = {}
for tag, use_excl in (("kept", True), ("all", False)):
    e_, n_, m_ = [], [], []
    for key, dd in d3b.items():
        if use_excl and key in excl:
            continue
        if 1 not in dd or 4 not in dd:
            continue
        q = MAIN[key[0]]
        meas = med([r["energy_per_inf_mJ"] for r in dd[4]]) / med([r["energy_per_inf_mJ"] for r in dd[1]])
        PAPER_MEAS[key] = meas
        pr = pred(P0d3, q["t1"], q["t4"], q["p1"], q["p4"], key[1])
        e_.append(abs(100 * (meas / pr - 1)))
        n_.append(abs(100 * (meas - 1)))
        m_.append(meas)
    want = (("npDutyThreeN", "npDutyThreeErrMed", "npDutyThreeErrMax", "npDutyThreeNullMed")
            if use_excl else ("npDutyAllN", "npDutyAllErrMed", "npDutyAllErrMax", "npDutyAllNullMed"))
    got = (len(e_), round(st.median(e_), 1), round(max(e_), 1), round(st.median(n_), 1)) if e_ else None
    exp = tuple(PAPER[k] for k in want)
    p("  %-4s n, med err %%, max err %%, null med %%: got %s, paper %s -> %s"
      % (tag, got, exp, "MATCH" if got == exp else "MISMATCH (check inputs before using sections 3 to 6)"))
p("  excluded by the paper's rule: %s; duty3 in-session floor %s W"
  % (sorted("%s@%.1f" % k for k in excl), f(P0d3, 2)))

# ------------------------------------------------------ 2. floors ---------
p()
p("2. IN-SESSION IDLE FLOORS (30 s, jittered sampler, stage_duty3 idle protocol)")
FLOOR = {}
for a in ("pinned",) + GOVS:
    v = [r["P_mean_W"] for r in idle if r["arm"] == a]
    FLOOR[a] = med(v)
    tis = [r.get("time_in_state_frac", {}).get("1500000", 0.0) for r in idle if r["arm"] == a]
    p("  %-9s n=%d median %s W range %s to %s; clock time at 1500 MHz (median) %s"
      % (a, len(v), f(FLOOR[a]), f(min(v) if v else None), f(max(v) if v else None),
         f(med(tis), 3)))
p("  paper: pinned-2400 duty3 floor 1.90 W, main pinned floor 2.00 W, governor floor %.2f W"
  % PAPER["npFloorGov"])
J["floors"] = FLOOR

# ---------------------------------------------- 3. per-cell table ---------
grp = defaultdict(lambda: defaultdict(dict))   # (arm,sampler,m,d1) -> th -> rep -> rec
for r in duty:
    grp[(r["arm"], r["sampler"], r["model"], r["one_thread_duty"])][r["threads"]][r["rep"]] = r

SATM = {}
for m in NETS:
    q = {}
    for t, k in ((1, "1"), (4, "4")):
        v = [r for r in sat if r["model"] == m and r["threads"] == t]
        q["t" + k] = med([r["lat_median_ms"] for r in v])
        q["p" + k] = med([r["P_mean_W"] for r in v])
    SATM[m] = q


def measure(arm, sampler, m, d1):
    g = grp.get((arm, sampler, m, d1))
    if not g or 1 not in g or 4 not in g:
        return None
    e1 = med([r["energy_per_inf_mJ"] for r in g[1].values()])
    e4 = med([r["energy_per_inf_mJ"] for r in g[4].values()])
    reps = sorted(set(g[1]) & set(g[4]))
    rr = [g[4][k]["energy_per_inf_mJ"] / g[1][k]["energy_per_inf_mJ"] for k in reps]
    n1 = med([r["n_inferences"] for r in g[1].values()])
    n4 = med([r["n_inferences"] for r in g[4].values()])
    return {"meas": e4 / e1, "rep_ratios": rr, "n_reps": (len(g[1]), len(g[4])),
            "n1": n1, "n4": n4, "g": g}


def predict(arm, m, d1, which):
    q = MAIN[m]
    if None in q.values():
        return None
    if which == "primary":
        P0 = FLOOR["pinned"] if arm == "pinned" else GFLOOR
    elif which == "insession":
        P0 = FLOOR.get(arm)
    elif which == "paper190":
        P0 = PAPER["npDutyThreeFloor"]
    elif which == "pinfloor":
        P0 = FLOOR["pinned"]
    elif which == "single":
        s = SATM[m]
        if None in s.values() or FLOOR["pinned"] is None:
            return None
        return pred(FLOOR["pinned"], s["t1"], s["t4"], s["p1"], s["p4"], d1)
    else:
        return None
    if P0 is None:
        return None
    return pred(P0, q["t1"], q["t4"], q["p1"], q["p4"], d1)


p()
p("3. PER-CELL RATIOS, 4 threads / 1 thread energy per inference (median over reps)")
p("   pred = primary prediction: pinned arm uses the in-session pinned floor (the paper's T3")
p("   method); governor arms use regime 2 as published (floor %s W). err = meas/pred - 1."
  % f(GFLOOR, 2))
p("   alt = secondary prediction: pinned arm single-session (in-session floor and in-session")
p("   saturated terms); governor arms with that governor's in-session floor.")
p("   closer = repetitions where the model is closer than the null (ratio 1), of n.")
CELLS = {}
for arm, smp in (("pinned", "jitter"), ("ondemand", "jitter"), ("schedutil", "jitter"),
                 ("pinned", "fixed")):
    p("  arm %s, sampler %s" % (arm, smp))
    p("    %-10s %4s %7s %6s %6s %7s %15s %7s %7s %7s %7s %6s"
      % ("net", "d1", "T ms", "n1", "n4", "meas", "rep range", "pred", "err%", "alt", "alt%", "closer"))
    for m in NETS:
        for d1 in DUTIES:
            x = measure(arm, smp, m, d1)
            if x is None:
                continue
            pr = predict(arm, m, d1, "primary")
            alt = predict(arm, m, d1, "single" if arm == "pinned" else "insession")
            err = 100 * (x["meas"] / pr - 1) if pr else None
            aerr = 100 * (x["meas"] / alt - 1) if alt else None
            closer = sum(1 for v in x["rep_ratios"] if pr and abs(v / pr - 1) < abs(v - 1))
            per = next(iter(x["g"][1].values()))["period_ms"]
            CELLS[(arm, smp, m, d1)] = dict(x, pred=pr, err=err, alt=alt, aerr=aerr,
                                            closer=closer, period=per)
            flag = "" if abs(x["n1"] - x["n4"]) <= 0.01 * x["n1"] else "  n1!=n4"
            p("    %-10s %4.1f %7.1f %6d %6d %7.3f %7s-%-7s %7s %7s %7s %7s %3d/%-2d%s"
              % (SHORT[m], d1, per, x["n1"], x["n4"], x["meas"],
                 f(min(x["rep_ratios"]) if x["rep_ratios"] else None),
                 f(max(x["rep_ratios"]) if x["rep_ratios"] else None),
                 f(pr), f(err, 1), f(alt), f(aerr, 1), closer, len(x["rep_ratios"]), flag))

# --------------------------------------------- 4. aggregates --------------
p()
p("4. AGGREGATES (Table tab:duty format; absolute errors)")
AGG = {}
for arm, smp, label, keep in (("pinned", "jitter", "pinned, all 12", None),
                              ("pinned", "jitter", "pinned, paper's 10 kept", "kept"),
                              ("ondemand", "jitter", "ondemand, all 12", None),
                              ("schedutil", "jitter", "schedutil, all 12", None)):
    cs = [(k, v) for k, v in CELLS.items() if k[0] == arm and k[1] == smp and v["pred"]]
    if keep == "kept":
        cs = [(k, v) for k, v in cs if (k[2], k[3]) not in ALIASED]
    if not cs:
        p("  %-24s no cells" % label)
        continue
    e_ = [abs(v["err"]) for _, v in cs]
    n_ = [abs(100 * (v["meas"] - 1)) for _, v in cs]
    a_ = [abs(v["aerr"]) for _, v in cs if v["aerr"] is not None]
    rng = [max(v["rep_ratios"]) - min(v["rep_ratios"]) for _, v in cs if len(v["rep_ratios"]) > 1]
    AGG[label] = {"n": len(cs), "err_med": st.median(e_), "err_max": max(e_),
                  "null_med": st.median(n_), "n_save": sum(1 for _, v in cs if v["meas"] < 1),
                  "alt_err_med": st.median(a_) if a_ else None,
                  "rep_range_med": st.median(rng) if rng else None}
    g = AGG[label]
    p("  %-24s n=%2d med err %5.1f%%  max err %5.1f%%  null med %5.1f%%  ratio<1: %d  "
      "alt med err %s%%  median rep range %s"
      % (label, g["n"], g["err_med"], g["err_max"], g["null_med"], g["n_save"],
         f(g["alt_err_med"], 1), f(g["rep_range_med"], 3)))
J["aggregates"] = AGG

# --------------------------------------------- 5. regime 2 verdicts -------
p()
p("5. REGIME 2 UNDER THE GOVERNOR (pre-registered rules, README.txt PRE-REGISTERED ANALYSIS item 3)")
V = {}
for gv in GOVS:
    cs = [(k, v) for k, v in CELLS.items() if k[0] == gv and k[1] == "jitter" and v["pred"]]
    if not cs:
        p("  %s: no cells" % gv)
        continue
    g = AGG.get("%s, all 12" % gv)
    level = (g["err_med"] <= 5.0 and g["err_med"] < g["null_med"])
    signed = [v["err"] for _, v in cs]
    above = sum(1 for e in signed if e > 0)
    shifts, pshifts = [], []
    for (a, s, m, d1), v in cs:
        pin = CELLS.get(("pinned", "jitter", m, d1))
        pp = predict("pinned", m, d1, "primary")
        if pin and pp:
            shifts.append(v["meas"] - pin["meas"])
            pshifts.append(v["pred"] - pp)
    nneg = sum(1 for s_ in shifts if s_ < 0)
    ms = st.median(shifts) if shifts else None
    mps = st.median(pshifts) if pshifts else None
    if ms is None:
        bverd = "n/a"
    elif nneg >= 10 and ms <= 0.5 * mps:
        bverd = "BENEFIT REALISED"
    elif ms >= 0 or nneg < 7:
        bverd = "BENEFIT NOT REALISED: regime 2 is an upper bound on the governor floor's benefit"
    else:
        bverd = "PARTIAL: direction holds, size below half the prediction"
    nsave = sum(1 for _, v in cs if v["meas"] < 1)
    npsave = sum(1 for _, v in cs if v["pred"] < 1)
    imp = [implied_floor(v["meas"], MAIN[k[2]]["t1"], MAIN[k[2]]["t4"], MAIN[k[2]]["p1"],
                         MAIN[k[2]]["p4"], k[3]) for k, v in cs]
    V[gv] = {"level_ok": level, "err_med": g["err_med"], "null_med": g["null_med"],
             "n_above_pred": above, "n_cells": len(cs), "median_signed_err": st.median(signed),
             "shift_neg": nneg, "shift_n": len(shifts), "shift_med": ms, "pred_shift_med": mps,
             "benefit_verdict": bverd, "n_meas_below_1": nsave, "n_pred_below_1": npsave,
             "implied_floor_med": med(imp)}
    p("  %s:" % gv)
    p("    (a) level: median |err| %.1f%% vs null %.1f%% -> %s"
      % (g["err_med"], g["null_med"],
         "REGIME 2 PREDICTS THE GOVERNED DUTY CYCLE" if level else "REGIME 2 DOES NOT PREDICT IT (rule: <= 5.0% and below null)"))
    p("    (a') bias: measured above prediction in %d of %d cells; median signed err %+.1f%%"
      % (above, len(cs), st.median(signed)))
    p("    (b) governor minus pinned, same session: measured shift median %s (negative in %d of %d), "
      "predicted %s -> %s" % (f(ms, 4), nneg, len(shifts), f(mps, 4), bverd))
    p("    (c) saving: regime 2 predicts ratio < 1 in %d of %d cells; measured < 1 in %d"
      % (npsave, len(cs), nsave))
    p("    (d) implied remainder power fitted to the measured ratios (diagnostic; absorbs burst-side"
      " changes): median %s W vs %s W used" % (f(med(imp)), f(GFLOOR, 2)))
J["regime2"] = V

# ------------------------------------- 6. formerly aliased cells ----------
p()
p("6. FORMERLY ALIASED CELLS (SqueezeNet, one-thread duty 0.6 and 0.3), pinned 2400")
p("   ordinary = no repetition below the in-session pinned floor at either thread count AND")
p("   |err| <= %.1f%% (the paper's largest error over its ten kept cells)." % PAPER_KEPT_MAX_ERR)
B = {}
for m, d1 in ALIASED:
    for smp in ("jitter", "fixed"):
        c = CELLS.get(("pinned", smp, m, d1))
        if not c:
            p("  %s d1=%.1f %s: no data" % (SHORT[m], d1, smp))
            continue
        below = 0
        detail = []
        for t in (1, 4):
            for rep, r in sorted(c["g"][t].items()):
                if FLOOR["pinned"] is not None and r["P_mean_W"] < FLOOR["pinned"]:
                    below += 1
                si = r.get("si_mean_ms") or (1000.0 * r["pmic_span_s"] / r["n_pmic_samples"])
                detail.append("%dT r%d P=%.3f T/si=%.3f cv=%s" % (t, rep, r["P_mean_W"],
                                                                  r["period_ms"] / si, f(r.get("si_cv"), 2)))
        ordinary = (below == 0 and c["err"] is not None and abs(c["err"]) <= PAPER_KEPT_MAX_ERR)
        B["%s@%.1f/%s" % (m, d1, smp)] = {"meas": c["meas"], "pred": c["pred"], "err": c["err"],
                                          "rep_ratios": c["rep_ratios"], "below_floor": below,
                                          "ordinary": ordinary}
        p("  %s d1=%.1f sampler=%s: meas %.3f (reps %s) pred %s err %s%% below-floor reps %d -> %s"
          % (SHORT[m], d1, smp, c["meas"], ", ".join("%.3f" % v for v in c["rep_ratios"]),
             f(c["pred"]), f(c["err"], 1), below,
             ("ORDINARY" if ordinary else "NOT ORDINARY") if smp == "jitter"
             else ("aliasing reproduced" if below else "aliasing not reproduced this time")))
        p("      " + "; ".join(detail))
    for gv in GOVS:
        c = CELLS.get((gv, "jitter", m, d1))
        if c:
            p("  %s d1=%.1f under %s: meas %.3f pred %s err %s%%"
              % (SHORT[m], d1, gv, c["meas"], f(c["pred"]), f(c["err"], 1)))
p("  paper (excluded): 0.674 and 0.790")
J["aliased"] = B

# --------------------------------------------- 7. confounds ---------------
p()
p("7. CONFOUNDS PER ARM (duty cells, jittered sampler)")
thr = set()
for r in rows:
    for side in ("pre", "post"):
        v = (r.get(side) or {}).get("vc_throttled")
        if v:
            thr.add(v)
p("  get_throttled values seen (pre/post every cell and idle window): %s" % sorted(thr))
for arm in ("pinned",) + GOVS:
    for t in (1, 4):
        rs = [r for r in duty if r["arm"] == arm and r["sampler"] == "jitter" and r["threads"] == t]
        if not rs:
            continue
        bz = {c: med([r["cpu_busy"].get(c) for r in rs]) for c in ("cpu0", "cpu1", "cpu2", "cpu3")}
        la = [float(r["loadavg_end"].split()[0]) for r in rs if r.get("loadavg_end")]
        clk = sorted({(r.get("pre") or {}).get("vc_clock_arm", "?").split("=")[-1] for r in rs}
                     | {(r.get("post") or {}).get("vc_clock_arm", "?").split("=")[-1] for r in rs})
        p("  %-9s %dT: cells %d; busy med cpu0-3 %s; loadavg1 max %s; burst start <2400 MHz med %s;"
          " time at 1500 MHz med %s, at 2400 med %s; transitions/window med %s; overruns %d;"
          " temp max %s C"
          % (arm, t, len(rs), "/".join(f(bz[c], 2) for c in sorted(bz)), f(max(la) if la else None, 2),
             f(med([r.get("burst_f0_frac_below_2400") for r in rs]), 3),
             f(med([r.get("time_in_state_frac", {}).get("1500000", 0.0) for r in rs]), 3),
             f(med([r.get("time_in_state_frac", {}).get("2400000", 0.0) for r in rs]), 3),
             f(med([r.get("freq_transitions") for r in rs]), 0),
             sum(r.get("n_overruns", 0) for r in rs),
             f(max(r.get("temp_end_c", -1) for r in rs), 1)))
        p("      vcgencmd measure_clock arm values seen pre/post (Hz): %s%s"
          % (", ".join(clk[:6]), " ..." if len(clk) > 6 else ""))
p("  burst latency, governor / pinned (same session, median over duties and reps):")
for m in NETS:
    for t in (1, 4):
        base = med([r["lat_median_ms"] for r in duty if r["arm"] == "pinned"
                    and r["sampler"] == "jitter" and r["model"] == m and r["threads"] == t])
        parts = []
        for gv in GOVS:
            v = med([r["lat_median_ms"] for r in duty if r["arm"] == gv
                     and r["model"] == m and r["threads"] == t])
            parts.append("%s %s" % (gv, f(v / base if (v and base) else None, 3)))
        p("    %-10s %dT pinned %s ms; %s" % (SHORT[m], t, f(base, 1), "; ".join(parts)))
short, npin = [], 0
for k, v in CELLS.items():
    if k[0] == "pinned" and k[1] == "jitter":
        npin += 1
        b_ = med([r["lat_median_ms"] for r in v["g"][4].values()])
        s_ = med([r.get("si_mean_ms") for r in v["g"][4].values()])
        if b_ is not None and s_ is not None and b_ < s_:
            short.append(k)
p("  pinned cells whose 4T burst is shorter than the mean sampling interval: %d of %d (%s)"
  % (len(short), npin,
     ", ".join("%s@%.1f" % (SHORT[k[2]], k[3]) for k in short)))

# ------------------------------- 8. jitter re-run vs the paper's duty3 -----
p()
p("8. PINNED ARM (jittered sampler, this session) vs THE PAPER'S E_duty3 MEASURED RATIOS")
for m in NETS:
    for d1 in DUTIES:
        c = CELLS.get(("pinned", "jitter", m, d1))
        pm = PAPER_MEAS.get((m, d1))
        if c and pm:
            p("  %-10s d1=%.1f this %.3f paper %.3f diff %+.3f%s"
              % (SHORT[m], d1, c["meas"], pm, c["meas"] - pm,
                 "  (paper: aliased, excluded)" if (m, d1) in ALIASED else ""))

J["complete"] = complete
J["cells"] = {"%s|%s|%s|%.1f" % k: {kk: vv for kk, vv in v.items() if kk != "g"}
              for k, v in CELLS.items()}
with open(os.path.join(RES, "summary.txt"), "w") as fo:
    fo.write("\n".join(L) + "\n")
with open(os.path.join(RES, "summary.json"), "w") as fo:
    json.dump(J, fo, indent=1, default=str)
print("\n".join(L))
sys.exit(0)
