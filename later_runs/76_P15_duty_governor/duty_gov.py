#!/usr/bin/env python3
"""Job 76_P15_duty_governor: the paper's duty-cycle test (stages11.stage_duty3)
run end to end under a cpufreq governor, in one session, with a same-session
pinned-2400 arm, a jittered PMIC sampler, and per-cell clock / throttle /
CPU-busy logging. See README.txt for the pre-registered design and analysis.

Reuses, read-only, the paper's harness in ~/p15v2 (pmic.py, bench.py,
campaign.py) through p15q_common.py. The duty loop below is stage_duty3's loop
line for line, with two additions that apply to every arm: a 3 s unmeasured
settle at the duty cadence between the 2 s saturated warm-up and the 30 s
window (so a governor starts the window in its duty-cycle steady state), and a
sysfs read of the cpufreq clock before each inference (outside the timed span).

Writes only results/duty_gov.jsonl, results/raw.jsonl and results/meta.json.
"""
import gc
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p15q_common as Q   # noqa: E402  (puts ~/p15v2 on sys.path)

import numpy as np        # noqa: E402

OUT = os.path.join(Q.RES, "duty_gov.jsonl")
RAW = os.path.join(Q.RES, "raw.jsonl")
SEED = 7600
JITTER_SEED = 7676
REPS = 3
WINDOW = 30.0             # stage_duty3 WINDOW
WARM = 2.0                # stage_duty3 warm-up at saturation
SETTLE = 3.0              # added: unmeasured duty-cadence settle, every arm
BUDGET_S = float(os.environ.get("P15Q_BUDGET_S", str(172 * 60)))
BLOCK_EST_S = 6 * 37.0    # one (model, duty) block of six duty cells

NETS = ("resnet18-v1-7", "resnet50-v1-7", "googlenet-12", "squeezenet1.1-7")
DUTIES = (0.9, 0.6, 0.3)
ARMS = ("pinned", "ondemand", "schedutil")
ALIASED = (("squeezenet1.1-7", 0.6), ("squeezenet1.1-7", 0.3))

# The paper's periods: median period_ms over all E_duty3.jsonl records of each
# (model, one-thread duty). Checked against the file at start (meta.json).
PERIOD_MS = {
    ("resnet18-v1-7", 0.9): 145.548, ("resnet18-v1-7", 0.6): 218.323,
    ("resnet18-v1-7", 0.3): 436.645,
    ("resnet50-v1-7", 0.9): 323.605, ("resnet50-v1-7", 0.6): 485.407,
    ("resnet50-v1-7", 0.3): 970.814,
    ("googlenet-12", 0.9): 155.669, ("googlenet-12", 0.6): 233.503,
    ("googlenet-12", 0.3): 467.006,
    ("squeezenet1.1-7", 0.9): 32.611, ("squeezenet1.1-7", 0.6): 48.916,
    ("squeezenet1.1-7", 0.3): 97.833,
}

CPUF0 = "/sys/devices/system/cpu/cpu0/cpufreq"
POL = "/sys/devices/system/cpu/cpufreq/policy0"
HWMIN = Q.rd(CPUF0 + "/cpuinfo_min_freq")
HWMAX = Q.rd(CPUF0 + "/cpuinfo_max_freq")
_FREQ_F = CPUF0 + "/scaling_cur_freq"
_TEMP_F = "/sys/class/thermal/thermal_zone0/temp"


def curf():
    try:
        with open(_FREQ_F) as f:
            return int(f.read())
    except Exception:
        return -1


def tempm():
    try:
        with open(_TEMP_F) as f:
            return int(f.read())
    except Exception:
        return -1


class JitterSampler(Q.PmicSampler):
    """The paper's PmicSampler with one change: the sleep between reads is
    drawn uniformly from [0, 2 x period] instead of fixed, so the mean interval
    is unchanged (~46 ms) but its phase against any inference period is random.
    _read() and integrate() are inherited unchanged. Each sample also carries
    the cpufreq clock and SoC temperature (two sysfs reads after the timestamp;
    integrate() uses only fields 0 to 3)."""

    def __init__(self, period=0.023, seed=JITTER_SEED):
        super().__init__(period)
        self.rng = random.Random(seed)

    def _loop(self):
        while not self._stop.is_set():
            try:
                tot, core, ddr = self._read()
                self.samples.append((time.perf_counter(), tot, core, ddr,
                                     curf(), tempm()))
            except Exception:
                pass
            time.sleep(self.period * 2.0 * self.rng.random())


def prune(pmic, keep_s=5.0):
    lim = time.perf_counter() - keep_s
    k = 0
    for s in pmic.samples:
        if s[0] >= lim:
            break
        k += 1
    if k:
        del pmic.samples[:k]


def cpustat():
    out = {}
    with open("/proc/stat") as f:
        for ln in f:
            if not ln.startswith("cpu"):
                break
            p = ln.split()
            v = [int(x) for x in p[1:9]]
            out[p[0]] = (sum(v), v[3] + v[4])   # total, idle + iowait
    return out


def busy(a, b):
    r = {}
    for k in b:
        if k in a:
            dt = b[k][0] - a[k][0]
            r[k] = round(1.0 - (b[k][1] - a[k][1]) / dt, 4) if dt > 0 else None
    return r


def time_in_state():
    out = {}
    try:
        with open(POL + "/stats/time_in_state") as f:
            for ln in f:
                k, v = ln.split()
                out[int(k)] = int(v)
    except Exception:
        pass
    return out


def total_trans():
    try:
        return int(Q.rd(POL + "/stats/total_trans"))
    except Exception:
        return None


def tis_delta(a, b):
    d = {k: b[k] - a.get(k, 0) for k in b}
    tot = sum(d.values())
    return {str(k): round(v / tot, 4) for k, v in d.items() if v} if tot else {}


def gov_tunables(name):
    out = {}
    for base in ("/sys/devices/system/cpu/cpufreq/" + name, POL + "/" + name):
        if os.path.isdir(base):
            for fn in sorted(os.listdir(base)):
                out[base + "/" + fn] = Q.rd(os.path.join(base, fn))
    return out


_TUN = {}


def set_arm(arm):
    if arm == "pinned":
        Q.governor("performance")
        Q.set_freq(2400000)
    else:
        Q.write_limits(HWMIN, HWMAX)
        Q.governor(arm)
        if arm not in _TUN:
            _TUN[arm] = gov_tunables(arm)
            Q.append(OUT, {"stage": "tunables", "arm": arm, "files": _TUN[arm]})
    got = Q.governor()
    want = "performance" if arm == "pinned" else arm
    lim = Q.limits()
    return got, lim, (got == want)


def window_extra(pmic, t0, t1):
    """Sampler cadence and (jitter sampler only) clock residency in samples."""
    s = [x for x in pmic.samples if t0 <= x[0] <= t1]
    out = {}
    if len(s) >= 3:
        iv = [1000.0 * (s[i][0] - s[i - 1][0]) for i in range(1, len(s))]
        m = sum(iv) / len(iv)
        sd = (sum((v - m) ** 2 for v in iv) / (len(iv) - 1)) ** 0.5
        out.update({"si_mean_ms": m, "si_sd_ms": sd, "si_cv": sd / m if m else None})
    if s and len(s[0]) >= 6:
        fs = [x[4] for x in s]
        out["smp_frac_1500"] = sum(1 for f in fs if f == 1500000) / len(fs)
        out["smp_frac_2400"] = sum(1 for f in fs if f == 2400000) / len(fs)
        out["smp_freq_mean_khz"] = sum(fs) / len(fs)
        out["smp_temp_max_c"] = max(x[5] for x in s) / 1000.0
    return out, s


def raw_dump(kind, key, t0, lat, f0, s):
    rec = {"kind": kind, "key": key,
           "lat_ms": [round(v, 3) for v in lat] if lat is not None else None,
           "f0_khz": f0,
           "pmic": [[round(x[0] - t0, 4), round(x[1], 4)] + ([x[4]] if len(x) >= 6 else [])
                    for x in s]}
    Q.append(RAW, rec)


def duty_cell(pmic, sampler, arm, model, d1, th, rep, block, pos):
    period = PERIOD_MS[(model, d1)] / 1000.0
    path, res = Q.C.MODELS[model]
    got, lim, ok = set_arm(arm)
    Q.cooldown(Q.C.COOL_TO)
    rec = {"stage": "duty", "arm": arm, "sampler": sampler, "model": model,
           "threads": th, "one_thread_duty": d1, "rep": rep, "block": block,
           "pos": pos, "period_ms": 1000.0 * period, "governor_actual": got,
           "limits": lim, "arm_ok": ok, "pre": Q.thermal()}
    if not ok:
        rec["error"] = "governor/limits not applied"
        Q.log(OUT, rec)
        return rec
    try:
        sess = Q.make_session(path, th)
        iname, shape = Q.input_spec(sess, res)
        x = np.random.default_rng(SEED + rep).standard_normal(shape).astype(np.float32)
        t = time.perf_counter()
        while time.perf_counter() - t < WARM:
            sess.run(None, {iname: x})

        def loop(dur, record):
            lat, f0, over = [], [], 0
            t0 = time.perf_counter()
            nxt = t0
            while time.perf_counter() - t0 < dur:
                nxt += period
                if record:
                    f0.append(curf())
                a = time.perf_counter()
                sess.run(None, {iname: x})
                b = time.perf_counter()
                if record:
                    lat.append((b - a) * 1000.0)
                if b < nxt:
                    time.sleep(nxt - b)
                else:
                    over += 1
            return t0, time.perf_counter(), lat, f0, over

        loop(SETTLE, False)
        cs0, tis0, tr0 = cpustat(), time_in_state(), total_trans()
        t0, t1, lat, f0, over = loop(WINDOW, True)
        cs1, tis1, tr1 = cpustat(), time_in_state(), total_trans()
        la = Q.rd("/proc/loadavg")
        del sess
        srt = sorted(lat)
        rec.update({"window_s": t1 - t0, "lat_median_ms": srt[len(srt) // 2],
                    "lat_mean_ms": sum(lat) / len(lat),
                    "lat_p90_ms": srt[int(0.9 * (len(srt) - 1))],
                    "n_inferences": len(lat), "n_overruns": over,
                    "duty_cycle": sum(lat) / 1000.0 / (t1 - t0),
                    "freq_actual_khz": curf(), "temp_end_c": Q.soc_temp_c(),
                    "burst_f0_median_khz": sorted(f0)[len(f0) // 2],
                    "burst_f0_min_khz": min(f0),
                    "burst_f0_frac_below_2400": sum(1 for f in f0 if f < 2400000) / len(f0),
                    "cpu_busy": busy(cs0, cs1), "loadavg_end": la,
                    "time_in_state_frac": tis_delta(tis0, tis1),
                    "freq_transitions": (tr1 - tr0) if (tr0 is not None and tr1 is not None) else None})
        e = pmic.integrate(t0, t1)
        if e:
            rec.update(e)
            rec["energy_per_inf_mJ"] = 1000.0 * e["energy_total_J"] / len(lat)
            rec["window_energy_J"] = e["energy_total_J"]
        ex, s = window_extra(pmic, t0, t1)
        rec.update(ex)
        raw_dump("duty", [arm, sampler, model, th, d1, rep], t0, lat, f0, s)
    except Exception as exc:                                   # noqa: BLE001
        rec["error"] = str(exc)[:300]
    rec["post"] = Q.thermal()
    Q.log(OUT, rec, keys=("stage", "arm", "sampler", "model", "threads",
                          "one_thread_duty", "rep", "n_inferences", "lat_median_ms",
                          "P_mean_W", "energy_per_inf_mJ", "error"))
    gc.collect()
    prune(pmic)
    return rec


def idle_cell(pmic, sampler, arm, rep, block):
    got, lim, ok = set_arm(arm)
    Q.cooldown(Q.C.COOL_TO)
    rec = {"stage": "idle", "arm": arm, "sampler": sampler, "rep": rep,
           "block": block, "governor_actual": got, "limits": lim, "arm_ok": ok,
           "pre": Q.thermal()}
    cs0, tis0, tr0 = cpustat(), time_in_state(), total_trans()
    t0 = time.perf_counter()            # stage_duty3 idle: 30 s straight after cooldown
    time.sleep(30.0)
    t1 = time.perf_counter()
    cs1, tis1, tr1 = cpustat(), time_in_state(), total_trans()
    rec.update({"cpu_busy": busy(cs0, cs1), "loadavg_end": Q.rd("/proc/loadavg"),
                "time_in_state_frac": tis_delta(tis0, tis1),
                "freq_transitions": (tr1 - tr0) if (tr0 is not None and tr1 is not None) else None,
                "temp_end_c": Q.soc_temp_c()})
    e = pmic.integrate(t0, t1)
    if e:
        rec.update(e)
    ex, s = window_extra(pmic, t0, t1)
    rec.update(ex)
    raw_dump("idle", [arm, sampler, rep], t0, None, None, s)
    if not ok:
        rec["error"] = "governor/limits not applied"
    rec["post"] = Q.thermal()
    Q.log(OUT, rec, keys=("stage", "arm", "rep", "P_mean_W", "error"))
    prune(pmic)
    return rec


def sat_cell(pmic, model, th, rep, block):
    """Saturated six-second harness cell at pinned 2400 (bench.run_cell, the
    main sweep's protocol), so a single-session prediction can be formed."""
    path, res = Q.C.MODELS[model]
    got, lim, ok = set_arm("pinned")
    Q.cooldown(Q.C.COOL_TO)
    rec = {"stage": "sat", "arm": "pinned", "model": model, "threads": th,
           "rep": rep, "block": block, "governor_actual": got, "limits": lim,
           "pre": Q.thermal()}
    try:
        cs0 = cpustat()
        rec.update(Q.run_cell(path, th, pmic=pmic, res=res))
        rec["cpu_busy"] = busy(cs0, cpustat())
    except Exception as exc:                                   # noqa: BLE001
        rec["error"] = str(exc)[:300]
    rec["post"] = Q.thermal()
    Q.log(OUT, rec)
    gc.collect()
    prune(pmic)
    return rec


def plan(rep):
    """Blocks for one repetition, block order and within-block order seeded.
    duty block: one (model, duty) with all three arms x {1, 4} threads (six
    cells), so the governor-vs-pinned and 4-vs-1 comparisons are minutes apart;
    ctrl block: one formerly aliased cell x {1, 4} with the paper's unmodified
    fixed-period sampler (positive control for aliasing); sat block: one model
    x {1, 4} saturated; idle block: one arm's 30 s idle floor."""
    rng = random.Random(SEED + rep)
    blocks = []
    for m in NETS:
        for d1 in DUTIES:
            cells = [(a, th) for a in ARMS for th in (1, 4)]
            rng.shuffle(cells)
            blocks.append(("duty", m, d1, cells))
    for m, d1 in ALIASED:
        cells = [("pinned", 1), ("pinned", 4)]
        rng.shuffle(cells)
        blocks.append(("ctrl", m, d1, cells))
    for m in NETS:
        cells = [("pinned", 1), ("pinned", 4)]
        rng.shuffle(cells)
        blocks.append(("sat", m, None, cells))
    for a in ARMS:
        blocks.append(("idle", None, None, [(a, 0)]))
    rng.shuffle(blocks)
    return blocks


def check_periods():
    path = os.path.join(Q.HARNESS, "data", "E_duty3.jsonl")
    per = {}
    with open(path) as f:
        for ln in f:
            r = json.loads(ln)
            if r.get("model") != "__idle__":
                per.setdefault((r["model"], r["one_thread_duty"]), []).append(r["period_ms"])
    out = {}
    for k, v in PERIOD_MS.items():
        v2 = sorted(per.get(k, []))
        med = (v2[len(v2) // 2] + v2[(len(v2) - 1) // 2]) / 2.0 if v2 else None
        out["%s@%.1f" % k] = {"used_ms": v, "E_duty3_median_ms": med,
                              "abs_diff_ms": abs(med - v) if med else None}
    return out


class Deadline(Exception):
    pass


def main():
    t_start = time.time()
    plans = {rep: plan(rep) for rep in range(1, REPS + 1)}
    Q.write_meta("meta.json", {
        "design": "duty3 protocol x {pinned 2400, ondemand, schedutil}, jittered sampler; "
                  "ctrl = aliased cells with fixed sampler; sat = saturated 6 s pinned cells",
        "seed": SEED, "jitter_seed": JITTER_SEED, "reps": REPS, "window_s": WINDOW,
        "warm_s": WARM, "settle_s": SETTLE, "budget_s": BUDGET_S,
        "period_check": check_periods(),
        "harness_extra": {f: Q.model_record(os.path.join(Q.HARNESS, f)) for f in
                          ("stages11.py", "data/E_duty3.jsonl", "data/E_threads.jsonl",
                           "data/E_threads3.jsonl", "data/E_idlegov.jsonl")},
        "models": {m: Q.model_record(Q.C.MODELS[m][0]) for m in NETS},
        "hw": {"min": HWMIN, "max": HWMAX,
               "driver": Q.rd(CPUF0 + "/scaling_driver"),
               "available_governors": Q.rd(CPUF0 + "/scaling_available_governors"),
               "transition_latency_ns": Q.rd(CPUF0 + "/cpuinfo_transition_latency")},
        "plans": {str(r): [[b[0], b[1], b[2], b[3]] for b in p] for r, p in plans.items()}})
    pmic = JitterSampler()
    pmic.start()
    complete = True
    errors = 0
    try:
        for rep in range(1, REPS + 1):
            for bi, (kind, m, d1, cells) in enumerate(plans[rep]):
                if time.time() - t_start + BLOCK_EST_S > BUDGET_S:
                    complete = False
                    Q.append(OUT, {"stage": "deadline", "rep": rep, "block": bi,
                                   "elapsed_s": time.time() - t_start})
                    print("deadline reached at rep %d block %d" % (rep, bi), flush=True)
                    raise Deadline()
                if kind == "ctrl":
                    pmic.stop()
                    fixed = Q.PmicSampler()          # the paper's sampler, unmodified
                    fixed.start()
                    try:
                        for pos, (a, th) in enumerate(cells):
                            r = duty_cell(fixed, "fixed", a, m, d1, th, rep, bi, pos)
                            errors += "error" in r
                    finally:
                        fixed.stop()
                        pmic.start()
                    continue
                for pos, (a, th) in enumerate(cells):
                    if kind == "duty":
                        r = duty_cell(pmic, "jitter", a, m, d1, th, rep, bi, pos)
                    elif kind == "sat":
                        r = sat_cell(pmic, m, th, rep, bi)
                    else:
                        r = idle_cell(pmic, "jitter", a, rep, bi)
                    errors += "error" in r
            Q.append(OUT, {"stage": "rep_done", "rep": rep,
                           "elapsed_s": time.time() - t_start})
    except Deadline:
        pass
    finally:
        pmic.stop()
        Q.governor("performance")
        Q.set_freq(2400000)
    Q.append(OUT, {"stage": "session_end", "complete": complete, "errors": errors,
                   "elapsed_s": time.time() - t_start})
    print("session_end complete=%s errors=%d elapsed=%.1f min"
          % (complete, errors, (time.time() - t_start) / 60.0), flush=True)
    if not complete:
        return 5
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
