#!/usr/bin/env python3
"""Job 34, one session per process: between-session idle floor and per-session
break-even floor P0* (TC R3-M3).

run.sh starts this once per session k = 1..N, each a fresh process with a fresh
PMIC sampler. A session:
  1. preconditions the board: 'rest' (45 s idle) or 'load' (20 s of four-thread
     ResNet-18 inference); 8 of each across 16 sessions, order from seed 3400;
  2. cools to campaign.COOL_TO, as every harness cell does;
  3. measures two 30 s idle windows in seeded random order: 'pinned_2400'
     (performance governor, 2400 MHz pinned: the paper's dynamic-accounting
     floor) and 'ondemand' (ondemand governor over the full 1500 to 2400 MHz
     range: the paper's governor floor);
  4. at 2400 MHz pinned, runs ResNet-18 and GoogLeNet at 1 and 4 threads
     (harness cells, order seeded by 3400+k) and computes this session's
     P0* = (S4*P1 - P4)/(S4 - 1), with S4 = t1/t4, against this session's floor.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p15q_common as Q   # noqa: E402

N_SESSIONS = int(os.environ.get("P15Q_SESSIONS", "16"))
NETS = ("resnet18-v1-7", "googlenet-12")
OUT = os.path.join(Q.RES, "floor_sessions.jsonl")
HWMIN = Q.rd(Q.CPUF + "/cpuinfo_min_freq")
HWMAX = Q.rd(Q.CPUF + "/cpuinfo_max_freq")


def plan(k):
    pre = ["rest"] * (N_SESSIONS // 2) + ["load"] * (N_SESSIONS - N_SESSIONS // 2)
    Q.random.Random(3400).shuffle(pre)
    rng = Q.random.Random(3400 + k)
    wins = ["pinned_2400", "ondemand"]
    rng.shuffle(wins)
    cells = [(m, th) for m in NETS for th in (1, 4)]
    rng.shuffle(cells)
    return pre[(k - 1) % N_SESSIONS], wins, cells


def pinned():
    Q.governor("performance")
    Q.set_freq(2400000)


def window(pmic, k, name):
    if name == "ondemand":
        Q.write_limits(HWMIN, HWMAX)
        got = Q.governor("ondemand")
    else:
        pinned()
        got = Q.governor()
    Q.cooldown(Q.C.COOL_TO)
    rec = {"stage": "floor", "session": k, "window": name, "governor_actual": got,
           "pre": Q.thermal()}
    rec.update(Q.measure_idle(pmic, 30.0))
    rec["freq_after_khz"] = Q.cur_freq()
    rec["post"] = Q.thermal()
    pinned()
    Q.log(OUT, rec, keys=("stage", "session", "window", "P_mean_W"))
    return rec


def main(k):
    pre, wins, cells = plan(k)
    t_start = time.time()
    pmic = Q.PmicSampler()
    pmic.start()
    try:
        pinned()
        hdr = {"stage": "session_start", "session": k, "precondition": pre,
               "window_order": wins, "cell_order": cells,
               "uptime_s": float(Q.rd("/proc/uptime").split()[0]), "pre": Q.thermal()}
        if pre == "load":
            path, res = Q.C.MODELS["resnet18-v1-7"]
            sess = Q.make_session(path, 4)
            name, shape = Q.input_spec(sess, res)
            import numpy as np
            x = np.random.randn(*shape).astype(np.float32)
            t = time.perf_counter()
            while time.perf_counter() - t < 20.0:
                sess.run(None, {name: x})
            del sess
        else:
            time.sleep(45.0)
        hdr["after_precondition"] = Q.thermal()
        Q.log(OUT, hdr, keys=("stage", "session", "precondition"))
        floors = {w: window(pmic, k, w) for w in wins}
        res_cells = {}
        for m, th in cells:
            path, res = Q.C.MODELS[m]
            Q.cooldown(Q.C.COOL_TO)
            rec = {"stage": "cell", "session": k, "model": m, "threads": th,
                   "pre": Q.thermal()}
            try:
                rec.update(Q.run_cell(path, th, pmic=pmic, res=res))
            except Exception as exc:                          # noqa: BLE001
                rec["error"] = str(exc)[:300]
            rec["post"] = Q.thermal()
            Q.log(OUT, rec)
            res_cells[(m, th)] = rec
        summ = {"stage": "session_summary", "session": k, "precondition": pre,
                "floor_pinned_W": floors["pinned_2400"].get("P_mean_W"),
                "floor_ondemand_W": floors["ondemand"].get("P_mean_W"),
                "duration_s": time.time() - t_start}
        for m in NETS:
            a, b = res_cells.get((m, 1), {}), res_cells.get((m, 4), {})
            if all(r.get("lat_median_ms") and r.get("P_mean_W") for r in (a, b)):
                s4 = a["lat_median_ms"] / b["lat_median_ms"]
                p1, p4 = a["P_mean_W"], b["P_mean_W"]
                p0s = (s4 * p1 - p4) / (s4 - 1.0) if s4 > 1.0 else None
                summ[m] = {"S4": s4, "P1": p1, "P4": p4, "P0_star_W": p0s,
                           "margin_vs_pinned_floor_W":
                               (summ["floor_pinned_W"] - p0s)
                               if (p0s is not None and summ["floor_pinned_W"]) else None}
        Q.log(OUT, summ, keys=("stage", "session", "floor_pinned_W", "floor_ondemand_W"))
        bad = any("error" in r for r in res_cells.values()) or not all(
            f.get("P_mean_W") for f in floors.values())
        return 2 if bad else 0
    finally:
        pmic.stop()
        pinned()


if __name__ == "__main__":
    k = int(sys.argv[1])
    if k == 1:
        Q.write_meta("meta.json", {
            "sessions": N_SESSIONS, "nets": NETS,
            "plan_rule": "8 rest / 8 load shuffled with seed 3400; window and cell order seed 3400+k",
            "models": {m: Q.model_record(Q.C.MODELS[m][0]) for m in NETS},
            "plans": {i: plan(i) for i in range(1, N_SESSIONS + 1)}})
    sys.exit(main(k))
