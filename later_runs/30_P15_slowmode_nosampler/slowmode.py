#!/usr/bin/env python3
"""Job 30: is the three/four-thread slow mode tied to the on-board PMIC sampler?

Two arms, interleaved cell by cell so any time-correlated episode hits both:
  sampler_on   the harness PmicSampler (vcgencmd pmic_read_adc every 23 ms,
               a fork per read) runs from before session creation to after
               the window, exactly as in the thread sweep that showed the mode
  sampler_off  no sampler at all; latency only

Cell protocol is the harness's (bench.make_session / input_spec, 2 s warm-up,
6 s window, cooldown to campaign.COOL_TO before each cell, 2400 MHz pinned by
run.sh). Within a pass the model order is the thread sweep's fixed order at
three then four threads; the arm order inside each cell pair is shuffled per
pass with seed 3000+pass.

Sampler-free diagnostics in BOTH arms, read only at the window boundaries
(nothing samples during the window): per-thread run time, runqueue wait time
and timeslices (/proc/<pid>/task/<tid>/schedstat, kernel.sched_schedstats=1
set by run.sh), utime/stime, voluntary and involuntary context switches, last
CPU; per-CPU busy jiffies (/proc/stat); CPU time of reaped children (the
vcgencmd forks). Two workers sharing a core shows up as runqueue wait and
involuntary switches on the workers, and fewer busy cores.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p15q_common as Q   # noqa: E402

import numpy as np        # noqa: E402

PASSES = int(os.environ.get("P15Q_PASSES", "6"))
THREADS = (3, 4)
ARMS = ("sampler_on", "sampler_off")
OUT = os.path.join(Q.RES, "slowmode.jsonl")
HZ = os.sysconf("SC_CLK_TCK")


def task_snapshot(pid):
    rows = {}
    base = "/proc/%d/task" % pid
    for tid in os.listdir(base):
        try:
            with open("%s/%s/stat" % (base, tid)) as f:
                st = f.read().rsplit(")", 1)[1].split()
            with open("%s/%s/schedstat" % (base, tid)) as f:
                ss = [int(x) for x in f.read().split()]
            vcs = nvcs = 0
            with open("%s/%s/status" % (base, tid)) as f:
                for ln in f:
                    if ln.startswith("voluntary_ctxt_switches"):
                        vcs = int(ln.split()[1])
                    elif ln.startswith("nonvoluntary_ctxt_switches"):
                        nvcs = int(ln.split()[1])
            rows[tid] = {"ticks": int(st[11]) + int(st[12]), "cpu": int(st[36]),
                         "state": st[0], "run_ns": ss[0], "wait_ns": ss[1],
                         "slices": ss[2], "vcs": vcs, "nvcs": nvcs,
                         "comm": Q.rd("%s/%s/comm" % (base, tid))}
        except Exception:
            pass
    return rows


def proc_children_ticks(pid):
    with open("/proc/%d/stat" % pid) as f:
        st = f.read().rsplit(")", 1)[1].split()
    return int(st[11]) + int(st[12]), int(st[13]) + int(st[14])


def cpu_jiffies():
    rows = {}
    with open("/proc/stat") as f:
        for ln in f:
            if ln.startswith("cpu") and ln[3].isdigit():
                v = [int(x) for x in ln.split()[1:9]]
                rows[ln.split()[0]] = (sum(v) - v[3] - v[4], sum(v))
    return rows


def diag(a, b, wall, sampler_tid):
    tasks = []
    for tid, tb in b.items():
        ta = a.get(tid)
        if ta is None:
            continue
        run_s = (tb["run_ns"] - ta["run_ns"]) / 1e9
        tasks.append({"tid": int(tid), "comm": tb["comm"],
                      "sampler": str(sampler_tid) == tid,
                      "run_s": round(run_s, 4),
                      "wait_s": round((tb["wait_ns"] - ta["wait_ns"]) / 1e9, 4),
                      "slices": tb["slices"] - ta["slices"],
                      "cpu_ticks": tb["ticks"] - ta["ticks"],
                      "vcs": tb["vcs"] - ta["vcs"], "nvcs": tb["nvcs"] - ta["nvcs"],
                      "cpu_end": tb["cpu"], "state_end": tb["state"]})
    # workers: non-sampler threads that ran for at least a fifth of the window
    w = [t for t in tasks if not t["sampler"] and
         max(t["run_s"], t["cpu_ticks"] / HZ) >= 0.2 * wall]
    have_ss = any(t["run_s"] > 0 for t in tasks)
    busy = (sum(t["run_s"] for t in w) if have_ss
            else sum(t["cpu_ticks"] for t in w) / HZ)
    return tasks, {
        "n_workers": len(w),
        "worker_busy_cores": busy / wall,
        "worker_runq_wait_frac": (sum(t["wait_s"] for t in w) / (wall * len(w))
                                  if w and have_ss else None),
        "worker_max_wait_s": max((t["wait_s"] for t in w), default=None),
        "worker_nvcs_per_s": sum(t["nvcs"] for t in w) / wall,
        "worker_cpus_end": sorted(t["cpu_end"] for t in w),
        "schedstats_live": have_ss}


def cell(arm, model, th, pss, pos):
    path, res = Q.C.MODELS[model]
    rec = {"stage": "slowmode", "arm": arm, "model": model, "threads": th,
           "pass": pss, "pos": pos, "freq_target_khz": 2400000}
    if not os.path.exists(path):
        rec["error"] = "missing model"
        return rec
    Q.cooldown(Q.C.COOL_TO)
    rec["pre"] = Q.thermal()
    pmic = None
    sampler_tid = None
    pid = os.getpid()
    try:
        if arm == "sampler_on":
            pmic = Q.PmicSampler()
            pmic.start()
            sampler_tid = pmic._thr.native_id
        sess = Q.make_session(path, th)
        name, shape = Q.input_spec(sess, res)
        x = np.random.randn(*shape).astype(np.float32)
        t = time.perf_counter()
        while time.perf_counter() - t < 2.0:
            sess.run(None, {name: x})
        ta, ca, pa = task_snapshot(pid), cpu_jiffies(), proc_children_ticks(pid)
        lat = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 6.0:
            s = time.perf_counter()
            sess.run(None, {name: x})
            lat.append((time.perf_counter() - s) * 1000.0)
        t1 = time.perf_counter()
        tb, cb, pb = task_snapshot(pid), cpu_jiffies(), proc_children_ticks(pid)
        wall = t1 - t0
        srt = sorted(lat)
        rec.update({"input_shape": shape, "n_inferences": len(lat), "wall_s": wall,
                    "lat_median_ms": srt[len(srt) // 2],
                    "lat_p95_ms": srt[int(0.95 * (len(srt) - 1))],
                    "lat_mean_ms": sum(lat) / len(lat),
                    "throughput_ips": len(lat) / wall,
                    "lat_ms": [round(v, 3) for v in lat],
                    "freq_actual_khz": Q.cur_freq()})
        tasks, summ = diag(ta, tb, wall, sampler_tid)
        rec["tasks"] = tasks
        rec.update(summ)
        per_cpu = {c: (cb[c][0] - ca[c][0]) / HZ / wall for c in cb if c in ca}
        rec["cpu_busy_frac"] = {c: round(v, 4) for c, v in per_cpu.items()}
        rec["sys_busy_cores"] = sum(per_cpu.values())
        rec["proc_busy_cores"] = (pb[0] - pa[0]) / HZ / wall
        rec["children_cpu_s"] = (pb[1] - pa[1]) / HZ
        rec["other_busy_cores"] = (rec["sys_busy_cores"] - rec["proc_busy_cores"]
                                   - rec["children_cpu_s"] / wall)
        if pmic is not None:
            e = pmic.integrate(t0, t1)
            if e:
                rec.update(e)
                rec["energy_per_inf_mJ"] = 1000.0 * e["energy_total_J"] / len(lat)
        del sess
    except Exception as exc:                                  # noqa: BLE001
        rec["error"] = str(exc)[:300]
    finally:
        if pmic is not None:
            pmic.stop()
    rec["post"] = Q.thermal()
    return rec


def main():
    models = {m: Q.model_record(Q.C.MODELS[m][0]) for m in Q.CNN9}
    Q.write_meta("meta.json", {"passes": PASSES, "threads": THREADS, "arms": ARMS,
                               "seed_rule": "random.Random(3000+pass) shuffles each cell's arm pair",
                               "models": models})
    n = bad = 0
    for pss in range(1, PASSES + 1):
        rng = Q.random.Random(3000 + pss)
        pos = 0
        for th in THREADS:
            for m in Q.CNN9:
                arms = list(ARMS)
                rng.shuffle(arms)
                for arm in arms:
                    rec = cell(arm, m, th, pss, pos)
                    pos += 1
                    n += 1
                    bad += "error" in rec
                    Q.log(OUT, rec)
    print("cells=%d errors=%d" % (n, bad), flush=True)
    return 0 if bad <= 0.1 * n else 2


if __name__ == "__main__":
    sys.exit(main())
