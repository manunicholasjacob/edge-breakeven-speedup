#!/usr/bin/env python3
"""E4 (runs on the Pi 5): (a) perf-stat counters with the ONNX Runtime
spin-wait on and off on ALL EIGHT ImageNet-scale networks plus the CIFAR-scale
network, at 1 and 4 threads, same two-phase startup-subtraction protocol and the
same six-event set as stages3/stages4 (perf_target3.py runner); (b) per-core
residency during 3- and 4-thread cells, logged from /proc/stat and from each
worker thread's last-run CPU (/proc/<pid>/task/*/stat field 39) at 20 Hz.

Answers: TC R2-4b (spin share tested on two networks only), R3-M5 (L2/stall
growth with spin off, all networks), R2-3 and the slow mode (does a slow
repetition coincide with two workers sharing a core?).

Usage: nohup python3 e4_spin_all.py --part counters  --out data/E4_perfspin_all.jsonl &
       nohup python3 e4_spin_all.py --part residency --out data/E4_residency.jsonl &
"""
import argparse
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import e_common as E  # noqa: E402
from stages3 import EVENTS, parse_perf  # noqa: E402  (harness module in ~/p15v2)

N_ITER = 60
RUNNER = os.path.join(E.HARNESS, "perf_target3.py")


def run_perf(path, th, res, n_iter, spin):
    import json
    # perf runs as the user (perf_event_paranoid=-1 is set by the queue); under sudo, root's python
    # cannot see the user-site onnxruntime and every cell failed silently (fixed 24 Nov 2026).
    cmd = ["perf", "stat", "-x,", "-e", ",".join(EVENTS), "--",
           sys.executable, RUNNER, path, str(th), str(res or 0), str(n_iter), spin]
    p = subprocess.run(cmd, capture_output=True, text=True)
    body = {}
    for ln in p.stdout.splitlines():
        if ln.startswith("{"):
            body = json.loads(ln)
    return parse_perf(p.stderr), body


def part_counters(out, reps=3):
    seen = E.done_keys(out, ("model", "threads", "spin", "rep"))
    for rep in range(1, reps + 1):
        cells = E.shuffled([(m, th, s) for m in E.CNN9 for th in (1, 4) for s in ("1", "0")],
                           9500 + rep)
        for m, th, spin in cells:
            if (m, str(th), spin, str(rep)) in seen:
                continue
            path, res = E.C.MODELS[m]
            E.cooldown(E.C.COOL_TO)
            base, _ = run_perf(path, th, res, 0, spin)
            full, body = run_perf(path, th, res, N_ITER, spin)
            if not (base and full and body):
                E.log(out, {"stage": "E4_perfspin_all", "model": m, "threads": th, "spin": spin, "rep": rep,
                            "error": "perf or runner produced no output"})
                continue
            delta = {k: full[k][0] - base.get(k, (0.0,))[0] for k in full}
            mux = {k: min(full[k][1], base.get(k, (100.0,))[1]) for k in full}
            E.log(out, {"stage": "E4_perfspin_all", "model": m, "res": res, "threads": th,
                        "spin": spin, "rep": rep, "counters": delta, "pct_running": mux,
                        "implied_busy_cores": delta.get("cycles", 0) / (body["wall_s"] * 2.4e9),
                        "run": body, "freq_actual_khz": E.cur_freq(),
                        "temp_end_c": E.soc_temp_c()})


def cpu_times():
    rows = {}
    for ln in open("/proc/stat"):
        if ln.startswith("cpu") and ln[3].isdigit():
            f = ln.split()
            rows[f[0]] = [int(x) for x in f[1:8]]
    return rows


def residency_sampler(pid, stop, samples):
    while not stop.is_set():
        placement = {}
        try:
            for tid in os.listdir("/proc/%d/task" % pid):
                with open("/proc/%d/task/%s/stat" % (pid, tid)) as f:
                    fields = f.read().rsplit(")", 1)[1].split()
                placement[tid] = (int(fields[36]), fields[0])   # processor, state
        except Exception:
            pass
        samples.append((time.perf_counter(), cpu_times(), placement))
        time.sleep(0.05)


def part_residency(out, reps=10):
    """ResNet-18 and GoogLeNet at 3 and 4 threads, 10 reps each, PMIC on,
    residency sampled in-process (same pid as the ORT session)."""
    seen = E.done_keys(out, ("model", "threads", "rep"))
    pmic = E.PmicSampler(); pmic.start()
    try:
        for rep in range(1, reps + 1):
            for m in ("resnet18-v1-7", "googlenet-12"):
                for th in (3, 4):
                    if (m, str(th), str(rep)) in seen:
                        continue
                    path, res = E.C.MODELS[m]
                    E.cooldown(E.C.COOL_TO)
                    stop, samples = threading.Event(), []
                    thr = threading.Thread(target=residency_sampler,
                                           args=(os.getpid(), stop, samples), daemon=True)
                    thr.start()
                    rec = {"stage": "E4_residency", "model": m, "threads": th, "rep": rep}
                    rec.update(E.run_cell(path, th, pmic=pmic, res=res))
                    stop.set(); thr.join()
                    # summarise: per-sample count of distinct CPUs hosting running ORT threads
                    shared = 0
                    for _, _, pl in samples:
                        running = [cpu for cpu, st_ in pl.values() if st_ == "R"]
                        if len(running) > len(set(running)):
                            shared += 1
                    first, last = samples[0][1], samples[-1][1]
                    busy = {c: (sum(last[c][:3]) - sum(first[c][:3])) for c in last}
                    rec.update({"n_res_samples": len(samples),
                                "frac_samples_core_shared": shared / max(len(samples), 1),
                                "busy_jiffies_per_cpu": busy})
                    E.log(out, rec)
    finally:
        pmic.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["counters", "residency"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E.busy_guard()
    E.pin(2400000)
    (part_counters if a.part == "counters" else part_residency)(a.out)
