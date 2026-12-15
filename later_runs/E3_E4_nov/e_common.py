#!/usr/bin/env python3
"""Shared helpers for the P15 resubmission experiments (E1-E5).

Runs ON THE RASPBERRY PI 5 next to the existing harness in ~/p15v2
(bench.py, pmic.py, campaign.py, stages3.py, perf_target3.py). Copy this whole
experiments/ folder to ~/p15v2/resub/ and run from there; nothing here edits
the harness.

Pi rules (standing): one heavy job at a time, always under nohup, check the
process table first (run_queue.sh does that), never two campaigns at once.
"""
import json
import os
import random
import subprocess
import sys
import time

HARNESS = os.path.expanduser("~/p15v2")
sys.path.insert(0, HARNESS)

import campaign as C                                   # noqa: E402
from bench import append, run_cell, make_session, input_spec   # noqa: E402,F401
from pmic import PmicSampler, cooldown, cur_freq, set_freq, soc_temp_c  # noqa: E402,F401

CNN9 = ["squeezenet1.1-7", "shufflenet-v2-10", "mobilenetv2-12", "googlenet-12",
        "efficientnet-lite4-11", "resnet18-v1-7", "resnet50-v1-7", "densenet-12",
        "mnv3-cifar"]


def pin(khz):
    """Pin the clock and restore the original limits and governor on exit,
    including on exception (a board left clamped corrupts later runs)."""
    import atexit
    from pmic import limits, write_limits, governor
    lo, hi = limits()
    gov = governor()
    atexit.register(lambda: (write_limits(lo, hi), governor(gov)))
    set_freq(khz)


def wall():
    """Wall-clock time (s since epoch). Both machines run chrony/NTP so the
    external meter's timestamps can be joined to window boundaries."""
    return time.time()


def done_keys(path, fields):
    return C.done_keys(path, fields)


def shuffled(cells, seed):
    cells = list(cells)
    random.Random(seed).shuffle(cells)
    return cells


def busy_guard():
    """Refuse to start if another heavy Python/perf/llama job is running."""
    out = subprocess.run(["ps", "-eo", "pid,pcpu,comm,args"], capture_output=True,
                         text=True).stdout.splitlines()[1:]
    me = os.getpid()
    heavy = []
    for ln in out:
        parts = ln.split(None, 3)
        if len(parts) < 4:
            continue
        pid, pcpu = int(parts[0]), float(parts[1])
        if pid == me:
            continue
        if pcpu > 20.0 and any(k in parts[3] for k in ("python", "perf", "llama", "stress")):
            heavy.append(ln.strip())
    if heavy:
        print("REFUSING TO START, heavy processes present:\n" + "\n".join(heavy))
        sys.exit(3)


def fiducial(seconds=2.0):
    """Four-core burst used to align the external meter trace with the
    harness clock (cross-correlation), in addition to NTP time."""
    from multiprocessing import Process

    def burn(s):
        t = time.perf_counter()
        x = 0.0
        while time.perf_counter() - t < s:
            x += 1.0
    t0 = wall()
    ps = [Process(target=burn, args=(seconds,)) for _ in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    return {"fiducial_start_wall": t0, "fiducial_end_wall": wall()}


def log(path, rec):
    append(path, rec)
    print(json.dumps({k: rec[k] for k in rec if k in
                      ("stage", "model", "threads", "rep", "lat_median_ms", "P_mean_W")}),
          flush=True)
