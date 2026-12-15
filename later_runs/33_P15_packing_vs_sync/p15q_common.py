#!/usr/bin/env python3
"""Shared helpers for the queued P15 jobs (30 to 35). A copy sits in every job
folder so each folder is self-contained.

Reads, never writes, the existing P15 harness in ~/p15v2 (bench.py, pmic.py,
campaign.py, stages3.py, perf_target3.py) and the existing model files. Every
result goes under <jobdir>/results. Run with PYTHONDONTWRITEBYTECODE=1 so no
__pycache__ is written into ~/p15v2.
"""
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
HARNESS = os.path.join(HOME, "p15v2")
sys.path.insert(0, HARNESS)

import campaign as C                                            # noqa: E402
from bench import append, input_spec, make_session, measure_idle, run_cell  # noqa: E402,F401
from pmic import (PmicSampler, cooldown, cur_freq, governor, limits,  # noqa: E402,F401
                  set_freq, soc_temp_c, write_limits)

JOB = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(JOB, "results")
os.makedirs(RES, exist_ok=True)

CNN9 = ["squeezenet1.1-7", "shufflenet-v2-10", "mobilenetv2-12", "googlenet-12",
        "efficientnet-lite4-11", "resnet18-v1-7", "resnet50-v1-7", "densenet-12",
        "mnv3-cifar"]
CPUF = "/sys/devices/system/cpu/cpu0/cpufreq"


def rd(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return None


def _fan_dir():
    base = "/sys/class/hwmon"
    try:
        for h in sorted(os.listdir(base)):
            if rd(os.path.join(base, h, "name")) == "pwmfan":
                return os.path.join(base, h)
    except Exception:
        pass
    return None


FAN = _fan_dir()


def vc(*args):
    try:
        return subprocess.run(["vcgencmd"] + list(args), capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception as e:                                    # noqa: BLE001
        return "ERR %s" % e


def thermal():
    """Logged before and after every cell (and every idle window)."""
    return {"wall": time.time(), "soc_temp_c": soc_temp_c(),
            "vc_temp": vc("measure_temp"), "vc_throttled": vc("get_throttled"),
            "vc_clock_arm": vc("measure_clock", "arm"),
            "scaling_cur_freq": cur_freq(), "governor": rd(CPUF + "/scaling_governor"),
            "fan_rpm": rd(FAN + "/fan1_input") if FAN else None,
            "fan_pwm": rd(FAN + "/pwm1") if FAN else None,
            "loadavg": rd("/proc/loadavg")}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def model_record(path):
    if not os.path.exists(path):
        return {"path": path, "missing": True}
    return {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)}


def write_meta(name, extra=None):
    import numpy
    import onnxruntime
    meta = {"job": os.path.basename(JOB), "start_wall": time.time(),
            "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version, "executable": sys.executable,
            "onnxruntime": onnxruntime.__version__, "numpy": numpy.__version__,
            "uname": platform.uname()._asdict(),
            "cpufreq": {k: rd(CPUF + "/" + k) for k in
                        ("scaling_governor", "scaling_min_freq", "scaling_max_freq",
                         "cpuinfo_min_freq", "cpuinfo_max_freq")},
            "perf_event_paranoid": rd("/proc/sys/kernel/perf_event_paranoid"),
            "sched_schedstats": rd("/proc/sys/kernel/sched_schedstats"),
            "harness_files": {f: model_record(os.path.join(HARNESS, f)) for f in
                              ("bench.py", "pmic.py", "campaign.py", "stages3.py",
                               "perf_target3.py")},
            "cool_to_c": C.COOL_TO, "thermal": thermal()}
    if extra:
        meta.update(extra)
    with open(os.path.join(RES, name), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def shuffled(cells, seed):
    cells = list(cells)
    random.Random(seed).shuffle(cells)
    return cells


def log(path, rec, keys=("stage", "arm", "cond", "model", "threads", "pass", "rep",
                         "lat_median_ms", "P_mean_W", "error")):
    append(path, rec)
    print(json.dumps({k: rec[k] for k in keys if k in rec}), flush=True)


def idle_window(pmic, out, tag, seconds=20.0):
    """In-session idle floor at the current operating point (PMIC on)."""
    cooldown(C.COOL_TO)
    rec = {"stage": "idle", "tag": tag, "pre": thermal()}
    rec.update(measure_idle(pmic, seconds))
    rec["post"] = thermal()
    log(out, rec, keys=("stage", "tag", "P_mean_W"))
    return rec
