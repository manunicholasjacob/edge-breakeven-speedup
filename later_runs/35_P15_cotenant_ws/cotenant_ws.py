#!/usr/bin/env python3
"""Job 35: co-tenants with a real working set (Sec. VIII co-tenancy, TC R3-M8,
CAL-R3 co-tenancy).

The paper's co-tenancy check put one ResNet-18 inference thread beside a
compute-bound stress-ng --cpu co-tenant on the other three cores (cotenant2
stage) and calls its 1.6% slowdown a lower bound because that co-tenant has
almost no working set. This job measures the same arrangement with two
co-tenants that do have one, and repeats the compute-bound one as a reference:
  cpu     stress-ng --cpu 3                      (reference, no working set)
  matrix  stress-ng --matrix 3 --matrix-method prod --matrix-size 256
          (three 256x256 matrices per instance: beyond the 512 KB private L2,
           three instances together beyond the 2 MB shared L3)
  stream  stress-ng --stream 3 --stream-l3-size 4M (DRAM bandwidth)
Conditions: infer1_alone, infer1_plus_{cpu,matrix,stream}, {cpu,matrix,stream}3_alone,
infer4_alone. One 12 s window per condition as in cotenant2, but the co-tenant
now covers the whole window: it starts 1 s before the inference session is
built and is stopped with SIGINT right after the window, and its throughput is
taken from its own bogo-ops and run time. 4 reps, order shuffled per rep with
seed 3500+rep, PMIC on (total, core and DDR rails), 2400 MHz pinned.
"""
import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p15q_common as Q   # noqa: E402

WINDOW = 12.0
REPS = int(os.environ.get("P15Q_REPS", "4"))
TMP = os.path.join(Q.RES, "stress_tmp")
HOGS = {
    "cpu": ["--cpu", "3"],
    "matrix": ["--matrix", "3", "--matrix-method", "prod", "--matrix-size", "256"],
    "stream": ["--stream", "3", "--stream-l3-size", "4M"],
}
CONDS = ["infer1_alone", "infer1_plus_cpu", "infer1_plus_matrix", "infer1_plus_stream",
         "cpu3_alone", "matrix3_alone", "stream3_alone", "infer4_alone"]
OUT = os.path.join(Q.RES, "cotenant_ws.jsonl")


def start_hog(kind):
    os.makedirs(TMP, exist_ok=True)
    cmd = ["stress-ng"] + HOGS[kind] + ["--timeout", "90s", "--metrics-brief",
                                         "--temp-path", TMP]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p, time.perf_counter()


def stop_hog(p, kind, t_start):
    try:
        p.send_signal(signal.SIGINT)
        out = p.communicate(timeout=30)[0]
    except Exception:                                         # noqa: BLE001
        p.kill()
        out = p.communicate()[0] if p.stdout else ""
    t_end = time.perf_counter()
    r = {"hog": kind, "hog_cmd": " ".join(HOGS[kind]), "hog_wall_s": t_end - t_start,
         "hog_rc": p.returncode, "hog_out_tail": (out or "")[-1500:]}
    # metrics line: "<stressor>  <bogo ops>  <real s>  <usr s>  <sys s>  <ops/s real> ..."
    m = re.search(r"\]\s+%s\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)" % kind, out or "")
    if m:
        r.update({"hog_bogo_ops": int(m.group(1)), "hog_real_s": float(m.group(2)),
                  "hog_usr_s": float(m.group(3)), "hog_sys_s": float(m.group(4)),
                  "hog_bogo_per_inst_s": int(m.group(1)) / float(m.group(2)) / 3.0
                  if float(m.group(2)) > 0 else None})
    return r


def condition(cond, rep, pos, pmic, path, res):
    Q.cooldown(Q.C.COOL_TO)
    rec = {"stage": "cotenant_ws", "cond": cond, "rep": rep, "pos": pos,
           "window_s": WINDOW, "pre": Q.thermal()}
    kind = None
    if "_plus_" in cond:
        kind = cond.split("_plus_")[1]
    elif cond.endswith("3_alone"):
        kind = cond[:-len("3_alone")]
    hog = None
    try:
        if kind:
            hog, ths = start_hog(kind)
            time.sleep(1.0)
        if cond.startswith("infer"):
            th = 4 if cond.startswith("infer4") else 1
            rec.update(Q.run_cell(path, th, meas_s=WINDOW, warm_s=2.0, pmic=pmic, res=res))
        else:
            time.sleep(2.0)            # stands in for session build and warm-up
            t0 = time.perf_counter()
            time.sleep(WINDOW)
            t1 = time.perf_counter()
            e = pmic.integrate(t0, t1)
            if e:
                rec.update(e)
    except Exception as exc:                                  # noqa: BLE001
        rec["error"] = str(exc)[:300]
    finally:
        if hog is not None:
            rec.update(stop_hog(hog, kind, ths))
    rec["post"] = Q.thermal()
    return rec


def main():
    path, res = Q.C.MODELS["resnet18-v1-7"]
    Q.write_meta("meta.json", {"conds": CONDS, "hogs": HOGS, "window_s": WINDOW,
                               "reps": REPS, "stress_ng": subprocess.run(
                                   ["stress-ng", "--version"], capture_output=True,
                                   text=True).stdout.strip(),
                               "order_seed_rule": "shuffled per rep with seed 3500+rep",
                               "models": {"resnet18-v1-7": Q.model_record(path)}})
    Q.set_freq(2400000)
    pmic = Q.PmicSampler()
    pmic.start()
    n = bad = 0
    try:
        Q.idle_window(pmic, OUT, "start")
        for rep in range(1, REPS + 1):
            for pos, cond in enumerate(Q.shuffled(CONDS, 3500 + rep)):
                rec = condition(cond, rep, pos, pmic, path, res)
                n += 1
                bad += "error" in rec
                Q.log(OUT, rec, keys=("stage", "cond", "rep", "lat_median_ms", "P_mean_W",
                                      "hog_bogo_per_inst_s", "error"))
        Q.idle_window(pmic, OUT, "end")
    finally:
        pmic.stop()
    print("cells=%d errors=%d" % (n, bad), flush=True)
    return 0 if bad <= 0.1 * n else 2


if __name__ == "__main__":
    sys.exit(main())
