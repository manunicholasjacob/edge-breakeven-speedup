#!/usr/bin/env python3
"""E3 v2 (runs on the Pi 5): PyTorch as a second CNN runtime, with the thread count fixed per process.

Why v2: v1 (e3_pytorch.py, 24 Nov 16:16 UTC run, data/E3_torch.jsonl) called torch.set_num_threads(n)
inside one long-lived process. With torch 2.15.0+cpu on aarch64 that does not bound the work to n
threads once the pool has started at 4: a check on 24 Nov gave ResNet-18 at "1 thread" 84.7 ms with
2.28 cores of CPU time per wall second, against 161.3 ms and 0.99 cores with OMP_NUM_THREADS=1 in a
fresh process. v1's thread axis is therefore not a thread axis, and its speedups and energy ratios are void.

v2: the parent pins the clock, samples the PMIC and logs; each cell runs in a fresh child process with
OMP_NUM_THREADS=n set before torch is imported. The child reports its measurement window in
time.perf_counter() (CLOCK_MONOTONIC on Linux, shared across processes) and its CPU time, so every record
carries cpu_per_wall as a check that n threads were used. Same seven networks, same 6 s windows after
2 s warm-up, same randomised order per repetition, 5 repetitions, same cooldown.
Usage: nohup python3 e3_pytorch_v2.py --out data/E3_torch_v2.jsonl &  (run with ~/e3venv/bin/python)
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

NETS = ["squeezenet1.1", "shufflenet-v2", "mobilenetv2", "googlenet", "resnet18", "resnet50", "densenet121"]
K = 2400000

CHILD = r'''
import json, sys, time, os
import torch, torchvision.models as tvm
NETS = {"squeezenet1.1": lambda: tvm.squeezenet1_1(weights=None),
        "shufflenet-v2": lambda: tvm.shufflenet_v2_x1_0(weights=None),
        "mobilenetv2": lambda: tvm.mobilenet_v2(weights=None),
        "googlenet": lambda: tvm.googlenet(weights=None, aux_logits=False, init_weights=False),
        "resnet18": lambda: tvm.resnet18(weights=None),
        "resnet50": lambda: tvm.resnet50(weights=None),
        "densenet121": lambda: tvm.densenet121(weights=None)}
m = NETS[sys.argv[1]]().eval(); x = torch.randn(1, 3, 224, 224)
meas_s, warm_s = 6.0, 2.0
with torch.inference_mode():
    t = time.perf_counter()
    while time.perf_counter() - t < warm_s:
        m(x)
    lat = []
    c0 = time.process_time(); w0 = time.time(); t0 = time.perf_counter()
    while time.perf_counter() - t0 < meas_s:
        a = time.perf_counter(); m(x); lat.append((time.perf_counter() - a) * 1e3)
    t1 = time.perf_counter(); w1 = time.time(); c1 = time.process_time()
lat.sort()
print(json.dumps({"lat_median_ms": lat[len(lat) // 2], "n_inferences": len(lat), "t0": t0, "t1": t1,
                  "win_start_wall": w0, "win_end_wall": w1, "wall_s": t1 - t0,
                  "cpu_per_wall": (c1 - c0) / (t1 - t0), "torch": torch.__version__,
                  "torch_num_threads": torch.get_num_threads(),
                  "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS")}))
'''


def main():
    import e_common as E
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    E.busy_guard()
    E.pin(K)
    pmic = E.PmicSampler(); pmic.start()
    try:
        seen = E.done_keys(a.out, ("model", "threads", "rep"))
        for rep in range(1, a.reps + 1):
            cells = [(m, th) for m in NETS for th in (1, 2, 3, 4)]
            random.Random(9400 + rep).shuffle(cells)
            for m, th in cells:
                if (m, str(th), str(rep)) in seen:
                    continue
                E.cooldown(E.C.COOL_TO)
                rec = {"stage": "E3_torch_v2", "model": m, "threads": th, "rep": rep,
                       "freq_khz": K, "temp_before_c": E.soc_temp_c()}
                env = dict(os.environ, OMP_NUM_THREADS=str(th))
                out = subprocess.run([sys.executable, "-c", CHILD, m], env=env, capture_output=True,
                                     text=True, timeout=300)
                try:
                    r = json.loads(out.stdout.strip().splitlines()[-1])
                except Exception:
                    rec["error"] = (out.stderr or "")[-400:]
                    E.log(a.out, rec)
                    continue
                rec.update(r)
                rec["freq_actual_khz"] = E.cur_freq()
                rec.update(pmic.integrate(r["t0"], r["t1"]) or {})
                E.log(a.out, rec)
    finally:
        pmic.stop()


if __name__ == "__main__":
    main()
