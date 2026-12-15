#!/usr/bin/env python3
"""E3 (runs on the Pi 5): a second CNN runtime. PyTorch (OpenMP intra-op
threads, its own conv kernels) on seven of the eight architectures, built from
torchvision definitions with untrained weights (weights=None: latency and power
do not depend on weight values, and no download is needed). EfficientNet-Lite4
has no torchvision definition and is omitted. Stock definitions only, so the
symbolic-dimension re-export question (S12) does not arise.

Answers: TC R2-3 (one CNN runtime), CAL R1 (speedup depends on backend),
TC R3-M1 (does the four-thread dynamic verdict hold on another runtime?).
Power: PMIC as in the paper; if the E1 meter is attached, run
e1_meter_logger.py on the second machine at the same time (windows carry wall time).

Setup on the Pi (once, outside the measurement window):
  python3 -m venv ~/e3venv && ~/e3venv/bin/pip install torch torchvision
  (record versions; aarch64 wheels exist on PyPI)
Usage: nohup ~/e3venv/bin/python e3_pytorch.py --out data/E3_torch.jsonl &
       (idle floor for this session: --stage idle, 10 x 30 s, first)
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import e_common as E  # noqa: E402

import torch  # noqa: E402
import torchvision.models as tvm  # noqa: E402

NETS = {"squeezenet1.1": lambda: tvm.squeezenet1_1(weights=None),
        "shufflenet-v2": lambda: tvm.shufflenet_v2_x1_0(weights=None),
        "mobilenetv2": lambda: tvm.mobilenet_v2(weights=None),
        "googlenet": lambda: tvm.googlenet(weights=None, aux_logits=False, init_weights=False),
        "resnet18": lambda: tvm.resnet18(weights=None),
        "resnet50": lambda: tvm.resnet50(weights=None),
        "densenet121": lambda: tvm.densenet121(weights=None)}
K = 2400000


def cell(model, th, pmic, meas_s=6.0, warm_s=2.0):
    torch.set_num_threads(th)
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        t = time.perf_counter()
        while time.perf_counter() - t < warm_s:
            model(x)
        lat = []
        w0, t0 = E.wall(), time.perf_counter()
        while time.perf_counter() - t0 < meas_s:
            a = time.perf_counter(); model(x); lat.append((time.perf_counter() - a) * 1e3)
        t1, w1 = time.perf_counter(), E.wall()
    lat.sort()
    rec = {"lat_median_ms": lat[len(lat) // 2], "n_inferences": len(lat),
           "win_start_wall": w0, "win_end_wall": w1, "wall_s": t1 - t0,
           "torch": torch.__version__, "freq_actual_khz": E.cur_freq()}
    rec.update(pmic.integrate(t0, t1) or {})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="sweep", choices=["idle", "sweep"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    E.busy_guard()
    E.pin(K)
    torch.set_num_interop_threads(1)
    pmic = E.PmicSampler(); pmic.start()
    try:
        if a.stage == "idle":
            for rep in range(1, 11):
                E.cooldown(E.C.COOL_TO); time.sleep(1)
                w0, t0 = E.wall(), time.perf_counter(); time.sleep(30)
                rec = {"stage": "E3_idle", "rep": rep, "win_start_wall": w0,
                       "win_end_wall": E.wall()}
                rec.update(pmic.integrate(t0, time.perf_counter()) or {})
                E.log(a.out, rec)
            return
        seen = E.done_keys(a.out, ("model", "threads", "rep"))
        models = {k: f().eval() for k, f in NETS.items()}
        for rep in range(1, a.reps + 1):
            cells = [(m, th) for m in NETS for th in (1, 2, 3, 4)]
            random.Random(9400 + rep).shuffle(cells)
            for m, th in cells:
                if (m, str(th), str(rep)) in seen:
                    continue
                E.cooldown(E.C.COOL_TO)
                rec = {"stage": "E3_torch", "model": m, "threads": th, "rep": rep,
                       "freq_khz": K, "temp_before_c": E.soc_temp_c()}
                rec.update(cell(models[m], th, pmic))
                E.log(a.out, rec)
    finally:
        pmic.stop()


if __name__ == "__main__":
    main()
