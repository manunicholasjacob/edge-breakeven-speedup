#!/usr/bin/env python3
"""Job 33: per-region versus work-proportional thread overhead (TC R2-4b, R3-M5).

The paper's caution: per-thread packing buffers in the matrix-multiply library
would give the same counter signature (extra L2 refills, instructions) as
thread-pool synchronisation, and the two were not separated. The ORT build on
the Pi is stripped, so symbol-level attribution (perf record) is not possible.
This job separates them by scaling instead:

  synthetic stacks of L pointwise (1x1) convolutions at 28x28, C channels,
  L in (8, 48), C in (32, 96, 256).

Synchronisation and spin-waiting cost a roughly fixed amount per parallel
region (one or a few per layer), independent of C. Packing buffers and any
duplication of shared operands across the four private L2 caches scale with
the work and weight bytes of a layer (C*C). The added counts from one to four
threads per layer, (delta(L=48) - delta(L=8)) / 40, are therefore read against C:
flat in C means per-region overhead, growing with C*C means work-proportional
overhead. Spin-wait on/off is crossed with this as in E4a. What it cannot do:
separate packing buffers from operand duplication (both are work-proportional),
or speak for the nine real networks directly.

Counting protocol is E4a's: perf stat around ~/p15v2/perf_target3.py with a
startup-only run (n_iter=0) subtracted, same six hardware events (no
multiplexing) plus two software events, 2400 MHz pinned, 3 reps, order
shuffled per rep with seed 3300+rep.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p15q_common as Q   # noqa: E402
from stages3 import EVENTS, parse_perf   # noqa: E402  (harness module, read only)

HW = 28
CS = (32, 96, 256)
LS = (8, 48)
THREADS = (1, 4)
SPINS = ("1", "0")
REPS = int(os.environ.get("P15Q_REPS", "3"))
EV = list(EVENTS) + ["context-switches", "cpu-migrations"]
RUNNER = os.path.join(Q.HARNESS, "perf_target3.py")
MD = os.path.join(Q.JOB, "models_tmp")
OUT = os.path.join(Q.RES, "packsync.jsonl")


def mpath(c, L):
    return os.path.join(MD, "pw_c%d_l%d.onnx" % (c, L))


def flops(c, L):
    return 2.0 * HW * HW * c * c * L


def n_iter(c, L):
    # about 3 s of counted work at one thread (assumes ~10 GFLOP/s plus 20 us per layer)
    est = flops(c, L) / 10e9 + L * 20e-6
    return int(max(10, min(400, 3.0 / est)))


def build():
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    os.makedirs(MD, exist_ok=True)
    rng = np.random.default_rng(4321)
    info = {}
    for c in CS:
        for L in LS:
            nodes, inits, prev = [], [], "x"
            for i in range(L):
                w = (rng.standard_normal((c, c, 1, 1)) * (2.0 / c) ** 0.5).astype(np.float32)
                inits.append(numpy_helper.from_array(w, "w%d" % i))
                nodes.append(helper.make_node("Conv", [prev, "w%d" % i], ["c%d" % i],
                                              kernel_shape=[1, 1]))
                nodes.append(helper.make_node("Relu", ["c%d" % i], ["r%d" % i]))
                prev = "r%d" % i
            g = helper.make_graph(
                nodes, "pw_%d_%d" % (c, L),
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c, HW, HW])],
                [helper.make_tensor_value_info(prev, TensorProto.FLOAT, [1, c, HW, HW])],
                inits)
            m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
            m.ir_version = 8
            onnx.checker.check_model(m)
            onnx.save(m, mpath(c, L))
            info["c%d_l%d" % (c, L)] = dict(Q.model_record(mpath(c, L)),
                                            mflop_per_inf=flops(c, L) / 1e6,
                                            weight_kb_per_layer=4 * c * c / 1e3,
                                            act_kb=4 * HW * HW * c / 1e3,
                                            n_iter=n_iter(c, L))
    return info


def run_perf(path, th, iters, spin):
    cmd = ["perf", "stat", "-x,", "-e", ",".join(EV), "--",
           sys.executable, RUNNER, path, str(th), "0", str(iters), spin]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    body = {}
    for ln in p.stdout.splitlines():
        if ln.startswith("{"):
            body = json.loads(ln)
    return parse_perf(p.stderr), body, p.stderr[-600:]


def main():
    info = build()
    Q.write_meta("meta.json", {"hw": HW, "channels": CS, "layers": LS, "threads": THREADS,
                               "spins": SPINS, "reps": REPS, "events": EV,
                               "weights_seed": 4321,
                               "order_seed_rule": "shuffled per rep with seed 3300+rep",
                               "runner": Q.model_record(RUNNER), "models": info})
    n = bad = 0
    for rep in range(1, REPS + 1):
        cells = Q.shuffled([(c, L, th, s) for c in CS for L in LS for th in THREADS
                            for s in SPINS], 3300 + rep)
        for pos, (c, L, th, spin) in enumerate(cells):
            Q.cooldown(Q.C.COOL_TO)
            it = n_iter(c, L)
            rec = {"stage": "packsync", "c": c, "layers": L, "threads": th, "spin": spin,
                   "rep": rep, "pos": pos, "n_iter": it, "pre": Q.thermal()}
            try:
                base, _, _ = run_perf(mpath(c, L), th, 0, spin)
                full, body, tail = run_perf(mpath(c, L), th, it, spin)
                if not (base and full and body):
                    rec["error"] = "perf or runner produced no output: " + tail[-300:]
                else:
                    rec["counters"] = {k: full[k][0] - base.get(k, (0.0,))[0] for k in full}
                    rec["per_inf"] = {k: v / it for k, v in rec["counters"].items()}
                    rec["pct_running"] = {k: min(full[k][1], base.get(k, (100.0,))[1])
                                          for k in full}
                    rec["run"] = body
                    rec["implied_busy_cores"] = rec["counters"].get("cycles", 0) / (
                        body["wall_s"] * 2.4e9)
            except Exception as exc:                          # noqa: BLE001
                rec["error"] = str(exc)[:300]
            rec["post"] = Q.thermal()
            n += 1
            bad += "error" in rec
            Q.log(OUT, rec, keys=("stage", "c", "layers", "threads", "spin", "rep", "error"))
    print("cells=%d errors=%d" % (n, bad), flush=True)
    return 0 if bad <= 0.1 * n else 2


if __name__ == "__main__":
    sys.exit(main())
