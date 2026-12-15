#!/usr/bin/env python3
"""Job 31: matched-work spatial control (TC R2-4a, R3-M6).

Five synthetic stacks of eight 3x3 convolutions (stride 1, same padding, ReLU)
whose FLOPs are identical, trading spatial extent against channel width:
(H=W, C) in (112,32), (56,64), (28,128), (14,256), (7,512);
FLOPs per layer 2*9*H*W*C*C = 231 MFLOP, 1.85 GFLOP per inference for all five.
If four-thread speedup still falls as H*W shrinks at fixed FLOPs, work volume
alone does not explain the resolution trend. Held fixed: FLOPs, layer count,
operator type. Not held fixed (by construction of a convolution): weight bytes
per FLOP, which is 1/(H*W), and activation bytes.

Models are built here with onnx (seeded weights) into models_tmp/ and deleted
at the end (run.sh trap). Harness cells (bench.run_cell, PMIC on, 2 s warm-up,
6 s window, cooldown) at 1, 2 and 4 threads, 5 reps, order shuffled per rep with
seed 3100+rep; in-session idle floor windows at start, after reps 2 and 4, end.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p15q_common as Q   # noqa: E402

SHAPES = [(112, 32), (56, 64), (28, 128), (14, 256), (7, 512)]
LAYERS = 8
THREADS = (1, 2, 4)
REPS = int(os.environ.get("P15Q_REPS", "5"))
MD = os.path.join(Q.JOB, "models_tmp")
OUT = os.path.join(Q.RES, "matchedwork.jsonl")


def mpath(hw, c):
    return os.path.join(MD, "mw_hw%d_c%d.onnx" % (hw, c))


def build():
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    os.makedirs(MD, exist_ok=True)
    rng = np.random.default_rng(1234)
    info = {}
    for hw, c in SHAPES:
        nodes, inits, prev = [], [], "x"
        for i in range(LAYERS):
            w = (rng.standard_normal((c, c, 3, 3)) * (2.0 / (9 * c)) ** 0.5).astype(np.float32)
            inits.append(numpy_helper.from_array(w, "w%d" % i))
            nodes.append(helper.make_node("Conv", [prev, "w%d" % i], ["c%d" % i],
                                          pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
            nodes.append(helper.make_node("Relu", ["c%d" % i], ["r%d" % i]))
            prev = "r%d" % i
        g = helper.make_graph(
            nodes, "mw_%d_%d" % (hw, c),
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c, hw, hw])],
            [helper.make_tensor_value_info(prev, TensorProto.FLOAT, [1, c, hw, hw])], inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, mpath(hw, c))
        info["hw%d_c%d" % (hw, c)] = dict(Q.model_record(mpath(hw, c)),
                                          gflop_per_inf=2 * 9 * hw * hw * c * c * LAYERS / 1e9,
                                          weight_mb=4 * 9 * c * c * LAYERS / 1e6,
                                          act_mb=4 * hw * hw * c / 1e6)
        print("built", hw, c, info["hw%d_c%d" % (hw, c)]["gflop_per_inf"], flush=True)
    return info


def main():
    info = build()
    Q.write_meta("meta.json", {"shapes": SHAPES, "layers": LAYERS, "threads": THREADS,
                               "reps": REPS, "weights_seed": 1234,
                               "order_seed_rule": "shuffled per rep with seed 3100+rep",
                               "models": info})
    Q.set_freq(2400000)
    pmic = Q.PmicSampler()
    pmic.start()
    n = bad = 0
    try:
        Q.idle_window(pmic, OUT, "start")
        for rep in range(1, REPS + 1):
            cells = Q.shuffled([(hw, c, th) for hw, c in SHAPES for th in THREADS], 3100 + rep)
            for pos, (hw, c, th) in enumerate(cells):
                Q.cooldown(Q.C.COOL_TO)
                rec = {"stage": "matchedwork", "hw": hw, "c": c, "threads": th,
                       "rep": rep, "pos": pos, "pre": Q.thermal()}
                try:
                    rec.update(Q.run_cell(mpath(hw, c), th, pmic=pmic))
                except Exception as exc:                      # noqa: BLE001
                    rec["error"] = str(exc)[:300]
                rec["post"] = Q.thermal()
                n += 1
                bad += "error" in rec
                Q.log(OUT, rec, keys=("stage", "hw", "c", "threads", "rep",
                                      "lat_median_ms", "P_mean_W", "error"))
            if rep in (2, 4):
                Q.idle_window(pmic, OUT, "after_rep%d" % rep)
        Q.idle_window(pmic, OUT, "end")
    finally:
        pmic.stop()
    print("cells=%d errors=%d" % (n, bad), flush=True)
    return 0 if bad <= 0.1 * n else 2


if __name__ == "__main__":
    sys.exit(main())
