#!/usr/bin/env python3
"""Earlier (July 2026) campaign on the same Raspberry Pi 5: thread axis at 2400 MHz
and the per-thread power steps at each clock. Reads data/E0_jul_grid.csv and
data/E0_jul_idle.csv (copied unchanged, renamed, from the July campaign) and prints the
rows of Table tab:earlier plus the checks quoted in the text.
Ratios are formed within each repetition, then reduced by the median across
repetitions (two per cell), matching the main sweep's convention."""
import csv, os, statistics as st, collections
H = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(H, "data", "E0_jul_grid.csv"))))
idle = {int(r["freq"]): float(r["P_tot"]) for r in csv.DictReader(open(os.path.join(H, "data", "E0_jul_idle.csv")))}
cell = {(r["model"], int(r["rep"]), int(r["threads"]), int(r["freq"])): r for r in rows}
reps = sorted({int(r["rep"]) for r in rows}); models = sorted({r["model"] for r in rows})
NAME = {"densenet-12.onnx": "DenseNet-121", "efficientnet-lite4-11.onnx": "EfficientNet-Lite4",
        "mobilenetv2-12.onnx": "MobileNetV2", "resnet18-v1-7.onnx": "ResNet-18",
        "resnet50-v1-7.onnx": "ResNet-50", "shufflenet-v2-10.onnx": "ShuffleNet-v2",
        "squeezenet1.1-7.onnx": "SqueezeNet 1.1"}
ORDER = ["ResNet-18", "EfficientNet-Lite4", "SqueezeNet 1.1", "ShuffleNet-v2", "ResNet-50", "MobileNetV2", "DenseNet-121"]
F = 2400; P0 = idle[F]
out = {}; neg = collections.Counter(); negcells = collections.Counter()
for m in models:
    s4 = []; et = []; ed = []
    for r in reps:
        a, b = cell[(m, r, 1, F)], cell[(m, r, 4, F)]
        t1, t4 = float(a["median_ms"]), float(b["median_ms"]); p1, p4 = float(a["P_tot"]), float(b["P_tot"])
        s4.append(t1 / t4); et.append((p4 * t4) / (p1 * t1)); ed.append(((p4 - P0) * t4) / ((p1 - P0) * t1))
    step = {}
    for f in (1500, 1800, 2100, 2400):
        steps = []
        for r in reps:
            p = [float(cell[(m, r, t, f)]["P_tot"]) for t in (1, 2, 3, 4)]
            d = [p[i + 1] - p[i] for i in range(3)]; steps += d
            if min(d) < 0: negcells[f] += 1
        step[f] = min(steps)
        if step[f] < 0: neg[f] += 1
    out[NAME[m]] = (st.median(s4), st.median(et), st.median(ed), step[1500], step[1800])
print(f"floor at {F} MHz: {P0:.3f} W; idle floors: {idle}")
for n in ORDER:
    s, e, d, a, b = out[n]
    print(f"{n} & {s:.2f} & \\textbf{{{e:.2f}}} & {d:.2f} & ${a:+.2f}$ & ${b:+.2f}$ \\\\" if e < 1 else f"{n} & {s:.2f} & {e:.2f} & {d:.2f} & ${a:+.2f}$ & ${b:+.2f}$ \\\\")
dy = [out[n][2] for n in ORDER]; to = [out[n][1] for n in ORDER]
print(f"dyn range {100*(min(dy)-1):.0f} to {100*(max(dy)-1):.0f}%; total range {min(to):.2f} to {max(to):.2f}; all total<1: {all(x<1 for x in to)}")
print("networks with a negative smallest step, per clock:", dict(neg))
print("(network,rep) sweeps with a negative step, per clock:", dict(negcells))
