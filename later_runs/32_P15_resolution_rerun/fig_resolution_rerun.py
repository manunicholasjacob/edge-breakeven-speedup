#!/usr/bin/env python3
"""Fig. resolution redrawn from the December rerun (Pi job 32_P15_resolution_rerun).

STAGED, not used by main.tex: the swap needs the provenance sentences voiced first
(staged VOICE item "resolution sweep rerun"). Same panels and styling as fig_resolution()
in figs_v2.py, but the dynamic ratio uses the idle floor measured in the same session
(median of the run's idle windows) instead of the main campaign's floor.

usage: python fig_resolution_rerun.py <resolution.jsonl> <out_dir>
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "font.family": "serif", "figure.dpi": 300,
                     "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})
MARKS = ["o", "s", "^", "v", "D", "P", "X", "*"]
INK, MUT = "#1a1a1a", "#718096"
SHORT = {"resnet18-v1-7": "ResNet-18", "resnet50-v1-7": "ResNet-50",
         "mobilenetv2-12": "MobileNetV2", "densenet-12": "DenseNet-121",
         "squeezenet1.1-7": "SqueezeNet"}


def main(src, out):
    recs = [json.loads(l) for l in open(src) if l.strip()]
    pr = st.median([r["P_mean_W"] for r in recs if r.get("stage") == "idle"])
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in recs:
        if r.get("stage") == "resolution":
            by[r["model"]][r["resolution"]][r["threads"]].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    rows = []
    for i, m in enumerate(sorted(by)):
        xs, s4, e4, ed = [], [], [], []
        for res in sorted(by[m]):
            d = by[m][res]
            t1 = st.median([r["lat_median_ms"] for r in d[1]])
            t4 = st.median([r["lat_median_ms"] for r in d[4]])
            p1 = st.median([r["P_mean_W"] for r in d[1]])
            p4 = st.median([r["P_mean_W"] for r in d[4]])
            s = t1 / t4
            xs.append(res)
            s4.append(s)
            e4.append((p4 / p1) / s)
            ed.append(((p4 - pr) / (p1 - pr)) / s)
            rows.append((m, res, s, e4[-1], ed[-1]))
        c = axes[0].plot(xs, s4, marker=MARKS[i % len(MARKS)], ms=4, lw=1.0,
                         label=SHORT.get(m, m))[0].get_color()
        axes[1].plot(xs, e4, marker=MARKS[i % len(MARKS)], ms=4, lw=1.0, color=c)
        axes[1].plot(xs, ed, marker="s", ms=2.5, lw=0.8, ls="--", color=c, alpha=0.7)
    axes[0].set_xlabel("input resolution (pixels)")
    axes[0].set_ylabel("four-thread speedup $S_4$")
    axes[0].set_title("(a) four-thread speedup", fontsize=10)
    axes[0].legend(fontsize=7.5, framealpha=0.9)
    axes[0].axhline(1.0, color=MUT, lw=0.7, ls=":")
    axes[1].axhline(1.0, color=INK, lw=1.0, ls="--")
    axes[1].set_xlabel("input resolution (pixels)")
    axes[1].set_ylabel("$E_4/E_1$")
    axes[1].set_title("(b) energy ratio at four threads", fontsize=10)
    axes[1].plot([], [], color=MUT, marker="o", ms=3, lw=1.0, label="total energy")
    axes[1].plot([], [], color=MUT, marker="s", ms=2.5, lw=0.8, ls="--", label="dynamic energy")
    axes[1].legend(fontsize=7.5, framealpha=0.9)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "v2_resolution_rerun.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "v2_resolution_rerun.png"), bbox_inches="tight", dpi=150)
    with open(os.path.join(out, "resolution_rerun_values.txt"), "w") as f:
        f.write(f"in-session idle floor median {pr:.4f} W\nmodel res S4 Etot4/E1 Edyn4/E1\n")
        for m, res, s, et, edd in rows:
            f.write(f"{m} {res} {s:.3f} {et:.3f} {edd:.3f}\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
