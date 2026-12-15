#!/usr/bin/env python3
"""Job 32: resolution sweep rerun in the current harness (TC R3-M6, R2-4a).

The paper's resolution sweep (Fig. resolution, P15c/P15d files) comes from an
August campaign with a different harness (5 s windows, fixed order). This reruns
it with the revision harness: bench.run_cell (2 s warm-up, 6 s window), PMIC on,
cooldown to campaign.COOL_TO before each cell, 2400 MHz pinned, all 70 cells of
a pass in random order (seed 3200+pass), 3 passes, in-session idle floor windows
at the start and after every pass.

Models: the same five architectures, same files the campaigns used (symbolic
spatial dimensions). A model whose spatial dimensions turn out fixed is skipped
and logged, not forced.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p15q_common as Q   # noqa: E402

H = Q.HOME
MODELS = {
    "resnet18-v1-7": Q.C.MODELS["resnet18-v1-7"][0],
    "squeezenet1.1-7": Q.C.MODELS["squeezenet1.1-7"][0],
    "mobilenetv2-12": Q.C.MODELS["mobilenetv2-12"][0],
    "resnet50-v1-7": Q.C.MODELS["resnet50-v1-7"][0],
    "densenet-12": Q.C.MODELS["densenet-12"][0],
}
RESOLUTIONS = (32, 48, 64, 96, 128, 160, 224)
THREADS = (1, 4)
PASSES = int(os.environ.get("P15Q_PASSES", "3"))
OUT = os.path.join(Q.RES, "resolution.jsonl")


def symbolic(path):
    sess = Q.make_session(path, 1)
    shp = sess.get_inputs()[0].shape
    del sess
    return shp, (len(shp) == 4 and not isinstance(shp[2], int)
                 and not isinstance(shp[3], int))


def main():
    recs, usable = {}, []
    for m, p in MODELS.items():
        r = Q.model_record(p)
        if not r.get("missing"):
            try:
                shp, ok = symbolic(p)
            except Exception as exc:                          # noqa: BLE001
                shp, ok = str(exc)[:200], False
            r.update({"input_shape": str(shp), "symbolic_spatial": ok})
            if ok:
                usable.append(m)
        recs[m] = r
        print("model", m, r.get("symbolic_spatial"), r.get("input_shape"), flush=True)
    Q.write_meta("meta.json", {"models": recs, "usable": usable, "resolutions": RESOLUTIONS,
                               "threads": THREADS, "passes": PASSES,
                               "order_seed_rule": "all cells of a pass shuffled with seed 3200+pass"})
    if not usable:
        print("no usable model", flush=True)
        return 2
    Q.set_freq(2400000)
    pmic = Q.PmicSampler()
    pmic.start()
    n = bad = 0
    try:
        Q.idle_window(pmic, OUT, "start")
        for pss in range(1, PASSES + 1):
            cells = Q.shuffled([(m, r, th) for m in usable for r in RESOLUTIONS
                                for th in THREADS], 3200 + pss)
            for pos, (m, res, th) in enumerate(cells):
                Q.cooldown(Q.C.COOL_TO)
                rec = {"stage": "resolution", "model": m, "resolution": res,
                       "threads": th, "pass": pss, "pos": pos, "pre": Q.thermal()}
                try:
                    rec.update(Q.run_cell(MODELS[m], th, pmic=pmic, res=res))
                except Exception as exc:                      # noqa: BLE001
                    rec["error"] = str(exc)[:300]
                rec["post"] = Q.thermal()
                n += 1
                bad += "error" in rec
                Q.log(OUT, rec, keys=("stage", "model", "resolution", "threads", "pass",
                                      "lat_median_ms", "P_mean_W", "error"))
            Q.idle_window(pmic, OUT, "after_pass%d" % pss)
    finally:
        pmic.stop()
    print("cells=%d errors=%d" % (n, bad), flush=True)
    return 0 if bad <= 0.1 * n else 2


if __name__ == "__main__":
    sys.exit(main())
