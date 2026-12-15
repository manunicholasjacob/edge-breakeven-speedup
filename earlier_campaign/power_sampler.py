#!/usr/bin/env python3
"""power_sampler.py - sample Pi 5 PMIC power at max rate until SIGTERM.
Writes CSV lines: epoch,total_W,cpu_W,dram_W,rest_W to the given output file.
total = sum of all output rails (V*I); cpu = VDD_CORE; dram = DDR_VDD2+DDR_VDDQ.
"""
import subprocess, re, sys, time, signal

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pwr.log"
run = {"go": True}
def stop(*a): run["go"] = False
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)

pat = re.compile(r"(\S+)_(A|V)\s+\w+\(\d+\)=([0-9.]+)")
def read():
    o = subprocess.run(["vcgencmd","pmic_read_adc"], capture_output=True, text=True).stdout
    cur = {}; vol = {}
    for ln in o.splitlines():
        m = pat.search(ln.strip())
        if m:
            (cur if m.group(2)=="A" else vol)[m.group(1)] = float(m.group(3))
    tot=cpu=dram=0.0
    for k in cur:
        if k in vol:
            p = cur[k]*vol[k]; tot += p
            if k == "VDD_CORE": cpu = p
            elif k.startswith("DDR"): dram += p
    return tot, cpu, dram

with open(OUT, "w") as f:
    f.write("epoch,total_W,cpu_W,dram_W,rest_W\n")
    while run["go"]:
        t = time.time()
        tot, cpu, dram = read()
        f.write(f"{t:.4f},{tot:.4f},{cpu:.4f},{dram:.4f},{tot-cpu-dram:.4f}\n")
        f.flush()
