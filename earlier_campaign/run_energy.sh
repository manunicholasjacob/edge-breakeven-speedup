#!/bin/bash
# run_energy.sh MODEL THREADS FREQ_MHz SECONDS TAG
# Measures steady-state power (total/cpu/dram) during a sustained inference loop
# and reports energy per inference = avg_power * median_latency.
# Emits: ENERGY,model,threads,freq,median_ms,throughput,P_tot,P_cpu,P_dram,E_tot_mJ,E_cpu_mJ,E_dram_mJ
MODELDIR=~/memwall; ENG=~/energy
M="$1"; T="${2:-4}"; F="${3:-2400}"; S="${4:-16}"; TAG="${5:-e}"
cd "$MODELDIR" || exit 1
for c in 0 1 2 3; do
  echo userspace | sudo tee /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor >/dev/null
  echo ${F}000 | sudo tee /sys/devices/system/cpu/cpu$c/cpufreq/scaling_setspeed >/dev/null
done
sleep 0.5
PW=/tmp/pwr_$$.log
python3 $ENG/power_sampler.py $PW & SP=$!
sleep 1.5
T0=$(date +%s.%N)
line=$(OMP_NUM_THREADS=$T python3 scripts/bench_infer.py --model "$M" --threads $T --seconds $S --warmup 8 --tag $TAG 2>/dev/null | grep '^CSV,')
T1=$(date +%s.%N)
kill $SP 2>/dev/null; wait $SP 2>/dev/null
med=$(echo "$line" | cut -d, -f8); thr=$(echo "$line" | cut -d, -f11)
python3 - "$PW" "$T0" "$T1" "$med" "$thr" "$(basename $M)" "$T" "$F" <<'PY'
import sys,statistics as st
pw,t0,t1,med,thr,model,threads,freq=sys.argv[1:9]
t0=float(t0); t1=float(t1); med=float(med)
rows=[]
for ln in open(pw):
    if ln.startswith("epoch"): continue
    p=ln.strip().split(",")
    if len(p)>=4: rows.append((float(p[0]),float(p[1]),float(p[2]),float(p[3])))
# steady window: skip first 2s (ramp) and last 0.3s
lo=t0+2.0; hi=t1-0.3
w=[r for r in rows if lo<=r[0]<=hi]
if len(w)<5: w=rows  # fallback
Ptot=st.mean(r[1] for r in w); Pcpu=st.mean(r[2] for r in w); Pdram=st.mean(r[3] for r in w)
lat=med/1000.0
Etot=Ptot*lat*1000; Ecpu=Pcpu*lat*1000; Edram=Pdram*lat*1000  # mJ
print(f"ENERGY,{model},{threads},{freq},{med:.3f},{thr},{Ptot:.3f},{Pcpu:.3f},{Pdram:.4f},{Etot:.2f},{Ecpu:.2f},{Edram:.3f}")
PY
rm -f "$PW"
