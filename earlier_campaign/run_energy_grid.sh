#!/bin/bash
# run_energy_grid.sh - full energy surface: model x threads x freq x reps (FP32),
# plus per-frequency idle power and thermal logging. Writes results to ~/energy/results.
MODELDIR=~/memwall; ENG=~/energy; RES=$ENG/results; mkdir -p $RES
cd "$MODELDIR" || exit 1
FREQS="1500 1800 2100 2400"
MODELS="shufflenet-v2-10 mobilenetv2-12 densenet-12 efficientnet-lite4-11 squeezenet1.1-7 resnet50-v1-7 resnet18-v1-7"
REPS=2

# thermal logger (temp + actual freq) to detect throttling
bash scripts/thermal_log.sh $RES/thermal_energy.csv 2 0 & TH=$!
trap "kill $TH 2>/dev/null; for c in 0 1 2 3; do echo performance | sudo tee /sys/devices/system/cpu/cpu\$c/cpufreq/scaling_governor >/dev/null; done" EXIT

# idle power per frequency (baseline for dynamic energy)
echo "freq,P_tot,P_cpu,P_dram,cur_freq_MHz" > $RES/energy_idle.csv
for f in $FREQS; do
  for c in 0 1 2 3; do echo userspace|sudo tee /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor>/dev/null; echo ${f}000|sudo tee /sys/devices/system/cpu/cpu$c/cpufreq/scaling_setspeed>/dev/null; done
  sleep 2
  PW=/tmp/idle_$$.log; python3 $ENG/power_sampler.py $PW & SP=$!; sleep 5; kill $SP 2>/dev/null; wait $SP 2>/dev/null
  cur=$(($(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)/1000))
  python3 - "$PW" "$f" "$cur" <<'PY' >> $RES/energy_idle.csv
import sys,statistics as st
pw,f,cur=sys.argv[1:4]; rows=[l.strip().split(",") for l in open(pw) if not l.startswith("epoch")]
rows=[r for r in rows if len(r)>=4][3:]  # skip first samples
print(f"{f},{st.mean(float(r[1]) for r in rows):.3f},{st.mean(float(r[2]) for r in rows):.3f},{st.mean(float(r[3]) for r in rows):.4f},{cur}")
PY
  rm -f $PW
  echo "idle $f MHz done"
done

# main grid
echo "rep,model,threads,freq,median_ms,throughput,P_tot,P_cpu,P_dram,E_tot_mJ,E_cpu_mJ,E_dram_mJ" > $RES/energy_grid.csv
for r in $(seq 1 $REPS); do
  for m in $MODELS; do
    for t in 1 2 3 4; do
      for f in $FREQS; do
        line=$(bash $ENG/run_energy.sh models/$m.onnx $t $f 12 grid 2>/dev/null | grep '^ENERGY,')
        echo "$r,${line#ENERGY,}" >> $RES/energy_grid.csv
      done
    done
    echo "rep$r $m done ($(date +%H:%M:%S))"
  done
done
kill $TH 2>/dev/null
for c in 0 1 2 3; do echo performance|sudo tee /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor>/dev/null; done
echo DONE > $RES/grid_done.flag
echo "### ENERGY GRID DONE ###"
tail -n +2 $RES/thermal_energy.csv | awk -F, 'NR==1{mn=mx=$2}{if($2<mn)mn=$2;if($2>mx)mx=$2} END{printf "temp %.1f-%.1f C ; throttle flags: ",mn,mx}'
tail -n +2 $RES/thermal_energy.csv | cut -d, -f4 | sort -u | tr '\n' ' '; echo
