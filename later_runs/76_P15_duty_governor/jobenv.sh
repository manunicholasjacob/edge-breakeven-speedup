# Sourced by run.sh in every P15 queue job (30 to 35). Common setup: busy guard,
# results folder, clock pinning, per-job snapshots, and a cleanup trap that kills
# helper processes and restores the clock limits, governor and kernel knobs.
# Writes only inside the job folder (results/, DONE). The only state changed
# outside it is sysfs/sysctl (clock limits, governor, perf_event_paranoid,
# sched_schedstats), and the trap restores each to its value at job start.

JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$JOB" || exit 1
PY=/usr/bin/python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
R="$JOB/results"
CPUF=/sys/devices/system/cpu
JOB_OK=0
EXTRA_CLEAN=""

ts() { date -u +%FT%TZ; }
say() { echo "[$(ts)] $*"; }

LO0=$(cat $CPUF/cpu0/cpufreq/scaling_min_freq)
HI0=$(cat $CPUF/cpu0/cpufreq/scaling_max_freq)
GOV0=$(cat $CPUF/cpu0/cpufreq/scaling_governor)
HWMIN=$(cat $CPUF/cpu0/cpufreq/cpuinfo_min_freq)
PAR0=$(cat /proc/sys/kernel/perf_event_paranoid)
SCH0=$(cat /proc/sys/kernel/sched_schedstats 2>/dev/null || echo "")

snap() {  # label: one line per call, also appended to results/snapshots.txt
  local line
  line="[$(ts)] SNAP $1 $(vcgencmd measure_temp) $(vcgencmd get_throttled) $(vcgencmd measure_clock arm) gov=$(cat $CPUF/cpu0/cpufreq/scaling_governor) min=$(cat $CPUF/cpu0/cpufreq/scaling_min_freq) max=$(cat $CPUF/cpu0/cpufreq/scaling_max_freq) load=$(cut -d' ' -f1-3 /proc/loadavg) memavail_kB=$(awk '/MemAvailable/{print $2}' /proc/meminfo) disk_free_MB=$(df -Pm "$JOB" | awk 'NR==2{print $4}')"
  echo "$line"
  [ -d "$R" ] && echo "$line" >> "$R/snapshots.txt"
}

setcpu() {  # sysfs file, value (all four cores)
  local c
  for c in 0 1 2 3; do
    echo "$2" | sudo -n tee "$CPUF/cpu$c/cpufreq/$1" >/dev/null
  done
}

pin2400() {
  setcpu scaling_governor performance
  setcpu scaling_max_freq 2400000
  setcpu scaling_min_freq 2400000
  sleep 1
  say "pinned: gov=$(cat $CPUF/cpu0/cpufreq/scaling_governor) min=$(cat $CPUF/cpu0/cpufreq/scaling_min_freq) max=$(cat $CPUF/cpu0/cpufreq/scaling_max_freq) cur=$(cat $CPUF/cpu0/cpufreq/scaling_cur_freq)"
}

killtree() {
  local p=$1 c
  for c in $(pgrep -P "$p" 2>/dev/null); do killtree "$c"; done
  kill -TERM "$p" 2>/dev/null
}

cleanup() {
  local rc=$?
  trap - EXIT TERM INT HUP
  say "cleanup (rc=$rc)"
  local c
  for c in $(pgrep -P $$ 2>/dev/null); do killtree "$c"; done
  pkill -TERM -f -- "--temp-path $JOB" 2>/dev/null
  sleep 2
  pkill -KILL -f -- "--temp-path $JOB" 2>/dev/null
  # restore clock: widen first so every intermediate write is valid
  setcpu scaling_min_freq "$HWMIN"
  setcpu scaling_max_freq "$HI0"
  setcpu scaling_min_freq "$LO0"
  setcpu scaling_governor "$GOV0"
  if [ "$(cat /proc/sys/kernel/perf_event_paranoid)" != "$PAR0" ]; then
    sudo -n sysctl -w kernel.perf_event_paranoid="$PAR0" >/dev/null
  fi
  if [ -n "$SCH0" ] && [ "$(cat /proc/sys/kernel/sched_schedstats)" != "$SCH0" ]; then
    sudo -n sysctl -w kernel.sched_schedstats="$SCH0" >/dev/null
  fi
  local p
  for p in $EXTRA_CLEAN; do
    case "$p" in "$JOB"/*) rm -rf -- "$p" ;; esac
  done
  snap end
  if [ "$JOB_OK" = 1 ] && [ "$rc" -eq 0 ]; then
    date -u +%FT%TZ > "$JOB/DONE"
    say "DONE written"
  else
    say "job did not complete; DONE not written"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

heavy() {
  ps -eo pid,pcpu,args --no-headers | awk -v me=$$ \
    '$1 != me && $2 > 20 && ($0 ~ /python|perf |llama|stress-ng|onnx|torch/) {print}'
}

guard() {  # wait up to 10 min for other heavy jobs to clear, else refuse
  local i h
  for i in $(seq 1 20); do
    h=$(heavy)
    if [ -z "$h" ]; then return 0; fi
    say "busy, waiting: $h"
    sleep 30
  done
  say "REFUSING TO START: heavy processes still present"
  exit 3
}

prep_results() {  # keep any partial earlier attempt, start clean
  if [ -d "$R" ]; then mv "$R" "$JOB/results_prev_$(date -u +%Y%m%dT%H%M%SZ)"; fi
  mkdir -p "$R"
  local free
  free=$(df -Pm "$JOB" | awk 'NR==2{print $4}')
  if [ "${free:-0}" -lt "${MIN_FREE_MB:-300}" ]; then
    say "REFUSING: only ${free} MB free"
    exit 4
  fi
}
