#!/bin/bash
# Job 36: copy of job 34 (same design, 16 sessions) run after a clean reboot on 4 Dec 2026, so P15 gets a second boot.
# Job 34_P15_floor_sessions (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=200
N=16
export P15Q_SESSIONS=$N
prep_results
{ echo "boot_time_local=$(uptime -s)"; echo "boot_time_utc=$(date -u -d "$(uptime -s)" +%FT%TZ)"; echo "boot_id=$(cat /proc/sys/kernel/random/boot_id)"; echo "uptime_s_at_start=$(cut -d" " -f1 /proc/uptime)"; echo "job_start_utc=$(date -u +%FT%TZ)"; } > "$R/boot_info.txt"
guard
snap start
pin2400
fails=0
for k in $(seq 1 $N); do
  snap "session$k"
  say "session $k start"
  "$PY" floor_session.py "$k"     # fresh process (and fresh PMIC sampler) per session
  rc=$?
  say "session $k rc=$rc"
  [ "$rc" -eq 0 ] || fails=$((fails + 1))
  [ "$rc" -ge 124 ] && exit "$rc"   # killed: stop here, no DONE
done
say "sessions=$N failed=$fails"
"$PY" floor_summary.py "$R/floor_sessions.jsonl" > "$R/summary.txt" 2>&1 || say "WARN: summary failed (raw data kept)"
[ "$fails" -le 2 ] || exit 2
JOB_OK=1
exit 0
