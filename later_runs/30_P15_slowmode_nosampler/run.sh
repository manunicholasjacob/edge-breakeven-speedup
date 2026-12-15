#!/bin/bash
# Job 30_P15_slowmode_nosampler (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=200
prep_results
guard
snap start
pin2400
# per-thread runqueue wait in /proc/<pid>/task/<tid>/schedstat needs schedstats on;
# restored by the trap
sudo -n sysctl -w kernel.sched_schedstats=1 >/dev/null || say "WARN: schedstats not enabled; wait times will read 0"
say "slowmode start"
"$PY" slowmode.py
rc=$?
say "slowmode.py rc=$rc"
[ "$rc" -eq 0 ] || exit "$rc"
"$PY" slowmode_summary.py "$R/slowmode.jsonl" > "$R/summary.txt" 2>&1 || say "WARN: summary failed (raw data kept)"
JOB_OK=1
exit 0
