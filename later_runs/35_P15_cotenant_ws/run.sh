#!/bin/bash
# Job 35_P15_cotenant_ws (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=200
EXTRA_CLEAN="$R/stress_tmp"     # stress-ng --temp-path, removed at exit
prep_results
guard
snap start
pin2400
say "cotenant_ws start"
"$PY" cotenant_ws.py
rc=$?
say "cotenant_ws.py rc=$rc"
[ "$rc" -eq 0 ] || exit "$rc"
"$PY" cotenant_summary.py "$R/cotenant_ws.jsonl" > "$R/summary.txt" 2>&1 || say "WARN: summary failed (raw data kept)"
JOB_OK=1
exit 0
