#!/bin/bash
# Job 32_P15_resolution_rerun (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=200
prep_results
guard
snap start
pin2400
say "resolution rerun start"
"$PY" resrerun.py
rc=$?
say "resrerun.py rc=$rc"
[ "$rc" -eq 0 ] || exit "$rc"
"$PY" cell_summary.py "$R/resolution.jsonl" resolution model,resolution > "$R/summary.txt" 2>&1 || say "WARN: summary failed (raw data kept)"
JOB_OK=1
exit 0
