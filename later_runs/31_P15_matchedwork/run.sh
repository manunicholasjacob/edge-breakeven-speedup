#!/bin/bash
# Job 31_P15_matchedwork (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=400            # the five built models take about 100 MB
EXTRA_CLEAN="$JOB/models_tmp"   # deleted by the trap on any exit
prep_results
guard
snap start
pin2400
say "matchedwork start"
"$PY" matchedwork.py
rc=$?
say "matchedwork.py rc=$rc"
[ "$rc" -eq 0 ] || exit "$rc"
"$PY" cell_summary.py "$R/matchedwork.jsonl" matchedwork hw,c > "$R/summary.txt" 2>&1 || say "WARN: summary failed (raw data kept)"
du -sh "$JOB/models_tmp" 2>/dev/null
JOB_OK=1
exit 0
