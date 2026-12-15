#!/bin/bash
# Copy of job 34 with 8 sessions, released into the queue on 4 Dec (day2) / 5 Dec (day3) about 09:00 CST by ~/expq/deferred.sh
# Job 34_P15_floor_sessions (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=200
N=8
export P15Q_SESSIONS=$N
prep_results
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
