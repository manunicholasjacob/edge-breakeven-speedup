#!/bin/bash
# Job 33_P15_packing_vs_sync (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=300                  # the six built models take about 17 MB
EXTRA_CLEAN="$JOB/models_tmp"    # deleted by the trap on any exit
prep_results
guard
snap start
pin2400
# E4a protocol: perf runs as the user with paranoid -1 (restored by the trap)
sudo -n sysctl -w kernel.perf_event_paranoid=-1 >/dev/null || { say "cannot set perf_event_paranoid"; exit 5; }
say "packsync start"
"$PY" packsync.py
rc=$?
say "packsync.py rc=$rc"
[ "$rc" -eq 0 ] || exit "$rc"
"$PY" packsync_summary.py "$R/packsync.jsonl" > "$R/summary.txt" 2>&1 || say "WARN: summary failed (raw data kept)"
JOB_OK=1
exit 0
