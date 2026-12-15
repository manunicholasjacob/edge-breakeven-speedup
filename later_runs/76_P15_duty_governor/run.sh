#!/bin/bash
# Job 76_P15_duty_governor (see README.txt). Runner calls:
#   cd <jobdir> && timeout ${MAX_MIN}m bash run.sh > job.out 2>&1
# jobenv.sh (the P15 queue jobs' shared file, unchanged) sets the cleanup trap that
# restores scaling_min/max_freq, the governor and kernel knobs to their values at
# job start, and writes DONE only when JOB_OK=1 and the exit code is 0.
set -u
source "$(cd "$(dirname "$0")" && pwd)/jobenv.sh"
MIN_FREE_MB=400
export P15Q_BUDGET_S=$((172 * 60))     # duty_gov.py stops starting blocks after this
prep_results
guard
for g in ondemand schedutil performance; do
  grep -qw "$g" $CPUF/cpu0/cpufreq/scaling_available_governors || { say "governor $g not available"; exit 6; }
done
[ -r $CPUF/cpufreq/policy0/stats/time_in_state ] || say "WARN: no cpufreq stats; time_in_state fields will be empty"
snap start
pin2400
say "duty_gov start"
"$PY" duty_gov.py
rc=$?
say "duty_gov rc=$rc (0 ok, 2 some cell errors, 5 stopped at the time budget)"
snap after_measure
pin2400
"$PY" duty_summary.py > "$R/summary_stdout.txt" 2>&1
src=$?
[ -s "$R/summary.txt" ] || { say "summary failed rc=$src (raw data kept)"; exit 7; }
say "summary written rc=$src"
gzip -f "$R/raw.jsonl" 2>/dev/null
[ "$rc" -ge 124 ] && exit "$rc"
case "$rc" in
  0|2|5) JOB_OK=1; exit 0 ;;
  *) exit "$rc" ;;
esac
