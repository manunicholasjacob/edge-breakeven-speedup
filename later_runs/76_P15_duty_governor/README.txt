76_P15_duty_governor  (P15, IEEE TSUSC; written and frozen before any data, 4 Dec 2026)

ANSWERS
- Mock methods review M4: regime 2 (governor idle) pairs pinned-2400 burst terms with a
  30 s governor idle floor and "was never measured end to end". Here the paper's
  duty-cycle protocol runs under the governor, one session, the same four networks and
  the same periods.
- M5: the two aliased cells (SqueezeNet, one-thread duty 0.6 and 0.3) are re-run with a
  sampler whose phase against the inference period is randomised, so they can be
  judged as ordinary cells. Also reports the per-cell repetition range, the count of
  repetitions where the model beats the null, and how many cells have bursts shorter
  than one sampling interval.
- Confounds table (section 5 of the review): every cell logs vcgencmd measure_clock arm
  and get_throttled (before and after), /proc/stat per-CPU busy over the window,
  /proc/loadavg at the window end, cpufreq time_in_state and transition count over the
  window, the clock at the start of every inference, and the clock and temperature at
  every PMIC sample.
- VOICE_18 M-P15-5 draft (a) says "We did not run the duty-cycle test under a governor".
  After this job that sentence is replaced by the result.

GOVERNOR CHOICE
Both ondemand and schedutil, interleaved in the same session. The paper's "governor
floor" (npFloorGov 1.74 W) is the pooled median of ondemand and schedutil idle windows
(E_idlegov.jsonl), so neither alone matches it. ondemand is the kernel default on this
board (CONFIG_CPU_FREQ_DEFAULT_GOV_ONDEMAND=y in the rpt-rpi-2712 config), i.e. what a
deployed Pi 5 runs; schedutil is what the reviewer named. Each governor runs over the
full 1500 to 2400 MHz range with default tunables (dumped to duty_gov.jsonl, stage
"tunables"). A pinned-2400 arm (performance, min = max = 2400 MHz) runs in the same
session, so the governor effect is a within-session difference.

PROTOCOL (reused, not reinvented)
- Code: ~/p15v2 harness, read-only, via p15q_common.py (as jobs 30 to 36). The duty loop
  is stage_duty3 (stages11.py) line for line: fresh ONNX Runtime session per cell
  (intra-op = threads, inter-op 1, ORT_ENABLE_ALL), 2 s saturated warm-up, then one
  inference per period for a 30 s window; the whole window's PMIC energy is integrated
  (pmic.PmicSampler.integrate, trapezoid, all rails); energy per inference = window
  energy / inferences. Cool-down to campaign.COOL_TO (52 C) before every cell.
- Networks: resnet18-v1-7, resnet50-v1-7, googlenet-12, squeezenet1.1-7 (stage_duty3's).
- Periods: fixed to the paper's, the median period_ms in E_duty3.jsonl per (network,
  one-thread duty 0.9 / 0.6 / 0.3), the same period for 1 and 4 threads (in ms):
  ResNet-18 145.548 218.323 436.645; ResNet-50 323.605 485.407 970.814;
  GoogLeNet 155.669 233.503 467.006; SqueezeNet 32.611 48.916 97.833.
  meta.json records the check against the file.
- Two additions, applied to every arm alike: (1) a 3 s unmeasured settle at the duty
  cadence between warm-up and window, so a governor enters the window in its
  duty-cycle steady state rather than straight from a saturated warm-up; (2) one sysfs
  read of scaling_cur_freq before each inference, outside the timed span.
- Sampler: the paper's PmicSampler with one change for all main cells: the sleep between
  reads is uniform on [0, 46 ms] instead of a fixed 23 ms, so the mean interval stays
  about 46 ms (about 21 Hz, as published) but the phase against any period is random.
  _read() and integrate() are the paper's. Positive control: the two formerly aliased
  cells are also run, pinned, with the paper's unmodified fixed-period sampler.
- Idle floors: per repetition, one 30 s idle window per arm (stage_duty3 idle protocol:
  cool-down, then 30 s), so each arm has an in-session floor.
- Saturated reference: per repetition, the four networks at 1 and 4 threads, pinned
  2400, bench.run_cell (the main sweep's 2 s warm-up + 6 s window), for a
  single-session prediction (review M5, "two sessions and two floors").
- Design: 3 repetitions. Each repetition is a seeded shuffle (seed 7600 + rep) of
  blocks: 12 duty blocks, one per (network, duty), each holding the 6 cells
  {pinned, ondemand, schedutil} x {1, 4} threads in seeded random order (so every
  4-vs-1 and governor-vs-pinned comparison is minutes apart); 2 control blocks; 4
  saturated blocks; 3 idle windows. Jitter RNG seed 7676. Inputs seeded per rep.
- Budget: duty_gov.py stops starting blocks after 172 min and writes an INCOMPLETE
  summary from what it has (repetition-major order, so partial runs keep whole reps).

PRE-REGISTERED ANALYSIS (duty_summary.py, run on the Pi at the end of run.sh)
1. Terms and formula are the paper's (fill_numbers_v2.py duty-cycle section):
   t1, t4, P1, P4 = 2400 MHz cell medians of E_threads.jsonl + E_threads3.jsonl;
   T = t1 / d1; pred = (P0 T + (P4 - P0) t4) / (P0 T + (P1 - P0) t1);
   measured ratio = median E/inf at 4 threads / median E/inf at 1 thread (3 reps);
   err = 100 (meas / pred - 1); null err = 100 (meas - 1); tables use absolute values.
   Self-check first: the script recomputes the paper's Table tab:duty from E_duty3.jsonl
   and must reproduce n / median / max / null = 10 / 2.3 / 12.9 / 8.6 (kept) and
   12 / 4.8 / 36.8 / 11.3 (all); a mismatch is printed in capitals.
2. Primary predictions. Pinned arm: P0 = this session's pinned idle floor (the paper's
   T3 method). Governor arms: regime 2 as published, P0 = median of E_idlegov
   ondemand + schedutil (1.74 W), pinned-2400 main-sweep burst terms.
   Secondary: pinned arm single-session (in-session floor and in-session saturated
   terms); governor arms with that governor's own in-session idle floor.
3. (a) Level, per governor: regime 2 "predicts the governed duty cycle" if the median
   absolute error over the 12 cells is at most 5.0% and below the null's median;
   otherwise it does not. Also reported: number of cells measured above prediction and
   the median signed error (review M4 expects bias upward: bursts start below 2400 MHz,
   and the clock may not reach 1500 MHz in short gaps).
   (b) Benefit, per governor: shift = measured ratio under the governor minus the
   measured pinned ratio of the same cell in this session; predicted shift = regime-2
   prediction minus the pinned primary prediction (negative in all 12 cells, about
   -0.01 to -0.03). Verdict: BENEFIT REALISED if at least 10 of 12 shifts are negative
   and the median shift is at most half the median predicted shift; BENEFIT NOT
   REALISED (regime 2 is an upper bound on the governor floor's benefit) if the median
   shift is >= 0 or fewer than 7 of 12 are negative; PARTIAL otherwise.
   (c) Saving: with the paper's terms regime 2 predicts no saving (ratio > 1) in all 12
   cells of these four networks; the count of measured ratios below 1 is reported.
   (d) Diagnostic only: the remainder power that would make the formula match each
   measured ratio (it also absorbs burst-side changes), median per governor.
4. Formerly aliased cells (SqueezeNet 0.6 and 0.3, pinned, jittered sampler):
   ORDINARY if no repetition at either thread count has window mean power below the
   in-session pinned floor AND |err| <= 12.9% (the paper's largest error over its ten
   kept cells). Reported with per-rep ratios, period / mean sampling interval and the
   interval CV, beside the fixed-sampler control (aliasing reproduced or not) and the
   paper's excluded values 0.674 and 0.790. If ORDINARY, these two cells can enter
   Table tab:duty as cells 11 and 12 measured in this session.
5. Reported, no verdict: per-cell repetition range of the ratio; repetitions where the
   model is closer than the null; pinned 4T bursts shorter than the mean sampling
   interval; per arm and thread count: per-CPU busy, loadavg, throttled flags,
   vcgencmd arm clock values, fraction of bursts starting below 2400 MHz, time at 1500
   and 2400 MHz, transitions, overruns, max temperature; burst latency under each
   governor relative to pinned; the pinned arm's ratios beside the paper's E_duty3.

OUTPUT
results/duty_gov.jsonl (every cell, idle window and saturated cell, with pre/post
thermal snapshots), results/raw.jsonl.gz (per-inference latency and start clock, PMIC
samples with clock), meta.json (versions, sha256 of models and harness inputs, the full
seeded plan, period check), snapshots.txt, summary.txt and summary.json.

EXPECTED RUNTIME about 150 min (216 duty cells x ~36 s, 12 control cells, 24 saturated
cells, 9 idle windows); MAX_MIN 195, internal stop at 172 min.

LIMITS
- One board, one boot, one evening; room temperature uncontrolled.
- The sampler (a vcgencmd fork every ~46 ms) runs throughout, as in E_idlegov; under a
  governor it adds load that can hold the clock up. This is the paper's own condition
  and applies to every arm.
- ONNX Runtime is /usr/bin/python3's 1.24.4 (the queue jobs' interpreter); the venv of
  the September duty3 run no longer exists, so the pinned arm, not E_duty3, is the
  reference for every within-session comparison.
- Board power only (PMIC rails); no external meter.
