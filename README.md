# The Break-Even Parallel Speedup

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21987261.svg)](https://doi.org/10.5281/zenodo.21987261)

**When does multithreading actually save energy on an edge CPU?**

Running inference on every core is the default on edge CPUs, on the reasoning that finishing sooner
saves energy. Whether it does turns on one comparison, and on an accounting choice that is usually
left implicit.

Energy per inference at *n* threads relative to one obeys

```
E_n / E_1  =  (P_n / P_1) / S_n
```

so threads save energy exactly when the parallel speedup `S_n` exceeds the power ratio `P_n/P_1`.
That is an identity, not a finding. What is empirical is how its two terms behave on real hardware,
and what is counted in `P`.

## Two campaigns, and a reversal

This repository holds **two** campaigns on the same Raspberry Pi 5. They reach opposite
conclusions, and the second corrects the first.

### `data/` and `code/`: the first campaign (superseded)

Six files, 831 PMIC-measured runs. It charged the board's static power to the inference, on the
stated grounds that the dynamic term was "under 2% of the signal", and concluded that eight
ImageNet-scale networks clear the break-even bar and save 5-24% energy at four threads.

**That justification was wrong.** The 2% figure came from the dataset's *minimum* cell. Measuring
the static floor at each clock instead of assuming it gives 1.72-2.00 W, so the dynamic term is
44-69% of the signal, not 2%.

### `data/v2/` and `code/v2/`: the second campaign (current)

Thirty-four files from a much larger campaign, and the basis of the current manuscript. It measures
the static floor at every operating point rather than assuming it, which yields *two* break-even
thresholds rather than one:

- **Charging the floor** (every watt the board draws counted against the inference): break-even is 1.82x, every
  ImageNet-scale network clears it, saving 12-27% of board energy.
- **Excluding it** (what a window model requires whenever the device has idle slack): each network's
  bar sits above its own speedup. At four threads **none of the eight clears**, and bootstrap
  intervals over ten repetitions per cell put the *entire* 95% interval above break-even for all
  eight.

In the main campaign the floor at which each network's decision would flip is 0.82-1.46 W, against a
measured floor of 1.88-2.03 W. A board left on its frequency governor idles lower, at 1.74 W. Against
that floor every network still uses more energy at four threads in the main sweep, by a smaller
amount, and in the later spin-wait campaign the comparison for GoogLeNet is unresolved.

**Mechanism.** Instructions retired per inference grow with thread count on a fixed graph.
Disabling the runtime's spin-waiting thread pool removes 94% of that growth in the main campaign
(88-95% across all nine networks in a later run) and makes four-thread inference slower. Level-2
refills still rise with spinning off. The available counters do not separate packing-buffer traffic
from pool synchronisation, so the measurements do not establish a single cause for the energy
increase.

## What is in `data/v2/`

Every repetition ships, including the ones the manuscript identifies as contaminated, and including
the stages whose results were negative or which refuted the hypothesis they were built to test.

| file | stage |
|---|---|
| `E_idle`, `E_idlegov`, `E_idleE`, `E_idleci` | static floor, at four clocks, two governors and in each measurement session |
| `E_threads`, `E_threads3`, `E_recheck15` | the 1-4 thread sweep at two clocks, plus re-measurements |
| `E_shuffle` | the same sweep in randomised cell order |
| `E_ci` | ten repetitions of every 1- and 4-thread cell, for bootstrap intervals |
| `E_perf`, `E_perf2`, `E_perfN`, `E_perfspin` | Arm PMU counters: whole-process (superseded), startup-subtracted, iteration-count regression, and with the spin-wait disabled |
| `E_spin`, `E_spinE`, `E_spinidle` | the runtime's spin-wait: latency, energy, and standing cost while idle |
| `E_ops`, `E_ops3` | per-operator profiles at three input resolutions |
| `E_gemm` | a dense BLAS GEMM |
| `E_llm` | llama.cpp decode (not used in the current manuscript) |
| `E_cotenant`, `E_cotenant2` | co-tenancy, with the second run correcting a window mismatch in the first |
| `E_sustained`, `E_sustained3`, `E_governor` | five-minute runs and governor interaction |
| `E_duty`, `E_duty2`, `E_duty3` | duty-cycled deployment; see the note below |
| `E_clockv` | delivered ARM clock and core voltage read from the firmware |
| `E_bimodal`, `E_isolate` | a slow-mode incidence run, and the sampler pinned off the workload's cores |
| `E_samplerate` | one cell at four sampler periods (23, 50, 100 and 200 ms), to check whether the sampler perturbs the power it reports |
| `E_floordrift` | forty back-to-back 30 s idle windows at 2.4 GHz: how far the static floor drifts within a session |
| `E_purecore2` | zero to four processes on a floating-point loop with no inference workload, at 1500 and 2400 MHz: a check of the summed PMIC rails, whose 1500 MHz result is why every 1500 MHz power quantity is withdrawn from the manuscript |

**A note on `E_duty2`.** That run holds the *duty cycle* constant rather than the period, which
means the two thread counts do not serve the same number of inferences and their energy-per-inference
ratio is not comparable. It is kept because it was run, and because the design error is instructive.
`E_duty3` is the corrected version: the period is fixed from the one-thread service time and used
for both arms.

## Later runs and the July campaign

The current manuscript also uses runs made after `data/v2/` was collected. Each folder under
`later_runs/` holds the job's README, scripts, console log (`job.out`) and `results/` (raw records,
`meta.json` with software versions and model hashes, `summary.txt`). Supplement Table S1 names
these files.

| folder | stage (Table S1 name) |
|---|---|
| `later_runs/E3_E4_nov/` | second runtime, PyTorch (`E3_torch_v2`, with `E3_idle_v2`); counters with spin-wait on and off on all nine networks (`E4_perfspin_all`); per-core residency (`E4_residency`) |
| `later_runs/30_P15_slowmode_nosampler/` | slow mode with the power sampler on and off (`slowmode`) |
| `later_runs/31_P15_matchedwork/` | matched-work synthetic stacks (`matchedwork`) |
| `later_runs/32_P15_resolution_rerun/` | resolution rerun (`resolution`); `fig_resolution_rerun.py` draws the resolution figure |
| `later_runs/33_P15_packing_vs_sync/` | packing against synchronisation (`packsync`) |
| `later_runs/34_P15_floor_sessions/`, `36_P15_floor_after_reboot/`, `37_P15_floor_after_reboot3/`, `52_P15_floor_day2/`, `53_P15_floor_day3/` | floor sessions over three days and three boots (`floor_sessions`) |
| `later_runs/35_P15_cotenant_ws/` | co-tenants with a working set (`cotenant_ws`) |
| `later_runs/76_P15_duty_governor/` | duty cycle under the ondemand and schedutil governors (`duty_gov`; `raw.jsonl.gz` holds the per-sample power and clock records) |

Jobs 36 and 37 rerun job 34's design after a reboot. Job 37's README and `run.sh` were not kept;
its `meta.json` records the same 16-session plan and harness file hashes as jobs 34 and 36.
In `later_runs/E3_E4_nov/`, `E3_torch.jsonl`, `E3_idle.jsonl` and `e3_pytorch.py` are a first
PyTorch run that is void (it did not bound PyTorch to the requested thread count; see the note at
the top of `E3_E4a_analysis.txt`). They are kept so that `analyze_E3_E4a.py` runs; only its E4a half
is valid, and `E3_torch_v2` replaces the E3 half. The acquisition scripts there import `e_common.py`,
which loads the harness modules (`campaign.py`, `bench.py`, `pmic.py`) from `~/p15v2` on the board.

`earlier_campaign/` holds the July 2026 campaign on the same board (supplement Table S2): the three
CSV files, the harness and `earlier_table.py`, which rebuilds the table.

## Reproducing

`code/v2/fill_numbers_v2.py` regenerates every number in the manuscript from `data/v2/` into a
single LaTeX macro file, so no figure or table is hand transcribed. `code/v2/figs_v2.py` regenerates
the figures. `code/v2/check_headlines.py` runs the generator and exits non-zero if any number quoted in
this README no longer follows from `data/v2/`; the `reproduce` workflow runs it on every push.
The acquisition harnesses are `campaign.py` and `stages2.py` through `stages11.py`;
`bench.py` and `pmic.py` are the shared benchmark core and power sampler.

## Platform

Raspberry Pi 5 (Broadcom BCM2712, quad-core Arm Cortex-A76, 2 GB LPDDR4X), 64-bit Raspberry Pi OS,
ONNX Runtime 1.24.3. Power is the sum of the on-board PMIC's monitored rails, read through
`vcgencmd pmic_read_adc` at about 21 Hz and integrated trapezoidally. That instrument is downstream
of the board's converters and runs on the machine under test; the manuscript's limitations section
says what follows from both.

## Citing

This artifact is archived on Zenodo. The concept DOI
[10.5281/zenodo.21987261](https://doi.org/10.5281/zenodo.21987261)
always resolves to the latest release, and `CITATION.cff` carries the full metadata,
which is what GitHub's "Cite this repository" button renders.

## License

MIT. See `LICENSE`.
