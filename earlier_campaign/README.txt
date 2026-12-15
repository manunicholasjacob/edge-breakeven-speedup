July 2026 campaign on the same Raspberry Pi 5 (used in the thread-scaling section, in Table S2 of the supplement and in the last row of Table S1).
Files copied unchanged from edge-inference-research-portfolio/paper10-energy-optimal/data (renamed only):
  data/E0_jul_grid.csv     <- energy_grid.csv    (7 nets x 1-4 threads x 1500/1800/2100/2400 MHz x 2 reps)
  data/E0_jul_idle.csv     <- energy_idle.csv    (one 5 s idle window per clock)
  data/E0_jul_thermal.csv  <- thermal_energy.csv (temperature, actual clock, throttle flags)
Harness: run_energy_grid.sh, run_energy.sh (12 s sustained loop; energy = mean PMIC power x median latency), power_sampler.py.
Table S2 and the 1500 MHz check: python earlier_table.py
