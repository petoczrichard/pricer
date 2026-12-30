# European risk and inversion — protocol 1

Decide whether the 0.2 working tree materially slows 0.1 pricing and
which estimators are useful on a smooth vanilla. Keep raw samples,
including outliers. No cold-start measurements. Use the same Windows
i7-12650H host, CPython 3.12.16, NumPy 2.5.5, nanobind 2.12.0, x64
MSVC 19.44 Release /O2 /fp:precise and OpenMP throughout. No concurrent
builds or tests. Record library metadata and source hashes in the JSON.

## Pricing comparison

Build an archive of fb17d6f and the working tree separately. Use the
unchanged ../european/run.py workload in fresh processes. NumPy differs
from the older published series, so compare only within this run.
Alternate AB and BA for five pairs starting with AB. Use its three
checked warm-ups, 2,000 scalar calls, nine million-row analytical calls
and nine million-path seed-42 simulations per build per pair. Compare
per-round scalar p99 and median batch and simulation durations in ns.
Report median, range and paired percentage changes. Investigate median
slowdowns above 5%. Require all five pairs above 5% for a consistent
regression. Flag coarse timer resolution and load as limitations.

## New workloads

Use Black-Scholes calls at spot and strike 100, rate 0.05, one year,
volatility 0.2 except as specified. Time Python calls in nanoseconds
with perf_counter_ns. Exclude input generation, result destruction and
checks. Validate warm-up outputs. Use one worker except for scaling.

- Measure 2,000 scalar analytical risk and inversion calls after three
  warm-ups. For 1,000,000 evenly spaced strikes 60 to 140 measure fused
  price, delta, gamma and vega versus four separate calls, plus a
  million-path antithetic pathwise simulation. Use 1, 2, 4 and 8 threads.
  Run one warm-up and five samples per combination, rotating the order.
  Report median throughput, range, speedup and process peak working set.
- Invert a repeated grid of 100,000 quotes under each solver. Use
  maturities 0.05, 0.25, 1, 3 and strikes 60, 80, 100, 120, 140.
  Generate premiums independently using SciPy at volatility 0.3.
  Record convergence, evaluations, residual, conditioning and IV error
  on the underlying grid. Use the same batch sampling protocol.
- Sweep spot bumps from 1e-1 to 1e-16 relative. Compare delta and gamma
  to analytical values. Record unusable bumps. Include adaptive refinement,
  Richardson extrapolation and first-order dual derivatives.
- Use seeds 42 through 71 at 10,000, 100,000 and 1,000,000 paths. Compare
  plain, antithetic and independently fitted controls (4,096 extra paths),
  paired and independent central differences (relative step 0.01),
  likelihood ratio and pathwise sensitivities. Independent bumps use
  disjoint seeds and two full simulations. Warm each method once per size.
  Compare bias, RMSE, empirical standard deviation, mean estimated error,
  95% normal interval coverage and median elapsed time. Include pilot cost.
  Report variance ratios and RMSE times runtime through MSE × seconds.
  Inspect trends across sizes. These samples do not establish universal
  efficiency rankings or exact coverage.

Run the commands in results.md from the repository root. Keep the two
builds and benchmark inputs unchanged between paired runs. Save results
under a fresh run name on repetition.

## Protocol 1 supplement — off-midpoint IV grid

The original grid's 0.30 volatility happens to be the midpoint between
0.20 and 0.40, and SciPy rounded one quote below the engine's lower bound.
Retain that grid. Repeat just the solver comparison at 0.317 using mpmath
at 80 decimal digits with one final float conversion. Same 20 cells and
repeated 100,000 rows, one checked warm-up, five rotating timed samples.
Report throughput alongside success rates, bounds, conditioning and worst
absolute recovery errors for unflagged successes. No exclusions.
