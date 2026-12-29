# European pricing benchmark, 2026-12-29

Protocol v1 in [run.py](run.py) compares commit `27637d1` with local changes.
Series A includes the numerical and structural changes. Series B also skips
the duplicate exponential for ordinary validated spots and handles subnormal
ATM deviation. Each series has a separate baseline. Files named
`v1-{series}-{round}-{before|after}.json` contain the raw nanosecond samples.
All correctness checks passed. No samples were excluded.

## Final comparison, series B

Five matched rounds on the same host, alternating which build ran first.
Values show the median and range across rounds. Positive changes mean slower.

| Warm Python call | Original | Updated | Change |
| --- | --- | --- | --- |
| Scalar p99, ns | 400 (400–600) | 500 (500–500) | +25%, inconclusive |
| Million-row batch, ms | 64.08 (63.53–65.25) | 65.97 (65.07–66.88) | +3.0% |
| Million-path simulation, ms | 23.57 (23.00–24.26) | 23.58 (23.52–24.15) | +0.06% |

Series A batch medians were 64.25 and 67.63 ms (+5.3%). After the validation
change the difference was below the 5% threshold. Scalar p99 changed by one
100 ns timer increment and varied in direction across rounds. System load
and clock frequency were uncontrolled. These runs cover one thread and
one Black-Scholes workload. Cold starts and parallel scaling were unmeasured.

## Reproduction

Use separate source and build directories for each variant and the same
benchmark script. The recorded environment was Windows 11, Intel family 6
model 154, MSVC 19.44 Release, OpenMP, /fp:precise, Python 3.12.5,
nanobind 3.1.0 and NumPy 2.6.0. With those packages on the Python path,
run the following from the updated source directory for each variant.
Set `$source` to its source path, `$build` to its absolute build path and
`$revision` to its label. Use a fresh shell for each environment.

```powershell
$nb = python -m nanobind --cmake_dir
cmake `
    -S $source `
    -B $build `
    -DPRICER_BUILD_PYTHON=ON `
    -DPRICER_BUILD_EXAMPLES=ON `
    "-Dnanobind_DIR=$nb"

cmake --build $build --config Release --parallel 6

$env:PYTHONPATH = "$build\python\Release;$env:PYTHONPATH"
python benchmarks/european/run.py $revision
```

The updated build also enabled `-DPRICER_BUILD_TESTS=ON`. Each process
prints one JSON record. Use the 1,980th sorted scalar sample and the
median of nine samples for each large workload.
