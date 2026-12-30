# European risk and pricing results — 30 December 2026

[Protocol 1](methodology.md) · [Full tables](run-1/tables.md) ·
[Raw samples](run-1/) · [Supplemental solver grid](run-1/off-midpoint.json)

## Release verification

The Windows x64 Release build passed 21 Catch2 cases and 117 Python
cases against an independently installed wheel. Both native and Python
examples ran. The four displayed gas hedge rows agreed within 0.000001 USD.
The Python hedge test also compared unrounded residuals with independent
high-precision values at a tolerance of 0.00000001 USD.

The 65-digit mpmath checks caught a reversed Bachelier put vanna.
The corrected implementation uses the same forward score for calls and
puts. Analytical and experimental first derivatives were checked with
absolute and relative tolerances of 1e-9, and adaptive Richardson derivatives
at 2e-5. Native tests include the Black-Scholes PDE, independent control
pilot replay, covariance merging and root budgets.

An editable installation intercepted imports even with PYTHONPATH set.
The stub generator now imports the built extension directly. For the archived
baseline we regenerated stubs in isolation. Measurements use python -S
and assert the actual loaded module locations. The final wheel's generated
stub matched the CMake output byte for byte. Its 36 exports and public
members of 28 classes were checked against the installed package.
This checks syntax and member coverage, not full static type inference.

Wheel SHA-256 for pricer-0.2.0-cp312-cp312-win_amd64.whl

`8dd01ce345d10bcfb869e0f4a2a1bbdda66322adaa86317f3e47ec63ddcf89c9`

## Pricing regression decision

Matched, same machine and toolchain. The baseline was a clean archive of
fb17d6f. The candidate was that commit plus local edits, including the
vanna and stub fixes. The normalized source hash from compare.py was
`3f6ff4599583d7c437ad5e47148237b39bf6f23e9f3371ccba6e0b62101fcc5d`.

| Price workload | 0.1 | 0.2 | Median paired change |
| --- | ---: | ---: | ---: |
| Scalar p99 | 500 ns | 500 ns | 0% |
| Million analytical rows | 64.24 ms | 64.10 ms | −0.68% |
| Million paths | 23.07 ms | 23.31 ms | +1.02% |

No sustained regression above 5%. Scalar p99 was noisy, with two pairs
over threshold and candidate p99 ranging from 500 to 700 ns. Timing
granularity limits sensitivity here. Keep the existing price path.
No samples were excluded. The earlier published 0.1 comparison used
different revisions and dependencies and is outside this matched series.

## Throughput and scaling

One million rows of price, delta, gamma and vega took 111 ms fused versus
413 ms across four single-column calls, a 3.72× speedup. Single-column
calls still compute shared analytical intermediates. This comparison
measures the public API, including allocation, validation and masks.

| Workers | Fused million rows per second | Pathwise million paths per second |
| ---: | ---: | ---: |
| 1 | 9.01 | 38.41 |
| 2 | 15.37 | 75.20 |
| 4 | 23.03 | 137.82 |
| 8 | 22.60 | 190.72 |

Four and eight workers had overlapping fused timings. Four is a reasonable
starting point for this batch size. Eight yielded the highest simulation
throughput. Scalar analytical risk p99 was 600 ns and scalar inversion p99
was 800 ns. Peak working set was 169.8 MiB for the complete study process,
including Python, data and imported libraries.

## Inversion and differentiation

The first SciPy grid favors bisection. The true 0.30 volatility is the
first midpoint of the 0.20 to 0.40 bracket. The shortest strike-60 call
also rounded 7.1e-15 below the engine's lower bound. All solvers rejected
it as specified. Keep that failure visible when comparing the original
grid. Strict bounds can reject independently rounded prices.

The follow-up used 80-digit mpmath prices at volatility 0.317. Timings
include every row, including fast failures.

| Algorithm | Solved out of 20 | Median evaluations | 100,000 quotes |
| --- | ---: | ---: | ---: |
| Safeguarded Newton | 20 | 7 | 63.01 ms |
| Bisection | 20 | 43 | 337.10 ms |
| Newton | 16 | 6 | 44.65 ms |
| Brent–Dekker | 20 | 9 | 83.83 ms |

Keep safeguarded Newton as default. It solved all cells in the second
grid with the shortest median time among methods achieving that coverage.
For strike 60 and maturity 0.05, it repriced exactly at 0.31678178,
about 0.000218 below the generating volatility. The conditioning flag
identified the unreliable recovery. The maximum absolute error on its
other 19 solutions was 1.26e-13.

On the one-year spot call, relative step 1e-4 gave gamma error 7.27e-11.
At 1e-8 the error grew to 0.00788. Adaptive delta and gamma errors were
7.50e-12 and 1.24e-9. Richardson did not improve either on this fixture.
The largest first-order dual derivative error was 7.11e-15. Keep the
analytical method as the reference for these smooth inputs.

## Monte Carlo uncertainty and efficiency

Thirty seeds per size, with 10,000, 100,000 and 1,000,000 paths.
Plain price RMSE fell from 0.133 to 0.0449 to 0.0139, consistent with
inverse square root convergence. At one million paths the empirical
standard deviation was 0.0141 versus mean estimated SE of 0.0147.
The nominal 95% intervals covered 29 of 30 prices. Thirty trials provide
only a coarse coverage estimate.

Combining antithetics with an independent pilot reduced price RMSE to
0.00289 and empirical variance by about 96% versus plain sampling.
Vega RMSE fell from 0.0700 to 0.0181. For delta alone, antithetics
without a pilot performed slightly better on this sample.

Common draws reduced central delta SD from 0.0108 to 0.000605, about
a 319-fold variance reduction. The independent method used two million
paths, while paired bumps reused a million draws. For gamma, likelihood
ratio RMSE was 0.000121 versus 0.000128 for paired bumps. Pathwise
delta and vega were more efficient than likelihood ratios in this case.
The full tables report MSE × seconds, bias and uncertainty. Different
methods return different sets of measures, and fixed bumps introduce
truncation bias. These are end-to-end comparisons on one contract.

## Reproduction on Windows

Windows 11 build 26300, i7-12650H, 16 logical processors, Visual Studio
2022 Build Tools, MSVC 19.44.35219.0, x64 Release /O2 /fp:precise,
OpenMP, CMake 3.31, Catch2 3.8.1 source cache, CPython 3.12.16,
nanobind 2.12.0, scikit-build-core 0.11.6, NumPy 2.5.5, SciPy 1.18.1,
mpmath 1.4.1 and psutil 7.2.2. Use an activated Conda environment
with those packages and the test dependencies. The measured build
used existing local copies of the build dependencies. PowerShell 7
was absent and MSBuild fell back to Windows PowerShell. No manual CPU
pinning, clock control or background-load isolation was applied.

Start from the repository root with fresh output directories. With no
local Catch2 cache, omit FETCHCONTENT_SOURCE_DIR_CATCH2 to fetch the
pinned source. Use a fresh results directory for each run.

```powershell
$nb = python -m nanobind --cmake_dir
$site = "$env:CONDA_PREFIX/Lib/site-packages"

git archive -o build/v01.zip fb17d6f
Expand-Archive -LiteralPath build/v01.zip -DestinationPath build/v01src
cmake -S build/v01src -B build/v01 `
    -G "Visual Studio 17 2022" -A x64 `
    -DPRICER_BUILD_PYTHON=ON `
    "-Dnanobind_DIR=$nb" `
    "-DPython_ROOT_DIR=$env:CONDA_PREFIX"
cmake --build build/v01 --config Release -j 4

cmake --preset release -B build/v02 `
    -DPRICER_BUILD_EXAMPLES=ON `
    -DPRICER_BUILD_TESTS=ON `
    "-DFETCHCONTENT_SOURCE_DIR_CATCH2=$PWD/build/dependencies/catch2-src" `
    "-Dnanobind_DIR=$nb"
cmake --build build/v02 --config Release -j 6
ctest --test-dir build/v02 -C Release --output-on-failure

$env:CMAKE_GENERATOR = "Visual Studio 17 2022"
python -m pip wheel . --no-build-isolation --no-deps -w build/release-wheels
python -m pip install --no-deps --no-index --target build/final02 `
    build/release-wheels/pricer-0.2.0-cp312-cp312-win_amd64.whl
$env:PYTHONPATH = "$PWD/build/final02;$site"
python -S tests/verify_wheel.py build/final02
python -S -m pytest -q -p no:cacheprovider tests/python
python -S examples/gas_hedge.py
& build/v02/Release/gas_hedge.exe

$env:PYTHONPATH = "$PWD/build/v02/python/Release;$site"
$run = "benchmarks/risk/repeat-1"
python -S benchmarks/risk/compare.py $run
python -S benchmarks/risk/study.py "$run/study.json"
python -S benchmarks/risk/off_midpoint.py "$run/off-midpoint.json"
python -S benchmarks/risk/summarize.py $run
```
