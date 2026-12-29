"""Protocol v1. Run with the selected Release package on PYTHONPATH.

Compare warm end-to-end Python calls on the same Windows host, MSVC /fp:precise,
OpenMP, Python 3.12 and NumPy 2.6. Alternate baseline and candidate processes
for five rounds. Flag median slowdowns above 5% if consistent in all rounds.
Retain all samples. Report scalar p99 and median batch and simulation times
per round, then median and range across rounds. Exclude input setup and checks.
"""

import json
import platform
import sys
import time

import numpy as np
import pricer as p


def measure(fn, repetitions, check):
    for _ in range(3):
        check(fn())

    samples = []
    for _ in range(repetitions):
        start = time.perf_counter_ns()
        result = fn()
        samples.append(time.perf_counter_ns() - start)
        del result

    return samples


engine = p.PricingEngine(threads=1)
option = p.EuropeanOption(
    strike=100.0,
    maturity=1.0,
)
market = p.MarketSnapshot(
    rate=0.05,
    spot=100.0,
    volatility=0.2,
)
model = p.BlackScholes()
mc = p.MonteCarlo(
    paths=1_000_000,
    seed=42,
)

n = 1_000_000
batch = dict(
    model=model,
    strikes=np.linspace(60, 140, n),
    maturities=np.ones(n),
    spots=np.full(n, 100.0),
    rates=np.full(n, 0.05),
    volatilities=np.full(n, 0.2),
)

reference = 10.450583572185565


def check_batch(values):
    assert values.shape == (n,) and np.all(np.diff(values) <= 0)

    for i in [0, n // 2, n - 1]:
        expected = engine.price(
            p.EuropeanOption(
                strike=batch["strikes"][i],
                maturity=1.0,
            ),
            market,
            model,
        )
        assert abs(values[i] - expected.price) < 1e-10


def check_price(result):
    assert abs(result.price - reference) < 4 * (result.standard_error or 1e-10)


print(
    json.dumps(
        dict(
            source=sys.argv[1],
            protocol=1,
            host=platform.platform(),
            cpu=platform.processor(),
            python=platform.python_version(),
            numpy=np.__version__,
            compiler=p.compiler,
            fp=p.floating_point_options,
            openmp=p.has_openmp,
            threads=1,
            scalar_ns=measure(
                lambda: engine.price(
                    option,
                    market,
                    model,
                ),
                2000,
                check_price,
            ),
            batch_ns=measure(
                lambda: engine.price_batch(**batch),
                9,
                check_batch,
            ),
            mc_ns=measure(
                lambda: engine.price(
                    option,
                    market,
                    model,
                    mc,
                ),
                9,
                check_price,
            ),
        )
    )
)
