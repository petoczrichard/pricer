import math

import numpy as np
import pytest

import pricer as p
from .cases import bs, engine, market, option


@pytest.mark.parametrize(
    "observations", [2, 3, 4095, 4096, 4097, 1048575, 1048576, 1048577]
)
@pytest.mark.parametrize("paired", [True, False])
def test_replay(observations, paired):
    paths = observations * (2 if paired else 1)

    def run(threads):
        method = p.MonteCarlo(
            paths=paths,
            seed=123,
            antithetic=paired,
            threads=threads,
        )
        result = engine.price(
            option,
            market,
            bs,
            method,
        )
        return result.price, result.standard_error

    expected = run(1)
    assert all(map(math.isfinite, expected))

    for threads in [2, 4] if p.has_openmp else [1]:
        assert run(threads) == expected


def test_simulation():
    result = engine.price(
        option,
        market,
        bs,
        p.MonteCarlo(paths=1_000_000),
    )

    assert abs(result.price - 10.4505835722) < 4 * result.standard_error

    if p.has_openmp:
        parallel = p.PricingEngine(threads=4).price(
            option,
            market,
            bs,
            p.MonteCarlo(paths=1_000_000),
        )
        assert (result.price, result.standard_error) == (
            parallel.price,
            parallel.standard_error,
        )

    for paths in [0, 1, 2, 5]:
        with pytest.raises(p.InputError):
            engine.price(
                option,
                market,
                bs,
                p.MonteCarlo(
                    paths=paths,
                    antithetic=True,
                ),
            )


def test_convergence_across_seeds():
    reference = engine.price(
        option,
        market,
        bs,
    ).price

    def errors(paths):
        results = [
            engine.price(
                option,
                market,
                bs,
                p.MonteCarlo(
                    paths=paths,
                    seed=seed,
                ),
            )
            for seed in range(16)
        ]

        return (
            np.mean([(r.price - reference) ** 2 for r in results]),
            np.mean([r.standard_error for r in results]),
        )

    short_mse, short_se = errors(4096)
    long_mse, long_se = errors(65536)

    assert long_mse < short_mse
    assert long_se / short_se == pytest.approx(0.25, rel=0.05)
