import math

import numpy as np
import pytest

import pricer as p
from .cases import bs, engine, market


@pytest.mark.parametrize("model", [bs, p.Black76(), p.Bachelier()])
def test_parity_and_batch(model):
    forward = 100.0 * math.exp(0.05)
    snapshot = p.MarketSnapshot(
        rate=0.05,
        spot=100.0,
        forward=forward,
        volatility=0.2,
        normal_volatility=20.0,
    )
    strikes = np.linspace(50, 150, 101)

    def full(x):
        return np.full_like(strikes, x)

    inputs = dict(
        model=model,
        rates=full(0.05),
        maturities=full(1.0),
    )
    inputs.update(
        dict(spots=full(100.0))
        if model == bs
        else dict(forwards=full(forward))
    )
    inputs.update(
        dict(normal_volatilities=full(20.0))
        if model == p.Bachelier()
        else dict(volatilities=full(0.2))
    )

    order = np.random.default_rng(42).permutation(len(strikes))
    values = {}

    for side in ("call", "put"):
        prices = engine.price_batch(
            **inputs,
            strikes=strikes[order],
            option_type=side,
        )
        values[side] = prices[np.argsort(order)]

        scalar = [
            engine.price(
                p.EuropeanOption(
                    strike=k,
                    maturity=1.0,
                    option_type=side,
                ),
                snapshot,
                model,
            ).price
            for k in strikes
        ]
        np.testing.assert_allclose(
            values[side],
            scalar,
            atol=1e-12,
            rtol=1e-13,
        )

    assert np.all(np.diff(values["call"]) <= 0)
    assert np.all(np.diff(values["put"]) >= 0)

    np.testing.assert_allclose(
        values["call"] - values["put"],
        100.0 - strikes * math.exp(-0.05),
        atol=1e-12,
        rtol=1e-13,
    )


def test_million_rows():
    strikes = np.linspace(80.0, 120.0, 1001)
    expected = [
        engine.price(
            p.EuropeanOption(
                strike=k,
                maturity=1.0,
            ),
            market,
            bs,
        ).price
        for k in strikes
    ]

    indices = np.random.default_rng(42).integers(len(strikes), size=1_000_000)
    ones = np.ones(indices.size)
    parallel = p.PricingEngine(threads=4 if p.has_openmp else 1)

    inputs = dict(
        model=bs,
        strikes=strikes[indices],
        maturities=ones,
        spots=100 * ones,
        rates=0.05 * ones,
        volatilities=0.2 * ones,
    )

    actual = parallel.price_batch(**inputs)
    np.testing.assert_allclose(
        actual,
        np.array(expected)[indices],
        atol=1e-10,
        rtol=1e-12,
    )

    inputs["rates"][-1] = np.nan
    with pytest.raises(p.InputError, match="row 999999.*rate"):
        parallel.price_batch(**inputs)


def test_batch_contract():
    ones = np.ones(3)
    inputs = dict(
        model=bs,
        strikes=100 * ones,
        spots=100 * ones,
        rates=0.05 * ones,
        maturities=ones,
        volatilities=0.2 * ones,
    )

    with pytest.raises(p.Unsupported):
        engine.price_batch(
            **inputs,
            method=p.MonteCarlo(),
        )

    with pytest.raises(p.InputError, match="spots only"):
        engine.price_batch(
            **inputs,
            forwards=ones,
        )

    for bad in (ones.astype(np.float32), np.ones(6)[::2], ones[:, None]):
        with pytest.raises(TypeError):
            engine.price_batch(**dict(inputs, strikes=bad))

    with pytest.raises(p.InputError, match="equal lengths"):
        engine.price_batch(**dict(inputs, strikes=ones[:2]))
