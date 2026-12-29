import math

import pytest
from hypothesis import given, settings, strategies as st

import pricer as p
from ..reference.high_precision import black76
from ..reference.analytical import forward_price
from .cases import bs, engine, market, option


@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize(
    "forward,strike,vol",
    [
        (100.0, 100.0, 1e-18),
        (100.0, 100.00000000001, 1e-12),
        (100.0, 99.999999, 1e-8),
        (100.0, 90.0, 0.2),
        (10.0, 100.0, 0.25),
        (100.0, 100.01, 9.99999e-5),
        (100.0, 100.01, 1e-4),
        (1e300, 1e-300, 55.0),
        (1e-300, 1e300, 55.0),
    ],
)
def test_black_reference(side, forward, strike, vol):
    expected = black76(side, forward, strike, vol)

    snapshot = p.MarketSnapshot(
        rate=0.0,
        forward=forward,
        volatility=vol,
    )
    actual = engine.price(
        p.EuropeanOption(
            strike=strike,
            maturity=1.0,
            option_type=side,
        ),
        snapshot,
        p.Black76(),
    )

    assert actual.price == pytest.approx(
        expected,
        rel=2e-11,
        abs=0.0,
    )


def test_limits():
    tiny = p.MarketSnapshot(
        rate=0.0,
        forward=1e300,
        volatility=math.ulp(0.0),
    )

    result = engine.price(
        p.EuropeanOption(
            strike=1e300,
            maturity=1.0,
        ),
        tiny,
        p.Black76(),
    )
    assert result.price == pytest.approx(
        1e300 * math.ulp(0.0) / math.sqrt(2 * math.pi),
        rel=1e-14,
        abs=0.0,
    )

    normal = p.MarketSnapshot(
        rate=0.0,
        forward=-10.0,
        normal_volatility=2.0,
    )

    result = engine.price(
        p.EuropeanOption(
            strike=-10.0,
            maturity=1.0,
        ),
        normal,
        p.Bachelier(),
    )
    assert result.price == pytest.approx(2 / math.sqrt(2 * math.pi), abs=1e-14)

    for method in (p.Analytical(), p.MonteCarlo()):
        expired = engine.price(
            p.EuropeanOption(
                strike=105.0,
                maturity=0.0,
                option_type="put",
            ),
            market,
            bs,
            method,
        )
        assert expired.price == 5.0

        fixed = p.MarketSnapshot(
            rate=0.0,
            forward=110.0,
            volatility=0.0,
        )

        assert (
            engine.price(
                option,
                fixed,
                p.Black76(),
                method,
            ).price
            == 10.0
        )


@pytest.mark.parametrize("model", [bs, p.Black76(), p.Bachelier()])
@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("rate", [-0.02, 0.07])
def test_scipy_payoff_integral(model, side, rate):
    normal = model == p.Bachelier()
    maturity = 1.75
    forward, strike = (-8.0, -3.0) if normal else (105.0, 97.0)
    snapshot = p.MarketSnapshot(
        rate=rate,
        spot=forward * math.exp(-rate * maturity),
        forward=forward,
        volatility=0.31,
        normal_volatility=15.0,
    )

    expected = forward_price(
        forward,
        strike,
        maturity,
        rate,
        15.0 if normal else 0.31,
        side,
        normal=normal,
    )

    result = engine.price(
        p.EuropeanOption(
            strike=strike,
            maturity=maturity,
            option_type=side,
        ),
        snapshot,
        model,
    )

    assert result.price == pytest.approx(
        expected,
        abs=1e-10,
        rel=1e-12,
    )


@settings(
    max_examples=100,
    deadline=None,
)
@given(
    spot=st.floats(1.0, 1000.0),
    strike=st.floats(1.0, 1000.0),
    maturity=st.floats(0.001, 10.0),
    rate=st.floats(-0.1, 0.2),
    vol=st.floats(0.001, 1.0),
    scale=st.floats(0.1, 10.0),
)
def test_generated_parity_scaling_and_model_equivalence(
    spot,
    strike,
    maturity,
    rate,
    vol,
    scale,
):
    discount = math.exp(-rate * maturity)
    snapshot = p.MarketSnapshot(
        rate=rate,
        spot=spot,
        forward=spot / discount,
        volatility=vol,
    )
    scaled = p.MarketSnapshot(
        rate=rate,
        spot=spot * scale,
        volatility=vol,
    )

    for model in (bs, p.Black76()):
        call = engine.price(
            p.EuropeanOption(
                strike=strike,
                maturity=maturity,
            ),
            snapshot,
            model,
        ).price
        put = engine.price(
            p.EuropeanOption(
                strike=strike,
                maturity=maturity,
                option_type="put",
            ),
            snapshot,
            model,
        ).price

        assert call - put == pytest.approx(
            spot - strike * discount,
            abs=1e-10,
            rel=1e-12,
        )

        scaled_call = engine.price(
            p.EuropeanOption(
                strike=strike * scale,
                maturity=maturity,
            ),
            scaled,
            bs,
        ).price
        assert scaled_call == pytest.approx(
            scale * call,
            abs=1e-10,
            rel=1e-12,
        )
