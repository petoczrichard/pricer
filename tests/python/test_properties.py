import math

import pytest
from hypothesis import given, settings, strategies as st

import pricer as p
from ..reference.high_precision import black76
from ..reference.analytical import forward_price
from .cases import bs, engine, market, option


@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("forward,strike,vol", [
    (100., 100., 1e-18), (100., 100.00000000001, 1e-12),
    (100., 99.999999, 1e-8), (100., 90., .2), (10., 100., .25),
    (100., 100.01, 9.99999e-5), (100., 100.01, 1e-4),
    (1e300, 1e-300, 55.), (1e-300, 1e300, 55.),
])
def test_black_reference(side, forward, strike, vol):
    expected = black76(side, forward, strike, vol)
    snapshot = p.MarketSnapshot(rate=0., forward=forward, volatility=vol)
    actual = engine.price(p.EuropeanOption(strike, 1., side), snapshot, p.Black76())
    assert actual.price == pytest.approx(expected, rel=2e-11, abs=0.)


def test_limits():
    tiny = p.MarketSnapshot(rate=0., forward=1e300, volatility=math.ulp(0.))
    result = engine.price(p.EuropeanOption(1e300, 1.), tiny, p.Black76())
    assert result.price == pytest.approx(1e300 * math.ulp(0.) / math.sqrt(2 * math.pi),
                                         rel=1e-14, abs=0.)
    normal = p.MarketSnapshot(rate=0., forward=-10., normal_volatility=2.)
    result = engine.price(p.EuropeanOption(-10., 1.), normal, p.Bachelier())
    assert result.price == pytest.approx(2 / math.sqrt(2 * math.pi), abs=1e-14)
    for method in (p.Analytical(), p.MonteCarlo()):
        expired = engine.price(p.EuropeanOption(105., 0., "put"), market, bs, method)
        assert expired.price == 5.
        fixed = p.MarketSnapshot(rate=0., forward=110., volatility=0.)
        assert engine.price(option, fixed, p.Black76(), method).price == 10.


@pytest.mark.parametrize("model", [bs, p.Black76(), p.Bachelier()])
@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("rate", [-.02, .07])
def test_scipy_payoff_integral(model, side, rate):
    normal = model == p.Bachelier()
    maturity = 1.75
    forward, strike = (-8., -3.) if normal else (105., 97.)
    snapshot = p.MarketSnapshot(rate=rate, spot=forward * math.exp(-rate * maturity),
                                forward=forward, volatility=.31, normal_volatility=15.)
    expected = forward_price(forward, strike, maturity, rate, 15. if normal else .31,
                             side, normal=normal)
    result = engine.price(p.EuropeanOption(strike, maturity, side), snapshot, model)
    assert result.price == pytest.approx(expected, abs=1e-10, rel=1e-12)


@settings(max_examples=100, deadline=None)
@given(spot=st.floats(1., 1000.), strike=st.floats(1., 1000.),
       maturity=st.floats(.001, 10.), rate=st.floats(-.1, .2),
       vol=st.floats(.001, 1.), scale=st.floats(.1, 10.))
def test_generated_parity_scaling_and_model_equivalence(spot, strike, maturity, rate, vol, scale):
    discount = math.exp(-rate * maturity)
    snapshot = p.MarketSnapshot(rate=rate, spot=spot, forward=spot / discount, volatility=vol)
    scaled = p.MarketSnapshot(rate=rate, spot=spot * scale, volatility=vol)
    for model in (bs, p.Black76()):
        call = engine.price(p.EuropeanOption(strike, maturity), snapshot, model).price
        put = engine.price(p.EuropeanOption(strike, maturity, "put"), snapshot, model).price
        assert call - put == pytest.approx(spot - strike * discount, abs=1e-10, rel=1e-12)
        scaled_call = engine.price(p.EuropeanOption(strike * scale, maturity), scaled, bs).price
        assert scaled_call == pytest.approx(scale * call, abs=1e-10, rel=1e-12)
