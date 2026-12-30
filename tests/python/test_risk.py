from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import pricer as p
from tests.reference.risk import reference
from .cases import bs, engine, market, option


def parameters(kind, x, vol, rate):
    if kind == "spot":
        return bs, p.MarketSnapshot(
            rate=rate,
            spot=x,
            volatility=vol,
        )
    if kind == "normal":
        return p.Bachelier(), p.MarketSnapshot(
            rate=rate,
            forward=x,
            normal_volatility=vol,
        )
    return p.Black76(), p.MarketSnapshot(
        rate=rate,
        forward=x,
        volatility=vol,
    )


@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("kind,x,strike,vol", [
    ("spot", 100.0, 100.0, 0.2),
    ("forward", 4.0, 4.0, 0.4),
    ("forward", 120.0, 108.0, 0.25),
    ("normal", -8.0, -5.0, 6.0),
    ("normal", 0.0, 0.0, 2.0),
])
def test_independent_derivatives(side, kind, x, strike, vol):
    rate = -0.013
    model, snapshot = parameters(kind, x, vol, rate)
    contract = p.EuropeanOption(
        strike=strike,
        maturity=1.25,
        option_type=side,
    )
    expected = reference(
        model=kind,
        side=side,
        underlying=x,
        strike=strike,
        time=1.25,
        rate=rate,
        vol=vol,
    )

    for method in (
        p.Analytical(),
        p.ExperimentalAD(),
        p.FiniteDifference(
            adaptive=True,
            scheme=p.DifferenceScheme.richardson,
        ),
    ):
        result = engine.greeks(
            instrument=contract,
            market=snapshot,
            model=model,
            method=method,
        )
        tolerance = 2e-5 if isinstance(method, p.FiniteDifference) else 1e-9
        for name, value in expected.items():
            if isinstance(method, p.ExperimentalAD) and name in ("gamma", "vanna", "volga"):
                assert getattr(result, name) is None
                continue
            assert getattr(result, name) == pytest.approx(
                value,
                abs=tolerance,
                rel=tolerance,
            ), (name, method)


def test_dated_expiry_and_volatility_boundary():
    snapshot = p.MarketSnapshot(
        rate=0.0,
        forward=4.0,
        volatility=0.0,
        as_of=date(year=2026, month=1, day=1),
    )
    expired = engine.greeks(
        instrument=p.EuropeanOption(
            strike=4.0,
            maturity=snapshot.as_of,
        ),
        market=snapshot,
        model=p.Black76(),
    )
    assert expired.price == expired.vega == expired.rho == 0
    assert expired.delta is expired.gamma is expired.theta is None

    right = engine.greeks(
        instrument=p.EuropeanOption(
            strike=4.0,
            maturity=date(year=2027, month=1, day=1),
        ),
        market=snapshot,
        model=p.Black76(),
        method=p.FiniteDifference(),
    )
    assert right.right_hand_vega
    assert right.vega == pytest.approx(4 / np.sqrt(2 * np.pi))
    assert right.difference(p.Measure.vega).stencil == p.Stencil.forward

    with pytest.raises(p.InputError, match="representable"):
        engine.greeks(
            instrument=option,
            market=market,
            model=bs,
            method=p.FiniteDifference(
                relative_step=1e-18,
                absolute_step=0,
            ),
        )


@pytest.mark.parametrize("solver", list(p.SolverMethod))
@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("kind,x,k,vol", [
    ("spot", 98, 100, 0.31),
    ("forward", 100, 98, 0.31),
    ("normal", -1, -2, 5.0),
])
def test_independent_inversion(solver, side, kind, x, k, vol):
    model, snapshot = parameters(kind, x, None, 0.02)
    target = reference(
        model=kind,
        side=side,
        underlying=x,
        strike=k,
        time=0.75,
        rate=0.02,
        vol=vol,
    )["price"]
    result = engine.implied_volatility(
        instrument=p.EuropeanOption(
            strike=k,
            maturity=0.75,
            option_type=side,
        ),
        market=snapshot,
        model=model,
        target_price=target,
        solver=p.SolverSettings(
            initial_guess=vol * 0.8,
            method=solver,
        ),
    )
    assert result.converged
    assert result.volatility == pytest.approx(vol, abs=1e-9)
    assert abs(result.residual) < 1e-9
    assert result.function_evaluations >= result.iterations
    assert (result.bracket_width is None) == (solver == p.SolverMethod.newton)


@given(
    strike=st.floats(min_value=95, max_value=105),
    sigma=st.floats(min_value=0.12, max_value=1.2),
)
@settings(max_examples=80, deadline=None)
def test_iv_roundtrip(strike, sigma):
    contract = p.EuropeanOption(
        strike=strike,
        maturity=1.0,
    )
    _, snapshot = parameters("spot", 100, sigma, 0.05)
    premium = engine.price(contract, snapshot, bs).price
    result = engine.implied_volatility(
        instrument=contract,
        market=market,
        model=bs,
        target_price=premium,
    )
    assert result.volatility == pytest.approx(sigma, abs=1e-8)


def test_batch_status_masks_and_array_lifetime():
    inputs = dict(
        strikes=np.full(6, 100.0),
        maturities=np.array([1., 1., 1., 1., 0., 1.]),
        spots=np.full(6, 100.0),
        rates=np.full(6, 0.05),
        model=bs,
    )
    result = engine.implied_volatility_batch(
        **inputs,
        target_prices=np.array([0., 100., 110., 10.450583572185565, 0., 6.]),
    )
    assert [row.status for row in result] == [
        p.SolverStatus.below_bound,
        p.SolverStatus.no_finite_root,
        p.SolverStatus.above_bound,
        p.SolverStatus.converged,
        p.SolverStatus.unidentifiable,
        p.SolverStatus.converged,
    ]
    assert len(result) == 6
    roots = result.volatilities
    valid = result.converged
    del result
    assert roots[3] == pytest.approx(0.2)
    np.testing.assert_array_equal(np.isfinite(roots), valid)

    risk = engine.greeks_batch(
        **inputs,
        volatilities=np.full(6, 0.2),
        requested=[
            p.Measure.delta,
            p.Measure.vanna,
            p.Measure.volga,
        ],
    )
    assert risk.gamma is None
    assert risk.available(p.Measure.gamma) is None
    assert not risk.available(p.Measure.delta)[4]
    expected = engine.greeks(option, market, bs)
    assert risk.vanna[0] == pytest.approx(expected.vanna)
    assert risk.volga[0] == pytest.approx(expected.volga)
    with pytest.raises(p.InputError, match="equal lengths"):
        engine.implied_volatility_batch(**inputs, target_prices=np.ones(5))
    with pytest.raises(p.InputError, match="row 2"):
        engine.implied_volatility_batch(
            **inputs,
            target_prices=np.array([1., 1., np.nan, 1., 1., 1.]),
        )


@pytest.mark.parametrize("kind,x,vol", [
    ("spot", 100, 0.2),
    ("forward", 100, 0.2),
    ("normal", 100, 20.0),
])
@pytest.mark.parametrize("method", [p.Pathwise, p.LikelihoodRatio, p.PairedBump])
def test_mc_uncertainty(kind, x, vol, method):
    model, snapshot = parameters(kind, x, vol, 0.0)
    simulation = p.MonteCarlo(
        paths=1_000_000,
        seed=42,
        antithetic=True,
    )
    kwargs = dict(simulation=simulation)
    expected = engine.greeks(option, snapshot, model)
    if method == p.PairedBump:
        kwargs["bumps"] = p.FiniteDifference(relative_step=0.01)
        expected = engine.greeks(option, snapshot, model, kwargs["bumps"])

    estimate = engine.greeks(option, snapshot, model, method(**kwargs))
    assert estimate.observations == 500_000
    for name in ("price", "delta", "gamma", "vega"):
        if name == "gamma" and method == p.Pathwise:
            continue
        error = abs(getattr(estimate, name) - getattr(expected, name))
        assert error <= 4 * getattr(estimate.standard_errors, name) + 1e-8


def test_recoverable_failures():
    for solver, status in (
        (p.SolverSettings(max_evaluations=1), p.SolverStatus.evaluation_limit),
        (p.SolverSettings(max_volatility=0.01), p.SolverStatus.bracket_exhausted),
    ):
        result = engine.implied_volatility(
            instrument=option,
            market=market,
            model=bs,
            target_price=15.0,
            solver=solver,
        )
        assert result.status == status
        assert result.volatility is None

    with pytest.raises(p.Unsupported):
        engine.greeks(
            instrument=option,
            market=market,
            model=bs,
            method=p.Pathwise(),
            requested=[p.Measure.gamma],
        )
    with pytest.raises(p.InputError, match="pilot"):
        engine.price(
            instrument=option,
            market=market,
            model=bs,
            method=p.MonteCarlo(
                antithetic=True,
                control_pilot_paths=3,
            ),
        )


def test_low_vega_warning_survives_exact_repricing():
    # 80-digit Black-Scholes reference rounded to the nearest float.
    result = engine.implied_volatility(
        instrument=p.EuropeanOption(
            strike=60.0,
            maturity=0.05,
        ),
        market=market,
        model=bs,
        target_price=40.149812656152555,
    )
    assert result.poorly_conditioned
    assert result.converged
    assert abs(result.residual) <= 1e-12


def test_exact_bounds_and_nonunique_expiry():
    snapshot = p.MarketSnapshot(
        rate=0.0,
        forward=100,
    )
    for time, premium, status in (
        (1.0, 0.0, p.SolverStatus.zero_volatility),
        (0.0, 0.0, p.SolverStatus.unidentifiable),
        (0.0, 0.1, p.SolverStatus.above_bound),
    ):
        result = engine.implied_volatility(
            instrument=p.EuropeanOption(
                strike=100,
                maturity=time,
            ),
            market=snapshot,
            model=p.Black76(),
            target_price=premium,
        )
        assert result.status == status
        assert result.iterations == 0
        assert result.volatility == (0.0 if time else None)


@pytest.mark.parametrize("kind", ["spot", "normal", "forward"])
def test_batch_risk_and_iv_replay(kind):
    parallel = p.PricingEngine(threads=4 if p.has_openmp else 1)
    n = 8_201
    x, sigma = (-8.0, 6.0) if kind == "normal" else (100.0, 0.2)
    model, _ = parameters(kind, x, sigma, 0.01)
    common = dict(
        model=model,
        strikes=np.linspace(x - 2, x + 2, n),
        maturities=np.linspace(0.5, 2, n),
        rates=np.full(n, 0.01),
        option_type="put",
    )
    common["spots" if kind == "spot" else "forwards"] = np.full(n, x)
    key = "normal_volatilities" if kind == "normal" else "volatilities"
    inputs = {key: np.full(n, sigma)}

    serial = engine.greeks_batch(**common, **inputs)
    threaded = parallel.greeks_batch(**common, **inputs)
    for measure in p.Measure:
        np.testing.assert_array_equal(
            getattr(threaded, measure.name),
            getattr(serial, measure.name),
        )

    roots = parallel.implied_volatility_batch(
        **common,
        target_prices=serial.price,
    )
    assert roots.converged.all()
    np.testing.assert_allclose(
        roots.volatilities,
        sigma,
        atol=1e-9,
        rtol=0,
    )


def test_gas_hedge_against_independent_repricing():
    args = dict(
        model="forward",
        side="call",
        strike=4.0,
        time=1.0,
        rate=0.0,
        vol=0.4,
    )
    expected = reference(underlying=4.0, **args)
    contract = p.EuropeanOption(
        strike=4,
        maturity=1.0,
    )
    model = p.Black76()
    root = engine.implied_volatility(
        instrument=contract,
        market=p.MarketSnapshot(rate=0, forward=4),
        model=model,
        target_price=expected["price"],
    )
    _, snapshot = parameters("forward", 4, root.volatility, 0)
    risk = engine.greeks(contract, snapshot, model)
    for move in (-0.5, -0.01, 0.01, 0.5):
        _, shocked = parameters("forward", 4 + move, root.volatility, 0)
        change = engine.price(contract, shocked, model).price - risk.price
        residual = 1_000 * (change - risk.delta * move)
        independent = reference(underlying=4 + move, **args)
        expected_change = independent["price"] - expected["price"]

        assert residual == pytest.approx(
            1_000 * (expected_change - expected["delta"] * move),
            abs=1e-8,
        )
        if abs(move) == 0.01:
            assert abs(residual) < 0.01 * abs(1_000 * change)


@pytest.mark.parametrize("model", [bs, p.Black76(), p.Bachelier()])
def test_controlled_price_and_risk_agree(model):
    snapshot = p.MarketSnapshot(
        rate=0.0,
        spot=100.0,
        forward=100.0,
        volatility=0.2,
        normal_volatility=20.0,
    )
    settings = p.MonteCarlo(
        paths=200_000,
        antithetic=True,
        control_pilot_paths=4_096,
    )
    controlled = engine.greeks(
        instrument=option,
        market=snapshot,
        model=model,
        method=p.Pathwise(simulation=settings),
    )
    pv = engine.price(option, snapshot, model, settings)
    expected = engine.price(option, snapshot, model).price
    assert controlled.price == pv.price
    assert controlled.standard_errors.price == pv.standard_error
    assert controlled.observations == 100_000
    assert controlled.control_coefficient(p.Measure.price) is not None
    assert abs(pv.price - expected) < 5 * pv.standard_error
