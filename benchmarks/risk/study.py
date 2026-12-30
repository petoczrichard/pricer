"""Numerical and statistical studies, protocol 1. Run from repository root."""

import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import psutil
import scipy
from scipy.special import ndtr

import pricer as p
from compare import fingerprint


model = p.BlackScholes()
engine = p.PricingEngine()
option = p.EuropeanOption(
    strike=100.0,
    maturity=1.0,
)


def market(spot):
    return p.MarketSnapshot(
        spot=spot,
        volatility=0.2,
        rate=0.05,
    )


base = market(100)
reference = engine.greeks(option, base, model)
assert abs(reference.price - 10.450583572185565) < 1e-10
names = ("price", "delta", "gamma", "vega")


def timed(function):
    start = time.perf_counter_ns()
    result = function()
    return time.perf_counter_ns() - start, result


def scalar(function, check):
    for _ in range(3):
        check(function())

    samples = []
    for _ in range(2_000):
        elapsed, result = timed(function)
        samples.append(elapsed)
        del result
    return samples


def check_risk(result):
    assert abs(result.delta - 0.6368306511756191) < 1e-12


def check_root(result):
    assert abs(result.volatility - 0.2) < 1e-10


def sweep():
    methods = {
        str(power): p.FiniteDifference(
            relative_step=10.0 ** -power,
            absolute_step=0.0,
        )
        for power in range(1, 17)
    }
    methods.update(
        adaptive=p.FiniteDifference(adaptive=True),
        richardson=p.FiniteDifference(
            scheme=p.DifferenceScheme.richardson,
            adaptive=True,
        ),
        dual=p.ExperimentalAD(),
    )

    errors = {}
    for key, method in methods.items():
        try:
            result = engine.greeks(
                instrument=option,
                market=base,
                model=model,
                method=method,
                requested=[p.Measure.delta, p.Measure.gamma] if key != "dual" else [],
            )
        except p.InputError as error:
            errors[key] = str(error)
            continue

        errors[key] = {
            name: abs(getattr(result, name) - getattr(reference, name))
            for name in ("delta", "gamma", "theta", "vega", "rho")
            if getattr(result, name) is not None
        }
    return errors


def quote_grid():
    strikes = np.tile([60., 80., 100., 120., 140.], 4)
    terms = np.repeat([0.05, 0.25, 1., 3.], 5)
    width = 0.3 * np.sqrt(terms)
    d1 = (np.log(100 / strikes) + 0.05 * terms) / width + width / 2
    premium = 100 * ndtr(d1) - strikes * np.exp(-0.05 * terms) * ndtr(d1 - width)

    return dict(
        strikes=np.tile(strikes, 5_000),
        maturities=np.tile(terms, 5_000),
        rates=np.full(100_000, 0.05),
        spots=np.full(100_000, 100.0),
        target_prices=np.tile(premium, 5_000),
        model=model,
    )


def performance():
    grid = quote_grid()
    inputs = dict(
        model=model,
        strikes=np.linspace(60, 140, 1_000_000),
        maturities=np.ones(1_000_000),
        spots=np.full(1_000_000, 100.0),
        rates=np.full(1_000_000, 0.05),
        volatilities=np.full(1_000_000, 0.2),
    )
    measures = [getattr(p.Measure, name) for name in names]
    pathwise = p.Pathwise(
        simulation=p.MonteCarlo(
            paths=1_000_000,
            antithetic=True,
            seed=42,
        ),
    )
    diagnostics = {}
    workloads = {}
    for workers in (1, 2, 4, 8):
        executor = p.PricingEngine(threads=workers)
        workloads[f"fused_{workers}"] = lambda e=executor: e.greeks_batch(
            **inputs,
            requested=measures,
        )
        workloads[f"separate_{workers}"] = lambda e=executor: [
            e.greeks_batch(
                **inputs,
                requested=[measure],
            )
            for measure in measures
        ]
        workloads[f"paths_{workers}"] = lambda e=executor: e.greeks(
            option,
            base,
            model,
            pathwise,
        )

    for method in p.SolverMethod:
        solver = p.SolverSettings(method=method)
        workloads[f"iv_{method.name}"] = lambda s=solver: engine.implied_volatility_batch(
            **grid,
            solver=s,
        )

    for label, fn in workloads.items():
        result = fn()
        if label.startswith("iv_"):
            assert len(result) == 100_000
            diagnostics[label] = []
            for i in range(20):
                row = result[i]
                if row.converged:
                    assert abs(row.residual) <= 1e-12
                diagnostics[label].append(dict(
                    strike=grid["strikes"][i],
                    maturity=grid["maturities"][i],
                    status=row.status.name,
                    iv=row.volatility,
                    residual=row.residual,
                    evaluations=row.function_evaluations,
                    poorly_conditioned=row.poorly_conditioned,
                ))
        elif label.startswith("paths"):
            assert abs(result.delta - reference.delta) < 5 * result.standard_errors.delta
        else:
            for index in (0, 500_000, 999_999):
                expected = engine.greeks(
                    instrument=p.EuropeanOption(
                        strike=inputs["strikes"][index],
                        maturity=1.0,
                    ),
                    market=base,
                    model=model,
                )
                for i, name in enumerate(names):
                    column = result[i] if isinstance(result, list) else result
                    assert getattr(column, name)[index] == getattr(expected, name)
        del result

    samples = {label: [] for label in workloads}
    order = list(workloads)
    for _ in range(5):
        for label in order:
            elapsed, result = timed(workloads[label])
            samples[label].append(elapsed)
            del result
        order = order[3:] + order[:3]
    return samples, diagnostics


def simulation_sample(label, paths, seed):
    if label == "independent":
        low = market(99)
        high = market(101)
        first = p.MonteCarlo(paths=paths, seed=seed)
        second = p.MonteCarlo(paths=paths, seed=seed + 1_000)
        elapsed, pair = timed(lambda: (
            engine.price(option, low, model, first),
            engine.price(option, high, model, second),
        ))
        a, b = pair
        return dict(
            ns=elapsed,
            delta=(b.price - a.price) / 2,
            delta_se=np.hypot(a.standard_error, b.standard_error) / 2,
        )

    simulation = p.MonteCarlo(
        paths=paths,
        seed=seed,
        antithetic=label in ("antithetic", "combined"),
        control_pilot_paths=4_096 if label in ("control", "combined") else 0,
    )
    if label == "paired":
        method = p.PairedBump(
            simulation=simulation,
            bumps=p.FiniteDifference(relative_step=0.01),
        )
    elif label == "likelihood":
        method = p.LikelihoodRatio(simulation=simulation)
    else:
        method = p.Pathwise(simulation=simulation)

    elapsed, result = timed(lambda: engine.greeks(option, base, model, method))
    row = dict(ns=elapsed)
    for name in names:
        value = getattr(result, name)
        if value is not None:
            row[name] = value
            row[name + "_se"] = getattr(result.standard_errors, name)
    return row


def statistical():
    records = {}
    for paths in (10_000, 100_000, 1_000_000):
        for label in (
            "plain",
            "antithetic",
            "control",
            "combined",
            "paired",
            "independent",
            "likelihood",
        ):
            simulation_sample(label, paths, 41)
            records[f"{label}_{paths}"] = [
                simulation_sample(label, paths, seed)
                for seed in range(42, 72)
            ]
    return records


if __name__ == "__main__":
    root = Path("build/v02/python/Release").resolve()
    assert Path(p._native.__file__).resolve().is_relative_to(root)
    assert p.has_openmp
    initial = p.SolverSettings(initial_guess=0.3)
    data = dict(
        protocol=1,
        source=fingerprint(),
        python=platform.python_version(),
        host=platform.platform(),
        compiler=p.compiler,
        fp=p.floating_point_options,
        numpy=np.__version__,
        scipy=scipy.__version__,
        reference={name: getattr(reference, name) for name in names},
        bump_errors=sweep(),
        scalar_risk_ns=scalar(
            lambda: engine.greeks(option, base, model),
            check_risk,
        ),
        scalar_iv_ns=scalar(
            lambda: engine.implied_volatility(
                instrument=option,
                market=base,
                model=model,
                target_price=reference.price,
                solver=initial,
            ),
            check_root,
        ),
    )
    data["batch_ns"], data["grid"] = performance()
    data["simulation"] = statistical()
    data["peak_bytes"] = psutil.Process().memory_info().peak_wset
    with Path(sys.argv[1]).open(mode="x", encoding="utf-8") as output:
        json.dump(data, output, allow_nan=False)
