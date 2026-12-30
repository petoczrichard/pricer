"""Hedge a one-year gas call at fixed implied volatility and zero rates."""

from math import erf, log, sqrt

import numpy as np

from pricer import (
    Analytical,
    Black76,
    EuropeanOption,
    FiniteDifference,
    MarketSnapshot,
    Measure,
    MonteCarlo,
    PairedBump,
    Pathwise,
    PricingEngine,
)


def reference_premium(strike: float) -> float:
    # Independent synthetic Black-76 quotes at 40% relative volatility.
    d1 = log(4.0 / strike) / 0.4 + 0.2
    d2 = d1 - 0.4

    return (
        4.0 * (1.0 + erf(d1 / sqrt(2.0)))
        - strike * (1.0 + erf(d2 / sqrt(2.0)))
    ) / 2.0


def main() -> None:
    engine = PricingEngine()
    model = Black76()
    market = MarketSnapshot(
        rate=0.0,
        forward=4.0,
    )
    strikes = np.array([
        3.5,
        4.0,
        4.5,
    ])
    volatilities = np.empty_like(strikes)

    for i, strike in enumerate(strikes):
        inversion = engine.implied_volatility(
            instrument=EuropeanOption(
                strike=float(strike),
                maturity=1.0,
            ),
            market=market,
            model=model,
            target_price=reference_premium(strike),
        )
        if not inversion.converged or inversion.poorly_conditioned:
            raise ValueError(f"Unreliable quote at {strike} ({inversion.status})")

        volatilities[i] = inversion.volatility

    strip = engine.greeks_batch(
        strikes=strikes,
        maturities=np.ones_like(strikes),
        rates=np.zeros_like(strikes),
        forwards=np.full_like(strikes, 4.0),
        volatilities=volatilities,
        model=model,
        requested=[
            Measure.price,
            Measure.delta,
            Measure.gamma,
        ],
    )
    print("Strike, IV, premium, forward delta")
    print(np.column_stack((strikes, volatilities, strip.price, strip.delta)))

    option = EuropeanOption(
        strike=4.0,
        maturity=1.0,
    )
    volume = 1_000.0
    hedge = -volume * strip.delta[1]
    print(f"Forward hedge {hedge:.4f} MMBtu")
    print("Move, option P&L, hedge P&L, combined P&L, gamma estimate (USD)")

    for move in (-0.50, -0.01, 0.01, 0.50):
        shocked = engine.price(
            instrument=option,
            market=MarketSnapshot(
                rate=0.0,
                forward=4.0 + move,
                volatility=volatilities[1],
            ),
            model=model,
        )
        change = volume * (shocked.price - strip.price[1])
        offset = hedge * move
        estimate = 0.5 * volume * strip.gamma[1] * move**2
        print(
            f"{move:+.2f} {change:.6f} {offset:.6f} "
            f"{change + offset:.6f} {estimate:.6f}"
        )

    simulation = MonteCarlo(
        paths=1_000_000,
        seed=42,
        antithetic=True,
    )
    print("Method, delta, vega, delta SE, vega SE, seed", simulation.seed)
    for method in (
        Analytical(),
        FiniteDifference(),
        PairedBump(simulation=simulation),
        Pathwise(simulation=simulation),
    ):
        risk = engine.greeks(
            instrument=option,
            market=MarketSnapshot(
                rate=0.0,
                forward=4.0,
                volatility=volatilities[1],
            ),
            model=model,
            method=method,
        )
        print(
            type(method).__name__,
            risk.delta,
            risk.vega,
            risk.standard_errors.delta,
            risk.standard_errors.vega,
        )


if __name__ == "__main__":
    main()
