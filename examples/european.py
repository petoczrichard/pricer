import numpy as np

from pricer import (
    Analytical,
    BlackScholes,
    EuropeanOption,
    MarketSnapshot,
    MonteCarlo,
    PricingEngine,
    block_size,
    compiler,
    floating_point_options,
    rng,
)

engine = PricingEngine()
market = MarketSnapshot(
    spot=100.0,
    rate=0.05,
    volatility=0.20,
)
option = EuropeanOption(
    strike=100.0,
    maturity=1.0,
    option_type="call",
)

print(compiler, floating_point_options, rng, block_size)

for method in (
    Analytical(),
    MonteCarlo(
        paths=1_000_000,
        seed=42,
    ),
):
    result = engine.price(
        option,
        market,
        BlackScholes(),
        method,
    )
    print(type(method).__name__, result.price, result.standard_error)

strikes = np.array([95.0, 100.0, 105.0])
scalar_prices = [
    engine.price(
        EuropeanOption(
            strike=strike,
            maturity=1.0,
        ),
        market,
        BlackScholes(),
    ).price
    for strike in strikes
]

batch_prices = engine.price_batch(
    strikes=strikes,
    maturities=np.ones_like(strikes),
    model=BlackScholes(),
    spots=np.full_like(strikes, market.spot),
    rates=np.full_like(strikes, market.rate),
    volatilities=np.full_like(strikes, market.volatility),
)

print("Scalar", scalar_prices)
print("Batch", batch_prices)
