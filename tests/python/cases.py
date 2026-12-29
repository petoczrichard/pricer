import pricer as p


engine = p.PricingEngine()
market = p.MarketSnapshot(
    rate=0.05,
    spot=100.0,
    volatility=0.2,
    version=7,
)
option = p.EuropeanOption(
    strike=100.0,
    maturity=1.0,
)
bs = p.BlackScholes()
