from datetime import date

import pytest

import pricer as p
from .cases import bs, engine, market, option


@pytest.mark.parametrize("spot,rate", [(1e100, 700.0), (1e-100, -700.0)])
def test_unrepresentable_forward(spot, rate):
    with pytest.raises(p.InputError, match="implied forward"):
        engine.price(
            option,
            p.MarketSnapshot(
                rate=rate,
                spot=spot,
                volatility=0.2,
            ),
            bs,
        )


def test_dates_and_snapshot():
    snapshot = p.MarketSnapshot(
        rate=0.05,
        spot=100.0,
        volatility=0.2,
        as_of=date(2025, 1, 1),
        version=7,
    )

    result = engine.price(
        p.EuropeanOption(
            strike=100.0,
            maturity=date(2026, 1, 1),
        ),
        snapshot,
        bs,
    )

    assert result.price == pytest.approx(10.4505835722, abs=1e-9)
    assert result.snapshot_version == 7

    with pytest.raises(AttributeError):
        snapshot.rate = 0.0

    with pytest.raises(p.InputError, match="as_of"):
        engine.price(
            p.EuropeanOption(
                strike=100.0,
                maturity=date(2026, 1, 1),
            ),
            market,
            bs,
        )

    with pytest.raises(p.Unsupported, match="settlement"):
        engine.price(
            p.EuropeanOption(
                strike=100.0,
                maturity=1.0,
                settlement=1.1,
            ),
            market,
            bs,
        )
