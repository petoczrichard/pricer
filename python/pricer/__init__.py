"""European option pricing. Rates are continuous and year fractions use ACT/365F."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from . import _native
from ._native import (
    Analytical, InputError, Model, MonteCarlo, NumericalError, PriceResult,
    Side, Unsupported, block_size, compiler, floating_point_options, has_openmp, rng,
)

__all__ = [
    "Analytical", "Bachelier", "Black76", "BlackScholes", "EuropeanOption",
    "InputError", "MarketSnapshot", "Model", "MonteCarlo", "NumericalError",
    "PriceResult", "PricingEngine", "Side", "Unsupported", "block_size",
    "compiler", "floating_point_options", "has_openmp", "rng",
]

Term = float | date
OptionType = Literal["call", "put"]
Array = NDArray[np.float64]


def BlackScholes() -> Model:
    return Model.BLACK_SCHOLES


def Black76() -> Model:
    return Model.BLACK76


def Bachelier() -> Model:
    return Model.BACHELIER


@dataclass(frozen=True, slots=True)
class EuropeanOption:
    strike: float
    maturity: Term
    option_type: OptionType = "call"
    settlement: Term | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class MarketSnapshot:
    rate: float
    spot: float | None = None
    forward: float | None = None
    volatility: float | None = None
    normal_volatility: float | None = None
    as_of: date | None = None
    currency: str = "USD"
    version: int = 0

    def years(self, term: Term) -> float:
        if isinstance(term, date):
            if self.as_of is None:
                raise InputError("as_of is required for dated contracts")
            return (term - self.as_of).days / 365.0
        return float(term)


def _side(option_type: OptionType) -> Side:
    if option_type == "call":
        return Side.CALL
    if option_type == "put":
        return Side.PUT
    raise InputError("option_type must be 'call' or 'put'")


class PricingEngine:
    def __init__(self, threads: int = 1):
        self._engine = _native.Engine(threads)

    def price(
        self, instrument: EuropeanOption, market: MarketSnapshot, model: Model,
        method: Analytical | MonteCarlo = Analytical(),
    ) -> PriceResult:
        """Return PV per contract. Monte Carlo intervals use a 95% normal approximation."""
        settlement = instrument.settlement
        return self._engine.price(
            instrument.strike, market.years(instrument.maturity),
            None if settlement is None else market.years(settlement),
            _side(instrument.option_type), market.rate, market.spot, market.forward,
            market.volatility, market.normal_volatility, market.currency, market.version,
            model, method,
        )

    def price_batch(
        self, *, strikes: Array, maturities: Array, rates: Array, model: Model,
        method: Analytical = Analytical(), option_type: OptionType = "call",
        spots: Array | None = None, forwards: Array | None = None,
        volatilities: Array | None = None, normal_volatilities: Array | None = None,
    ) -> Array:
        """Price one homogeneous batch in order. Supply contiguous 1D float64 arrays.

        Maturities are years. Bachelier uses absolute price units per sqrt(year).
        Keep arrays unchanged during the call, including from other threads.
        """
        if not isinstance(method, Analytical):
            raise Unsupported("price_batch supports only Analytical")
        if model == Model.BLACK_SCHOLES:
            if spots is None or forwards is not None:
                raise InputError("BlackScholes requires spots only")
            underlying_prices = spots
        else:
            if forwards is None or spots is not None:
                raise InputError("forward models require forwards only")
            underlying_prices = forwards
        if model == Model.BACHELIER:
            if normal_volatilities is None or volatilities is not None:
                raise InputError("Bachelier requires normal_volatilities only")
            model_volatilities = normal_volatilities
        else:
            if volatilities is None or normal_volatilities is not None:
                raise InputError("lognormal models require volatilities only")
            model_volatilities = volatilities
        return self._engine.price_batch(
            strikes, maturities, underlying_prices, model_volatilities, rates, model, _side(option_type),
        )
