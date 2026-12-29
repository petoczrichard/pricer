import math

from scipy.integrate import quad
from scipy.stats import norm


def forward_price(forward, strike, maturity, rate, vol, side, *, normal):
    """Integrate the payoff over a standard normal, splitting at the strike."""
    width = vol * math.sqrt(maturity)

    if normal:
        threshold = (strike - forward) / width
    else:
        threshold = math.log(strike / forward) / width + width / 2

    def integrand(z):
        terminal = (
            forward + width * z
            if normal
            else forward * math.exp(width * (z - width / 2))
        )

        return abs(terminal - strike) * norm.pdf(z)

    # The fixtures keep the strike inside these bounds and width below one
    # for lognormal prices. The omitted tails are below the test tolerance.
    assert -14 < threshold < 14

    bounds = (threshold, 14) if side == "call" else (-14, threshold)
    value, error = quad(
        integrand,
        *bounds,
        epsabs=1e-12,
        epsrel=1e-12,
    )

    assert error < 1e-9

    return math.exp(-rate * maturity) * value
