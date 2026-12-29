import mpmath as mp


def black76(side, forward, strike, vol):
    """Undiscounted value at unit maturity."""
    with mp.workdps(80):
        f, k, v = map(mp.mpf, (forward, strike, vol))
        sign = 1 if side == "call" else -1
        d = mp.log(f / k) / v
        expected = sign * (f * mp.ncdf(sign * (d + v / 2))
                           - k * mp.ncdf(sign * (d - v / 2)))
        return float(expected)
