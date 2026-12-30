"""Numerical derivatives of high-precision European values."""

import mpmath as mp


def reference(model, side, underlying, strike, time, rate, vol):
    with mp.workdps(65):
        sign = 1 if side == "call" else -1
        strike = mp.mpf(strike)

        def value(x, t, r, sigma):
            discount = mp.exp(-r * t)
            forward = x / discount if model == "spot" else x
            width = sigma * mp.sqrt(t)
            if model == "normal":
                gap = sign * (forward - strike)
                z = gap / width
                return discount * (gap * mp.ncdf(z) + width * mp.npdf(z))

            d = mp.log(forward / strike) / width
            return sign * discount * (
                forward * mp.ncdf(sign * (d + width / 2))
                - strike * mp.ncdf(sign * (d - width / 2))
            )

        point = tuple(map(mp.mpf, (underlying, time, rate, vol)))
        return {
            "price": float(value(*point)),
            "delta": float(mp.diff(value, point, (1, 0, 0, 0))),
            "gamma": float(mp.diff(value, point, (2, 0, 0, 0))),
            "theta": float(-mp.diff(value, point, (0, 1, 0, 0))),
            "rho": float(mp.diff(value, point, (0, 0, 1, 0))),
            "vega": float(mp.diff(value, point, (0, 0, 0, 1))),
            "vanna": float(mp.diff(value, point, (1, 0, 0, 1))),
            "volga": float(mp.diff(value, point, (0, 0, 0, 2))),
        }
