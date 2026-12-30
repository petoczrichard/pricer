"""Protocol 1 supplement. Keep the original midpoint experiment."""

import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import pricer as p
from study import engine, fingerprint, quote_grid, timed


def premium(strike, maturity):
    with mp.workdps(80):
        k = mp.mpf(strike)
        t = mp.mpf(maturity)
        width = mp.mpf(0.317) * mp.sqrt(t)
        discounted = k * mp.exp(-mp.mpf(0.05) * t)
        d1 = mp.log(100 / discounted) / width + width / 2

        return float(100 * mp.ncdf(d1) - discounted * mp.ncdf(d1 - width))


def main():
    root = Path("build/v02/python/Release").resolve()
    assert Path(p._native.__file__).resolve().is_relative_to(root)
    grid = quote_grid()
    quotes = [
        premium(k, t)
        for k, t in zip(grid["strikes"][:20], grid["maturities"][:20])
    ]
    grid["target_prices"] = np.tile(quotes, 5_000)
    settings = {s.name: p.SolverSettings(method=s) for s in p.SolverMethod}
    rows = {}
    timings = {name: [] for name in settings}

    for name, solver in settings.items():
        result = engine.implied_volatility_batch(
            **grid,
            solver=solver,
        )
        rows[name] = []
        for i in range(20):
            row = result[i]
            if row.converged and not row.poorly_conditioned:
                assert abs(row.volatility - 0.317) < 1e-8
                assert abs(row.residual) <= 1e-12
            rows[name].append(dict(
                strike=grid["strikes"][i],
                maturity=grid["maturities"][i],
                target=quotes[i],
                status=row.status.name,
                iv=row.volatility,
                residual=row.residual,
                evaluations=row.function_evaluations,
                poorly_conditioned=row.poorly_conditioned,
            ))
        del result

    order = list(settings)
    for _ in range(5):
        for name in order:
            solver = settings[name]
            elapsed, result = timed(lambda: engine.implied_volatility_batch(
                **grid,
                solver=solver,
            ))
            timings[name].append(elapsed)
            del result
        order = order[1:] + order[:1]

    with Path(sys.argv[1]).open(mode="x", encoding="utf-8") as output:
        json.dump(
            obj=dict(
                source=fingerprint(),
                mpmath=mp.__version__,
                grid=rows,
                batch_ns=timings,
            ),
            fp=output,
            allow_nan=False,
        )

    for name, cases in rows.items():
        ok = [r for r in cases if r["iv"] is not None and not r["poorly_conditioned"]]
        print(
            name,
            np.median(timings[name]) / 1e6,
            np.median([r["evaluations"] for r in cases]),
            len(ok),
            max(abs(r["iv"] - 0.317) for r in ok),
            [r["status"] for r in cases if r not in ok],
        )


if __name__ == "__main__":
    main()
