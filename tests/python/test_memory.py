import gc
import sys
import threading

import numpy as np
import pytest

import pricer as p
from .cases import bs, engine, market, option


def test_batch_lifetime_and_validation():
    def batch(vols):
        ones = np.ones(len(vols))

        return engine.price_batch(
            model=bs,
            strikes=100 * ones,
            spots=100 * ones,
            rates=0.05 * ones,
            maturities=ones,
            volatilities=np.array(vols),
        )

    view = batch([0.2, 0.3])[:1]
    gc.collect()

    assert view[0] == pytest.approx(10.4505835722, abs=1e-9)
    assert batch([]).size == 0

    with pytest.raises(p.InputError, match=r"row 1.*volatility.*-0\.15"):
        batch([0.2, -0.15])


@pytest.mark.parametrize("batch", [False, True])
def test_python_thread_can_progress_during_pricing(batch):
    if batch:
        ones = np.ones(1_000_000)
        inputs = dict(
            model=bs,
            strikes=100 * ones,
            spots=100 * ones,
            maturities=ones,
            rates=0.05 * ones,
            volatilities=0.2 * ones,
        )

        def price():
            return engine.price_batch(**inputs)

    else:
        method = p.MonteCarlo(paths=2_000_000)

        def price():
            return engine.price(
                option,
                market,
                bs,
                method,
            )

    start = threading.Event()
    progressed = threading.Event()

    def observe():
        start.wait()
        progressed.set()

    observer = threading.Thread(target=observe)
    observer.start()

    interval = sys.getswitchinterval()
    try:
        # Suppress ordinary bytecode switches between signalling and checking.
        sys.setswitchinterval(5.0)
        start.set()
        result = price()
        ran_during_call = progressed.is_set()
    finally:
        sys.setswitchinterval(interval)
        start.set()
        observer.join()

    assert ran_during_call
    assert result is not None
