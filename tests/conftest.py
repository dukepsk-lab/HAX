import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_h4():
    rng = np.random.default_rng(42)
    n = 500
    idx = pd.date_range("2023-01-01", periods=n, freq="4h")
    ret = rng.normal(0, 0.001, n).cumsum()
    close = 1.1000 * (1 + ret)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + rng.uniform(0, 0.0005, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.0005, n)
    volume = rng.integers(100, 1000, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


@pytest.fixture
def synthetic_m1(synthetic_h4):
    rng = np.random.default_rng(7)
    rows = []
    for t, bar in synthetic_h4.iterrows():
        for m in range(240):
            ts = t + pd.Timedelta(minutes=m)
            px = bar.open + (bar.close - bar.open) * (m / 240) + rng.normal(0, 0.0001)
            rows.append(
                {
                    "time": ts,
                    "open": px,
                    "high": px + rng.uniform(0, 0.0002),
                    "low": px - rng.uniform(0, 0.0002),
                    "close": px,
                    "volume": rng.integers(1, 20),
                }
            )
    df = pd.DataFrame(rows).set_index("time")
    return df
