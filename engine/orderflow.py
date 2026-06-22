"""CVD: real classification (futures/crypto) and FX tick-rule proxy."""
import numpy as np
import pandas as pd


def cvd(ticks):
    d = np.where(
        ticks.last >= ticks.ask,
        ticks.volume,
        np.where(ticks.last <= ticks.bid, -ticks.volume, 0.0),
    )
    return pd.Series(d, index=ticks.index).cumsum()


def cvd_fx_proxy(ticks):
    sign = np.sign(ticks.last.diff().fillna(0))
    return (sign * ticks.volume).cumsum()


def cvd_to_h4(cvd_series, h4_index):
    """Resample tick-level CVD onto H4 bar timestamps (last value in each window)."""
    return cvd_series.reindex(h4_index, method="ffill")


def absorption_signal(price_change, cvd_change):
    """Institutional absorption: price/CVD direction diverge during a pullback."""
    return np.sign(price_change) != np.sign(cvd_change)
