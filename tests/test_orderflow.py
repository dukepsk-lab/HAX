import numpy as np
import pandas as pd

from engine.orderflow import absorption_signal, cvd_fx_proxy


def test_cvd_fx_proxy_monotonic_on_uptrend():
    idx = pd.date_range("2023-01-01", periods=10, freq="min")
    ticks = pd.DataFrame({"last": np.arange(10, 20), "volume": np.ones(10)}, index=idx)
    out = cvd_fx_proxy(ticks)
    assert out.iloc[-1] > out.iloc[0]


def test_absorption_signal_divergence():
    assert absorption_signal(-1, 1) is np.bool_(True)
    assert absorption_signal(1, 1) is np.bool_(False)
