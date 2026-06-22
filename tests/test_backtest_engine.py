import numpy as np
import pandas as pd

from backtest.engine import backtest


def test_backtest_no_signals_no_trades(synthetic_h4, synthetic_m1):
    signals = pd.DataFrame(
        {"side": 0, "size": 0.0, "sl": np.nan, "tp": np.nan}, index=synthetic_h4.index
    )
    trades = backtest(synthetic_h4, synthetic_m1, signals, slippage_pts=0.0, commission=0.0, point_value=100000)
    assert len(trades) == 0


def test_backtest_long_signal_produces_trade(synthetic_h4, synthetic_m1):
    signals = pd.DataFrame(
        {"side": 0, "size": 0.0, "sl": np.nan, "tp": np.nan}, index=synthetic_h4.index
    )
    i = 50
    entry = synthetic_h4.open.iloc[i + 1]
    signals.iloc[i] = [1, 0.1, entry - 0.01, entry + 0.01]
    trades = backtest(synthetic_h4, synthetic_m1, signals, slippage_pts=0.0, commission=1.0, point_value=100000)
    assert len(trades) >= 1
    assert trades.iloc[0]["side"] == 1
