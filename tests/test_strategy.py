import pandas as pd

from strategy.s1_trend import s1_long_score
from strategy.s2_meanrev import s2_long_score

W1 = {"premium": 2, "slope": 1, "ha_flip": 2, "ha_strong": 2, "poc": 1, "cvd": 1}
W2 = {"regime": 1, "extreme": 2, "deeper": 1, "reject": 2, "ha_flip": 2}


def test_s1_long_score_full_confluence():
    row = pd.Series(
        dict(
            close=1.1050,
            vwap=1.1000,
            bars_above=5,
            vwap_slope=1,
            flip_up=True,
            strong_bull=True,
            poc=1.1040,
            atr=0.0020,
            cvd_slope=1,
        )
    )
    assert s1_long_score(row, W1) == 1.0


def test_s1_long_score_partial_confluence():
    row = pd.Series(
        dict(
            close=1.1050,
            vwap=1.1000,
            bars_above=1,
            vwap_slope=1,
            flip_up=False,
            strong_bull=False,
            poc=1.5000,
            atr=0.0020,
            cvd_slope=-1,
        )
    )
    score = s1_long_score(row, W1)
    assert 0 <= score < 1.0


def test_s2_long_score_range_extreme():
    row = pd.Series(dict(adx=15, close=1.0900, dn2=1.0950, dn3=1.0850, low=1.0880, flip_up=True))
    score = s2_long_score(row, W2)
    assert score > 0.5
