import pandas as pd

from strategy import router

WEIGHTS = {
    "s1": {"premium": 2, "slope": 1, "ha_flip": 2, "ha_strong": 2, "poc": 1, "cvd": 1},
    "s2": {"regime": 1, "extreme": 2, "deeper": 1, "reject": 2, "ha_flip": 2},
    "s3": {"avwap_active": 1, "pullback": 2, "vol_contract": 1, "ha_strong": 2},
}


def test_router_trend_up_routes_to_s1():
    row = pd.Series(
        dict(
            close=1.1050, vwap=1.1000, bars_above=5, vwap_slope=1, flip_up=True,
            strong_bull=True, poc=1.1040, atr=0.0020, cvd_slope=1,
        )
    )
    strat, side, score = router.route(row, "TREND_UP", WEIGHTS)
    assert strat == "s1" and side == 1


def test_router_flat_no_trade():
    row = pd.Series(
        dict(close=1.1050, vwap=1.1000, bars_above=1, vwap_slope=0, flip_up=False,
             strong_bull=False, poc=1.5, atr=0.002, cvd_slope=0)
    )
    strat, side, score = router.route(row, "FLAT", WEIGHTS)
    assert strat is None and side == 0
