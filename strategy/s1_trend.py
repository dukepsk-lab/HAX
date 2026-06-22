"""S1 — Institutional Trend Continuation. Regime gate: TREND_UP / TREND_DN."""
from strategy.confluence import weighted_score


def s1_long_score(row, w):
    c = {
        "premium": row.close > row.vwap and row.bars_above >= 3,
        "slope": row.vwap_slope > 0,
        "ha_flip": row.flip_up,
        "ha_strong": row.strong_bull,
        "poc": abs(row.close - row.poc) < 0.5 * row.atr,
        "cvd": row.cvd_slope > 0,
    }
    return weighted_score(c, w)


def s1_short_score(row, w):
    c = {
        "premium": row.close < row.vwap and row.bars_above >= 3,
        "slope": row.vwap_slope < 0,
        "ha_flip": row.flip_down,
        "ha_strong": row.strong_bear,
        "poc": abs(row.close - row.poc) < 0.5 * row.atr,
        "cvd": row.cvd_slope < 0,
    }
    return weighted_score(c, w)


def signal(row, w, regime):
    """Returns (side, score). side: +1 long, -1 short, 0 none. Exit: flip_down/doji/ATR trail."""
    if regime == "TREND_UP":
        return 1, s1_long_score(row, w)
    if regime == "TREND_DN":
        return -1, s1_short_score(row, w)
    return 0, 0.0
