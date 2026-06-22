"""S3 — Anchored VWAP Pullback Defense. Event-driven override, checked outside the regime router."""
from strategy.confluence import weighted_score


def s3_long_score(row, w, atr_ma20):
    c = {
        "avwap_active": row.avwap_age < 200,
        "pullback": row.prev_above_avwap and abs(row.close - row.avwap) < 0.3 * row.atr,
        "vol_contract": row.atr < atr_ma20,
        "ha_strong": row.strong_bull and row.close > row.avwap,
    }
    return weighted_score(c, w)


def s3_short_score(row, w, atr_ma20):
    c = {
        "avwap_active": row.avwap_age < 200,
        "pullback": row.prev_below_avwap and abs(row.close - row.avwap) < 0.3 * row.atr,
        "vol_contract": row.atr < atr_ma20,
        "ha_strong": row.strong_bear and row.close < row.avwap,
    }
    return weighted_score(c, w)


def anchor_flags(df, vol_spike_mult=2.0, vol_lookback=20, pivot_window=10):
    """True where a new AVWAP anchor should be set: breakout + volume spike, or major pivot."""
    avg_vol = df.volume.rolling(vol_lookback).mean()
    vol_spike = df.volume > vol_spike_mult * avg_vol
    pivot_high = df.high == df.high.rolling(pivot_window, center=True).max()
    pivot_low = df.low == df.low.rolling(pivot_window, center=True).min()
    return (vol_spike | pivot_high | pivot_low).fillna(False)


def signal(row, w, atr_ma20):
    long_s = s3_long_score(row, w, atr_ma20)
    short_s = s3_short_score(row, w, atr_ma20)
    if long_s >= short_s:
        return 1, long_s
    return -1, short_s
