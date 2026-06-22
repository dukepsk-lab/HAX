"""S2 — Volume-Weighted Mean Reversion. Gate: RANGE only. Target: VWAP. Stop: -3sigma/structure."""
from strategy.confluence import weighted_score


def s2_long_score(row, w):
    c = {
        "regime": row.adx < 20,
        "extreme": row.close <= row.dn2,
        "deeper": row.close <= row.dn3,
        "reject": row.low < row.dn2 and row.close > row.dn2,
        "ha_flip": row.flip_up,
    }
    return weighted_score(c, w)


def s2_short_score(row, w):
    c = {
        "regime": row.adx < 20,
        "extreme": row.close >= row.up2,
        "deeper": row.close >= row.up3,
        "reject": row.high > row.up2 and row.close < row.up2,
        "ha_flip": row.flip_down,
    }
    return weighted_score(c, w)


def signal(row, w, regime):
    if regime != "RANGE":
        return 0, 0.0
    long_s = s2_long_score(row, w)
    short_s = s2_short_score(row, w)
    if long_s >= short_s:
        return 1, long_s
    return -1, short_s
