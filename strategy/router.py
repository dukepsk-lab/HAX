"""Regime -> strategy selection. S3 is checked as an event-driven override outside the regime gate."""
from strategy import s1_trend, s2_meanrev, s3_avwap

THRESHOLDS = {"s1": 0.65, "s2": 0.70, "s3": 0.60}


def route(row, regime, weights, thresholds=THRESHOLDS, atr_ma20=None):
    """Returns (strategy_name, side, score). side=0 if no trade."""
    if atr_ma20 is not None and getattr(row, "avwap_age", None) is not None:
        side, score = s3_avwap.signal(row, weights["s3"], atr_ma20)
        if score >= thresholds["s3"]:
            return "s3", side, score

    if regime in ("TREND_UP", "TREND_DN"):
        side, score = s1_trend.signal(row, weights["s1"], regime)
        if score >= thresholds["s1"]:
            return "s1", side, score
    elif regime == "RANGE":
        side, score = s2_meanrev.signal(row, weights["s2"], regime)
        if score >= thresholds["s2"]:
            return "s2", side, score

    return None, 0, 0.0
