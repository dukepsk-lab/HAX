"""Regime classifier: ADX + VWAP slope + ATR percentile -> TREND_UP/TREND_DN/RANGE/FLAT."""
import pandas as pd


def classify(adx, vwap_slope, adx_trend=25, adx_range=20):
    if adx >= adx_trend and vwap_slope > 0:
        return "TREND_UP"
    if adx >= adx_trend and vwap_slope < 0:
        return "TREND_DN"
    if adx < adx_range:
        return "RANGE"
    return "FLAT"


def classify_series(adx, vwap_slope, adx_trend=25, adx_range=20):
    out = pd.Series(index=adx.index, dtype=object)
    for t in adx.index:
        a, s = adx.loc[t], vwap_slope.loc[t]
        out.loc[t] = classify(a, s, adx_trend, adx_range) if pd.notna(a) and pd.notna(s) else None
    return out
