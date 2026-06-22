"""~9 orthogonal meta-label features. Deliberately small to avoid overfitting H4 data."""
import pandas as pd

META_FEATURES = [
    "vwap_dist_sigma",
    "vwap_slope",
    "adx",
    "atr_pct",
    "ha_streak",
    "ha_body_atr",
    "poc_dist_atr",
    "cvd_slope",
    "confluence_score",
]


def build_features(ind, score):
    """ind: dict/row-like with raw indicator values. score: confluence score from rule engine."""
    sigma = ind["sigma"] if ind["sigma"] else float("nan")
    feats = {
        "vwap_dist_sigma": (ind["close"] - ind["vwap"]) / sigma if sigma else 0.0,
        "vwap_slope": ind["vwap_slope"],
        "adx": ind["adx"],
        "atr_pct": ind["atr_pct"],
        "ha_streak": ind["streak"],
        "ha_body_atr": ind["body_atr"],
        "poc_dist_atr": abs(ind["close"] - ind["poc"]) / ind["atr"] if ind["atr"] else 0.0,
        "cvd_slope": ind["cvd_slope"],
        "confluence_score": score,
    }
    return pd.Series(feats)


def build_feature_frame(df):
    """df: DataFrame with the raw indicator columns already merged in. Vectorized version."""
    out = pd.DataFrame(index=df.index)
    out["vwap_dist_sigma"] = (df.close - df.vwap) / df.sigma
    out["vwap_slope"] = df.vwap_slope
    out["adx"] = df.adx
    out["atr_pct"] = df.atr_pct
    out["ha_streak"] = df.streak
    out["ha_body_atr"] = df.body_atr
    out["poc_dist_atr"] = (df.close - df.poc).abs() / df.atr
    out["cvd_slope"] = df.cvd_slope
    out["confluence_score"] = df.confluence_score
    return out[META_FEATURES]
