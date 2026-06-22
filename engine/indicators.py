"""HA, VWAP (3 modes + sigma bands), ATR (Wilder), ADX."""
import numpy as np
import pandas as pd


def heikin_ashi(df):
    ha = pd.DataFrame(index=df.index)
    ha["ha_close"] = (df.open + df.high + df.low + df.close) / 4.0
    ha_open = np.empty(len(df))
    ha_open[0] = (df.open.iloc[0] + df.close.iloc[0]) / 2.0
    hc = ha["ha_close"].to_numpy()
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + hc[i - 1]) / 2.0
    ha["ha_open"] = ha_open
    ha["ha_high"] = np.maximum.reduce([df.high.to_numpy(), ha_open, hc])
    ha["ha_low"] = np.minimum.reduce([df.low.to_numpy(), ha_open, hc])
    ha[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]]
    return ha


def ha_features(ha, atr, wick_tol=0.1):
    body = ha.ha_close - ha.ha_open
    rng = (ha.ha_high - ha.ha_low).replace(0, np.nan)
    lower = np.minimum(ha.ha_open, ha.ha_close) - ha.ha_low
    upper = ha.ha_high - np.maximum(ha.ha_open, ha.ha_close)
    bull = body > 0
    strong_bull = bull & (lower <= wick_tol * rng) & (body.abs() > 0.5 * atr)
    strong_bear = (~bull) & (upper <= wick_tol * rng) & (body.abs() > 0.5 * atr)
    flip_up = bull & (~bull.shift(1).fillna(False))
    flip_down = (~bull) & (bull.shift(1).fillna(False))
    doji = body.abs() < 0.15 * rng
    streak = bull.groupby((bull != bull.shift()).cumsum()).cumcount() + 1
    return pd.DataFrame(
        {
            "bull": bull,
            "strong_bull": strong_bull,
            "strong_bear": strong_bear,
            "flip_up": flip_up,
            "flip_down": flip_down,
            "doji": doji,
            "body_atr": body.abs() / atr,
            "streak": streak,
        }
    )


def _bands(vwap, sigma, n_std):
    out = pd.DataFrame({"vwap": vwap})
    for k in n_std:
        out[f"up{k}"], out[f"dn{k}"] = vwap + k * sigma, vwap - k * sigma
    return out


def rolling_vwap(df, window=100, n_std=(1, 2, 3)):
    tp, v = (df.high + df.low + df.close) / 3.0, df.volume
    cv = v.rolling(window).sum()
    vwap = (tp * v).rolling(window).sum() / cv
    var = (tp * tp * v).rolling(window).sum() / cv - vwap**2
    return _bands(vwap, np.sqrt(var.clip(lower=0)), n_std)


def anchored_vwap(df, anchor_flags, n_std=(1, 2, 3)):
    g = anchor_flags.cumsum()
    tp, v = (df.high + df.low + df.close) / 3.0, df.volume
    cv = v.groupby(g).cumsum()
    vwap = (tp * v).groupby(g).cumsum() / cv
    var = (tp * tp * v).groupby(g).cumsum() / cv - vwap**2
    bands = _bands(vwap, np.sqrt(var.clip(lower=0)), n_std)
    bands["anchor_age"] = (
        pd.Series(np.arange(len(df)), index=df.index).groupby(g).cumcount()
    )
    return bands


def vwap_slope(vwap, lookback=3):
    return np.sign(vwap - vwap.shift(lookback))


def atr(df, period=14):
    pc = df.close.shift(1)
    tr = pd.concat(
        [df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def atr_pct(atr_series, lookback=250):
    return atr_series.rolling(lookback).apply(lambda x: (x.iloc[-1] > x).mean())


def adx(df, period=14):
    try:
        import pandas_ta as ta

        out = ta.adx(df.high, df.low, df.close, length=period)
        return out[f"ADX_{period}"]
    except ImportError:
        return _adx_manual(df, period)


def _adx_manual(df, period=14):
    """Wilder ADX fallback when pandas-ta is unavailable."""
    up_move = df.high.diff()
    down_move = -df.low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat(
        [
            df.high - df.low,
            (df.high - df.close.shift(1)).abs(),
            (df.low - df.close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_w = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False
    ).mean() / atr_w
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False
    ).mean() / atr_w
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return dx.ewm(alpha=1 / period, adjust=False).mean()
