"""MT5 data ingestion: H4 OHLCV, M1 OHLCV, ticks (for CVD). Caches to parquet."""
from pathlib import Path

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:  # MT5 terminal package is Windows-only
    mt5 = None

CACHE_DIR = Path(__file__).parent / "cache"


def _require_mt5():
    if mt5 is None:
        raise RuntimeError("MetaTrader5 package is not available on this platform")
    return mt5


def pull_rates(symbol, timeframe, start, end):
    m = _require_mt5()
    m.initialize()
    r = m.copy_rates_range(symbol, timeframe, start, end)
    if r is None or len(r) == 0:
        raise RuntimeError(f"copy_rates_range returned no data for {symbol}")
    df = pd.DataFrame(r)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time").rename(columns={"tick_volume": "volume"})
    return df[["open", "high", "low", "close", "volume"]]


def pull_ticks(symbol, start, end):
    m = _require_mt5()
    m.initialize()
    t = m.copy_ticks_range(symbol, start, end, m.COPY_TICKS_ALL)
    if t is None or len(t) == 0:
        raise RuntimeError(f"copy_ticks_range returned no data for {symbol}")
    df = pd.DataFrame(t)
    df["time"] = pd.to_datetime(df["time_msc"], unit="ms")
    return df.set_index("time")[["bid", "ask", "last", "volume"]]


def _cache_path(symbol, kind, start, end):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    s, e = start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
    return CACHE_DIR / f"{symbol}_{kind}_{s}_{e}.parquet"


def pull_h4(symbol, start, end, use_cache=True):
    path = _cache_path(symbol, "H4", start, end)
    if use_cache and path.exists():
        return pd.read_parquet(path)
    m = _require_mt5()
    df = pull_rates(symbol, m.TIMEFRAME_H4, start, end)
    df.to_parquet(path)
    return df


def pull_m1(symbol, start, end, use_cache=True):
    path = _cache_path(symbol, "M1", start, end)
    if use_cache and path.exists():
        return pd.read_parquet(path)
    m = _require_mt5()
    df = pull_rates(symbol, m.TIMEFRAME_M1, start, end)
    df.to_parquet(path)
    return df


def pull_all_ticks(symbol, start, end, use_cache=True):
    path = _cache_path(symbol, "ticks", start, end)
    if use_cache and path.exists():
        return pd.read_parquet(path)
    df = pull_ticks(symbol, start, end)
    df.to_parquet(path)
    return df


def pull_all(symbol, start, end, use_cache=True):
    """Pull H4 + M1 + ticks for one symbol/window."""
    return (
        pull_h4(symbol, start, end, use_cache),
        pull_m1(symbol, start, end, use_cache),
        pull_all_ticks(symbol, start, end, use_cache),
    )
