# HV-MICRO

Heikin-Ashi × VWAP microstructure trading system. Python + MetaTrader5, H4 timeframe.

Architecture: deterministic rule engine decides trade direction (S1 trend continuation,
S2 mean reversion, S3 anchored-VWAP pullback), gated by a regime classifier
(ADX + VWAP slope + ATR percentile). A single meta-label model (binary filter, not a
direction predictor) sizes positions via probability-of-profit.

**Rule #1: Heikin-Ashi is signal-only.** All fills, stops, and trailing stops use real OHLC.

## Layout

- `data/ingest.py` — MT5 pull (H4/M1/ticks) with parquet caching
- `engine/` — indicators (HA, VWAP+bands, ATR, ADX), volume profile (POC/VAH/VAL), CVD, regime classifier
- `strategy/` — confluence scoring, S1/S2/S3, regime router
- `meta/` — triple-barrier labeling, feature set, PurgedKFold CV, model + position sizing
- `backtest/` — real-OHLC fill engine, walk-forward runner, metric gates
- `live/` — APScheduler runner, order execution + trailing stops, Telegram alerts

## Setup

```
pip install -r requirements.txt
pytest tests/
```

`MetaTrader5` is Windows-only and is only required for live data pull / execution;
all other modules run cross-platform and are covered by synthetic-data tests.

## Metric gates (backtest/metrics.py)

PF >= 1.5, Sharpe >= 0.75, MaxDD <= 20%, >= 200 trades, meta PR-AUC > baseline,
OOS/IS Sharpe ratio > 0.7. See the build spec for the full rationale.
