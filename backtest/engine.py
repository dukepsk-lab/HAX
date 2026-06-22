"""Real-OHLC fill engine. Rule #1: HA is signal-only, never used for fill/stop/trail."""
import numpy as np
import pandas as pd


class Position:
    def __init__(self, side, entry, size, sl, tp):
        self.side, self.entry, self.size = side, entry, size
        self.sl, self.tp = sl, tp
        self.entry_time = None

    def hit_stop(self, high, low):
        return low <= self.sl if self.side > 0 else high >= self.sl

    def hit_target(self, high, low):
        return high >= self.tp if self.side > 0 else low <= self.tp

    def update_trailing(self, high, low, k, atr):
        ref = high if self.side > 0 else low
        candidate = ref - self.side * k * atr
        if self.side > 0 and candidate > self.sl:
            self.sl = candidate
        elif self.side < 0 and candidate < self.sl:
            self.sl = candidate

    def close(self, ts, fill_price, commission, point_value):
        pnl = self.side * (fill_price - self.entry) * self.size * point_value - commission
        return {
            "entry_time": self.entry_time,
            "exit_time": ts,
            "side": self.side,
            "entry": self.entry,
            "exit": fill_price,
            "size": self.size,
            "pnl": pnl,
        }


def backtest(h4, m1, signals, slippage_pts, commission, point_value, trail_k=3.0, atr=None):
    """signals: DataFrame aligned to h4.index with cols side, size, sl, tp.
    Fill = NEXT H4 open + slippage. SL/TP/trailing decided on M1 intrabar real H/L."""
    trades, pos = [], None
    for i in range(len(h4) - 1):
        nxt = h4.iloc[i + 1]
        nxt_time = h4.index[i + 1]
        seg_end = h4.index[min(i + 2, len(h4) - 1)]

        if pos is not None:
            seg = m1.loc[nxt_time:seg_end]
            for ts, mb in seg.iterrows():
                if pos.hit_stop(mb.high, mb.low):
                    trades.append(pos.close(ts, pos.sl, commission, point_value))
                    pos = None
                    break
                if pos.hit_target(mb.high, mb.low):
                    trades.append(pos.close(ts, pos.tp, commission, point_value))
                    pos = None
                    break
                if atr is not None and ts in atr.index:
                    pos.update_trailing(mb.high, mb.low, trail_k, atr.loc[ts])

        if pos is None and signals.side.iloc[i] != 0:
            side = signals.side.iloc[i]
            fill = nxt.open + np.sign(side) * slippage_pts * point_value
            pos = Position(side, fill, signals["size"].iloc[i], signals.sl.iloc[i], signals.tp.iloc[i])
            pos.entry_time = nxt_time

    return pd.DataFrame(trades)
