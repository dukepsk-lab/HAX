"""Triple-barrier labeling using M1 intrabar resolution (real OHLC, not HA)."""
import pandas as pd


def triple_barrier(close, m1, events, atr, pt=2.0, sl=1.5, max_h=12):
    """events: DataFrame indexed by signal time with column 'side' (+1/-1)."""
    rows = []
    for t0, side in events.side.items():
        i0 = close.index.get_loc(t0)
        entry, a = close.iloc[i0], atr.iloc[i0]
        up, dn = entry + side * pt * a, entry - side * sl * a
        t_end = close.index[min(i0 + max_h, len(close) - 1)]
        seg = m1.loc[t0:t_end]
        label, t1 = 0, t_end
        for ts, bar in seg.iterrows():
            hit_up = bar.high >= up if side > 0 else bar.low <= up
            hit_dn = bar.low <= dn if side > 0 else bar.high >= dn
            if hit_up:
                label, t1 = 1, ts
                break
            if hit_dn:
                label, t1 = 0, ts
                break
        rows.append((t0, label, t1))
    return pd.DataFrame(rows, columns=["t0", "label", "t1"]).set_index("t0")


def sample_uniqueness_weights(t1, index):
    """1/concurrency weighting (AFML): how many labels are active at each bar."""
    concurrency = pd.Series(0.0, index=index)
    for t0, t1_val in t1.items():
        concurrency.loc[t0:t1_val] += 1
    weights = pd.Series(index=t1.index, dtype=float)
    for t0, t1_val in t1.items():
        seg = concurrency.loc[t0:t1_val]
        weights.loc[t0] = (1.0 / seg).mean() if len(seg) else 1.0
    return weights
