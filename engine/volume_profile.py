"""POC / VAH / VAL via M1 aggregation."""
import numpy as np


def volume_profile(m1, n_bins=50, va_pct=0.70):
    tp = (m1.high + m1.low + m1.close) / 3.0
    bins = np.linspace(tp.min(), tp.max(), n_bins + 1)
    idx = np.clip(np.digitize(tp, bins) - 1, 0, n_bins - 1)
    vol = np.zeros(n_bins)
    np.add.at(vol, idx, m1.volume.to_numpy())
    poc_i = vol.argmax()
    poc = (bins[poc_i] + bins[poc_i + 1]) / 2
    target = vol.sum() * va_pct
    lo = hi = poc_i
    acc = vol[poc_i]
    while acc < target and (lo > 0 or hi < n_bins - 1):
        left = vol[lo - 1] if lo > 0 else -1
        right = vol[hi + 1] if hi < n_bins - 1 else -1
        if right >= left:
            hi += 1
            acc += vol[hi]
        else:
            lo -= 1
            acc += vol[lo]
    return dict(poc=poc, val=bins[lo], vah=bins[hi + 1])


def rolling_profile(m1, h4_index, bars_back=20, n_bins=50, va_pct=0.70):
    """Developing volume profile per H4 bar, aggregating the trailing M1 window."""
    out = []
    for i, t in enumerate(h4_index):
        if i < bars_back:
            out.append(dict(poc=np.nan, val=np.nan, vah=np.nan))
            continue
        t0 = h4_index[i - bars_back]
        seg = m1.loc[t0:t]
        if len(seg) == 0:
            out.append(dict(poc=np.nan, val=np.nan, vah=np.nan))
            continue
        out.append(volume_profile(seg, n_bins=n_bins, va_pct=va_pct))
    import pandas as pd

    return pd.DataFrame(out, index=h4_index)
