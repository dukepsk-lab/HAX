import pandas as pd

from engine.indicators import atr
from meta.labeling import sample_uniqueness_weights, triple_barrier


def test_triple_barrier_hits_target(synthetic_h4, synthetic_m1):
    a = atr(synthetic_h4)
    events = pd.DataFrame({"side": [1]}, index=[synthetic_h4.index[50]])
    out = triple_barrier(synthetic_h4.close, synthetic_m1, events, a, pt=2.0, sl=1.5, max_h=12)
    assert set(out.columns) == {"label", "t1"}
    assert out.label.iloc[0] in (0, 1)
    assert out.t1.iloc[0] >= events.index[0]


def test_sample_uniqueness_weights_bounded():
    t1 = pd.Series(
        pd.to_datetime(["2023-01-02", "2023-01-03", "2023-01-04"]),
        index=pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02"]),
    )
    w = sample_uniqueness_weights(t1, pd.date_range("2023-01-01", "2023-01-04", freq="D"))
    assert (w > 0).all() and (w <= 1).all()
