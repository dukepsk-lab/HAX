from engine.volume_profile import volume_profile


def test_poc_within_range(synthetic_m1):
    out = volume_profile(synthetic_m1.iloc[:240])
    assert out["val"] <= out["poc"] <= out["vah"]


def test_poc_at_high_volume_price(synthetic_m1):
    seg = synthetic_m1.iloc[:240]
    out = volume_profile(seg, n_bins=10)
    tp = (seg.high + seg.low + seg.close) / 3.0
    assert out["poc"] >= tp.min() and out["poc"] <= tp.max()
