from engine.regime import classify


def test_trend_up():
    assert classify(30, 1) == "TREND_UP"


def test_trend_dn():
    assert classify(30, -1) == "TREND_DN"


def test_range():
    assert classify(15, 1) == "RANGE"


def test_flat_transition_zone():
    assert classify(22, 1) == "FLAT"
