import numpy as np

from engine import indicators as ind


def test_heikin_ashi_shape(synthetic_h4):
    ha = ind.heikin_ashi(synthetic_h4)
    assert len(ha) == len(synthetic_h4)
    assert (ha.ha_high >= ha.ha_low).all()
    assert (ha.ha_high >= ha.ha_open).all()
    assert (ha.ha_high >= ha.ha_close).all()


def test_ha_open_recursive_seed(synthetic_h4):
    ha = ind.heikin_ashi(synthetic_h4)
    expected_seed = (synthetic_h4.open.iloc[0] + synthetic_h4.close.iloc[0]) / 2.0
    assert np.isclose(ha.ha_open.iloc[0], expected_seed)


def test_rolling_vwap_bands_ordering(synthetic_h4):
    bands = ind.rolling_vwap(synthetic_h4, window=20)
    valid = bands.dropna()
    assert (valid.up3 >= valid.up2).all()
    assert (valid.up2 >= valid.up1).all()
    assert (valid.up1 >= valid.vwap).all()
    assert (valid.vwap >= valid.dn1).all()


def test_atr_positive(synthetic_h4):
    a = ind.atr(synthetic_h4)
    assert (a.dropna() >= 0).all()


def test_adx_manual_range(synthetic_h4):
    a = ind._adx_manual(synthetic_h4)
    valid = a.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()
