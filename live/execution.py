"""Order submission + real-H/L chandelier trailing stops."""
try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


def execute(symbol, side, lots, sl, tp, deviation=20):
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lots,
        "type": mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL,
        "sl": sl,
        "tp": tp,
        "deviation": deviation,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    return mt5.order_send(req)


def chandelier_stop(m1, position, k=3.0, atr_value=None):
    """Stop = best real H/L since entry - k*ATR. atr_value must come from real OHLC ATR."""
    if atr_value is None:
        raise ValueError("atr_value is required (real-OHLC ATR, never HA)")
    seg = m1.loc[position.time_setup if hasattr(position, "time_setup") else m1.index[0] :]
    if position.type == 0:  # buy
        best_high = seg.high.max()
        return best_high - k * atr_value
    best_low = seg.low.min()
    return best_low + k * atr_value


def manage_trailing_stops(symbol, m1, atr_value, k=3.0):
    for p in mt5.positions_get(symbol=symbol):
        new_sl = chandelier_stop(m1, p, k=k, atr_value=atr_value)
        if (p.type == 0 and new_sl > p.sl) or (p.type == 1 and new_sl < p.sl):
            mt5.order_send({"action": mt5.TRADE_ACTION_SLTP, "position": p.ticket, "sl": new_sl})
