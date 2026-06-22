"""APScheduler live loop: on H4 bar close -> indicators -> regime -> router -> meta -> execute."""
import pickle
from datetime import datetime, timedelta

import yaml
from apscheduler.schedulers.blocking import BlockingScheduler

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

from data.ingest import pull_all
from engine import indicators as ind, orderflow, regime, volume_profile as vp
from live.alerts import alert_telegram
from live.execution import execute, manage_trailing_stops
from meta.model import position_size
from strategy import router

CONFIG_PATH = "config/params.yaml"


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def load_meta_model(path="meta/model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def compute_indicators(h4, m1, ticks, cfg):
    ha = ind.heikin_ashi(h4)
    atr = ind.atr(h4, period=cfg["atr"]["period"])
    feats = ind.ha_features(ha, atr)
    bands = ind.rolling_vwap(h4, window=cfg["vwap"]["window"], n_std=tuple(cfg["vwap"]["n_std"]))
    slope = ind.vwap_slope(bands.vwap)
    adx = ind.adx(h4, period=cfg["adx"]["period"])
    profile = vp.volume_profile(m1)
    cvd_series = orderflow.cvd_fx_proxy(ticks)
    cvd_h4 = orderflow.cvd_to_h4(cvd_series, h4.index)
    cvd_slope = cvd_h4.diff()

    row = h4.iloc[-1].copy()
    row["vwap"] = bands.vwap.iloc[-1]
    for k in cfg["vwap"]["n_std"]:
        row[f"up{k}"] = bands[f"up{k}"].iloc[-1]
        row[f"dn{k}"] = bands[f"dn{k}"].iloc[-1]
    row["vwap_slope"] = slope.iloc[-1]
    row["adx"] = adx.iloc[-1]
    row["atr"] = atr.iloc[-1]
    row["poc"] = profile["poc"]
    row["cvd_slope"] = cvd_slope.iloc[-1]
    row["flip_up"] = feats.flip_up.iloc[-1]
    row["flip_down"] = feats.flip_down.iloc[-1]
    row["strong_bull"] = feats.strong_bull.iloc[-1]
    row["strong_bear"] = feats.strong_bear.iloc[-1]
    row["streak"] = feats.streak.iloc[-1]
    row["body_atr"] = feats.body_atr.iloc[-1]
    row["bars_above"] = (h4.close > bands.vwap).tail(5).sum()
    reg = regime.classify(row.adx, row.vwap_slope, cfg["adx"]["trend"], cfg["adx"]["range"])
    return row, reg, atr


def equity():
    acc = mt5.account_info()
    return acc.balance if acc else 0.0


def make_on_bar_close(cfg, meta_model):
    symbol = cfg["symbol"]
    weights = cfg["confluence"]["weights"]
    thresholds = {
        "s1": cfg["confluence"]["s1_threshold"],
        "s2": cfg["confluence"]["s2_threshold"],
        "s3": cfg["confluence"]["s3_threshold"],
    }

    def on_bar_close():
        end = datetime.utcnow()
        start = end - timedelta(days=400)
        h4, m1, ticks = pull_all(symbol, start, end, use_cache=False)
        row, reg, atr = compute_indicators(h4, m1, ticks, cfg)
        strat, side, score = router.route(row, reg, weights, thresholds)

        if side != 0:
            entry_est = h4.close.iloc[-1]
            stop_est = entry_est - side * cfg["atr"]["trail_k"] * row.atr
            target_est = entry_est + side * cfg["barriers"]["pt"] * row.atr
            from meta.features import build_features

            feats = build_features(
                {
                    "close": row.close,
                    "vwap": row.vwap,
                    "sigma": (row.up1 - row.vwap) if "up1" in row else None,
                    "vwap_slope": row.vwap_slope,
                    "adx": row.adx,
                    "atr_pct": getattr(row, "atr_pct", 0.0),
                    "streak": row.streak,
                    "body_atr": row.body_atr,
                    "poc": row.poc,
                    "atr": row.atr,
                    "cvd_slope": row.cvd_slope,
                },
                score,
            )
            p = meta_model.predict_proba(feats.values.reshape(1, -1))[0, 1]
            if p >= cfg["risk"]["p_floor"]:
                size = position_size(
                    equity(),
                    entry_est,
                    stop_est,
                    p,
                    cfg["point_value"],
                    risk_pct=cfg["risk"]["pct"],
                    p_floor=cfg["risk"]["p_floor"],
                    cap=cfg["risk"]["size_cap"],
                )
                if size > 0:
                    execute(symbol, side, size, sl=stop_est, tp=target_est)
                    alert_telegram(side, score, p, size, symbol=symbol)

        manage_trailing_stops(symbol, m1, row.atr, k=cfg["atr"]["trail_k"])

    return on_bar_close


def run():
    cfg = load_config()
    meta_model = load_meta_model()
    sched = BlockingScheduler(timezone="Etc/UTC")
    sched.add_job(make_on_bar_close(cfg, meta_model), "cron", hour="0,4,8,12,16,20", minute=1)
    sched.start()


if __name__ == "__main__":
    run()
