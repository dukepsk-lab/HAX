"""Performance metric gates: PF, Sharpe, MaxDD, sample size, PR-AUC/lift."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def profit_factor(trades):
    gains = trades.loc[trades.pnl > 0, "pnl"].sum()
    losses = -trades.loc[trades.pnl < 0, "pnl"].sum()
    return gains / losses if losses > 0 else np.inf


def sharpe(trades, periods_per_year=6 * 252 / 4):
    """Default assumes H4 bars (~6/day) annualization; pass trade-level returns."""
    r = trades.pnl
    if r.std() == 0 or len(r) == 0:
        return 0.0
    return (r.mean() / r.std()) * np.sqrt(periods_per_year)


def max_drawdown(trades):
    equity = trades.pnl.cumsum()
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0, np.nan).abs()
    return dd.min() if len(dd) else 0.0


def pr_auc(y_true, y_prob):
    return average_precision_score(y_true, y_prob)


def lift(y_true, y_prob, top_pct=0.2):
    n = max(1, int(len(y_prob) * top_pct))
    order = np.argsort(-np.asarray(y_prob))
    top_idx = order[:n]
    base_rate = np.mean(y_true)
    top_rate = np.mean(np.asarray(y_true)[top_idx])
    return top_rate / base_rate if base_rate > 0 else np.nan


def gate_report(trades, y_true=None, y_prob=None, oos_sharpe=None, is_sharpe=None):
    report = {
        "profit_factor": profit_factor(trades),
        "sharpe": sharpe(trades),
        "max_drawdown": max_drawdown(trades),
        "n_trades": len(trades),
        "pass_pf": profit_factor(trades) >= 1.5,
        "pass_sharpe": sharpe(trades) >= 0.75,
        "pass_dd": max_drawdown(trades) >= -0.20,
        "pass_n": len(trades) >= 200,
    }
    if y_true is not None and y_prob is not None:
        baseline = max(np.mean(y_true), 1 - np.mean(y_true))
        report["pr_auc"] = pr_auc(y_true, y_prob)
        report["lift"] = lift(y_true, y_prob)
        report["pass_pr_auc"] = report["pr_auc"] > baseline
    if oos_sharpe is not None and is_sharpe is not None and is_sharpe != 0:
        ratio = oos_sharpe / is_sharpe
        report["oos_is_sharpe_ratio"] = ratio
        report["pass_oos_ratio"] = ratio > 0.7
    return report
