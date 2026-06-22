"""Walk-forward windows: train (tune) -> test (locked OOS) -> roll forward."""
from dataclasses import dataclass

import pandas as pd
from dateutil.relativedelta import relativedelta


@dataclass
class WFWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_windows(index_start, index_end, train_mo=24, test_mo=6, step_mo=6):
    windows = []
    train_start = pd.Timestamp(index_start)
    while True:
        train_end = train_start + relativedelta(months=train_mo)
        test_start = train_end
        test_end = test_start + relativedelta(months=test_mo)
        if test_end > pd.Timestamp(index_end):
            break
        windows.append(WFWindow(train_start, train_end, test_start, test_end))
        train_start = train_start + relativedelta(months=step_mo)
    return windows


def run_walkforward(df, train_fn, test_fn, train_mo=24, test_mo=6, step_mo=6):
    """train_fn(train_df) -> fitted artifact; test_fn(artifact, test_df) -> metrics dict."""
    windows = make_windows(df.index[0], df.index[-1], train_mo, test_mo, step_mo)
    results = []
    for w in windows:
        train_df = df.loc[w.train_start : w.train_end]
        test_df = df.loc[w.test_start : w.test_end]
        artifact = train_fn(train_df)
        metrics = test_fn(artifact, test_df)
        metrics["window"] = w
        results.append(metrics)
    return results
