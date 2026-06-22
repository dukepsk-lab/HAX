"""Meta-label model: train/predict + probability-to-size conversion."""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from meta.cv import PurgedKFold


def train_meta(X, y, t1, weights, C=0.5):
    """Trains on the full set; PurgedKFold is used separately for CV/model selection."""
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
    model.fit(X, y, sample_weight=weights)
    return model


def cross_val_pr_auc(X, y, t1, weights, C=0.5, n_splits=5, embargo_pct=0.01):
    cv = PurgedKFold(n_splits, t1=t1, embargo_pct=embargo_pct)
    scores = []
    for train_idx, test_idx in cv.split(X):
        if len(train_idx) == 0 or y.iloc[train_idx].nunique() < 2:
            continue
        model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        model.fit(X.iloc[train_idx], y.iloc[train_idx], sample_weight=weights.iloc[train_idx])
        p = model.predict_proba(X.iloc[test_idx])[:, 1]
        scores.append(average_precision_score(y.iloc[test_idx], p))
    return scores


def position_size(equity, entry, stop, p_win, point_value, risk_pct=0.0075, p_floor=0.55, cap=1.0):
    if p_win < p_floor:
        return 0.0
    risk = equity * risk_pct
    base = risk / (abs(entry - stop) * point_value)
    scale = min((p_win - p_floor) / (1 - p_floor), cap)
    return base * scale
