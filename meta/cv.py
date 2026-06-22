"""PurgedKFold + embargo (AFML): prevents leakage from overlapping label windows."""
import numpy as np


class PurgedKFold:
    """Label windows overlap across samples -> standard CV leaks. Purge overlap + embargo."""

    def __init__(self, n_splits=5, t1=None, embargo_pct=0.01):
        self.n = n_splits
        self.t1 = t1
        self.emb = embargo_pct

    def split(self, X):
        idx = np.arange(len(X))
        emb = int(len(X) * self.emb)
        for fold in np.array_split(idx, self.n):
            t0, t1 = X.index[fold[0]], self.t1.iloc[fold[-1]]
            ok = (self.t1.loc[X.index] <= t0) | (X.index >= t1)
            train = idx[ok.values]
            train = train[(train < fold[0] - emb) | (train > fold[-1] + emb)]
            yield train, fold

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n
