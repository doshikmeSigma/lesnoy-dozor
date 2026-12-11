import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.n_features_in_ = X.shape[1]
        keep = [np.unique(X[np.isfinite(X[:, j]), j]).size >= 2 for j in range(X.shape[1])]
        self.keep_ = np.array(keep)
        if not self.keep_.any():
            self.keep_ = np.ones(X.shape[1], bool)
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, self.keep_]


def make_gb(params):
    p = dict(params)
    try:
        return make_pipeline(DropConstant(), HistGradientBoostingClassifier(**p))
    except TypeError:
        p.pop("class_weight", None)
        return make_pipeline(DropConstant(), HistGradientBoostingClassifier(**p))