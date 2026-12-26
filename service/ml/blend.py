import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class Blend(ClassifierMixin, BaseEstimator):
    def __init__(self, models):
        self.models = list(models)
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None, **params):
        return self

    def predict_proba(self, X):
        acc = np.zeros((len(X), 2), np.float64)
        for m in self.models:
            acc += m.predict_proba(X)
        return acc / len(self.models)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def set_params(self, **kw):
        for m in self.models:
            if hasattr(m, "set_params"):
                try:
                    m.set_params(**kw)
                except Exception:
                    pass
        return self

class Calibrated:
    """Ансамбль + изотоническая калибровка, обученная на OOF-прогнозах train."""
    def __init__(self, estimator, iso):
        self.estimator, self.iso = estimator, iso

    def predict_proba(self, X):
        p = self.iso.predict(self.estimator.predict_proba(X)[:, 1])
        return np.column_stack([1 - p, p])
