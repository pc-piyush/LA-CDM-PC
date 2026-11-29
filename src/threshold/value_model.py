"""Test-value model V(state, test): how much a test is expected to change the patient-state estimate.

The realized information of a test is KL(p_after || p_before), where p is the calibrated state model's
probability of each diagnosis. It needs the test result, so it is not known when the test is chosen.
V regresses the realized KL on what *is* known at that moment (the current estimate, which tests are
already revealed, and which test is being considered), so V is the expected information of the test.

Fitted by scripts/threshold/s08_fit_value_model.py on the training split only. Used by the S3 state
format (ranking the remaining tests) and, later, by a cost-aware reward.
"""

from __future__ import annotations

import joblib
import numpy as np


def kl(p_after: np.ndarray, p_before: np.ndarray, eps: float = 1e-9) -> float:
    pa = np.clip(p_after, eps, 1.0)
    pb = np.clip(p_before, eps, 1.0)
    return float(np.sum(pa * np.log(pa / pb)))


def entropy(p: np.ndarray, eps: float = 1e-9) -> float:
    q = np.clip(p, eps, 1.0)
    return float(-np.sum(q * np.log(q)))


class TestValueModel:
    """Small gradient-boosted regressor on [p_before, entropy, revealed one-hot, candidate one-hot]."""

    def __init__(self, tests: list[str], classes: list[str]):
        self.tests = list(tests)          # original test names, in featurizer order
        self.classes = list(classes)
        self._idx = {t.lower(): i for i, t in enumerate(self.tests)}
        self.reg = None
        self.report: dict = {}

    def features(self, p_before: np.ndarray, revealed, candidate: str) -> np.ndarray:
        rev = np.zeros(len(self.tests))
        for t in revealed:
            i = self._idx.get(t.lower())
            if i is not None:
                rev[i] = 1.0
        cand = np.zeros(len(self.tests))
        cand[self._idx[candidate.lower()]] = 1.0
        return np.concatenate([np.asarray(p_before, dtype=float), [entropy(p_before)], rev, cand])

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "TestValueModel":
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                 min_samples_leaf=40, l2_regularization=1.0,
                                                 random_state=seed)
        self.reg.fit(X, y)
        return self

    def predict_rows(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(self.reg.predict(X), 0.0)

    def rank(self, p_before: np.ndarray, revealed, candidates: list[str]) -> list[tuple[str, float]]:
        """Candidates sorted by expected information, highest first."""
        cands = [c for c in candidates if c.lower() in self._idx]
        if not cands:
            return []
        X = np.stack([self.features(p_before, revealed, c) for c in cands])
        v = self.predict_rows(X)
        order = np.argsort(-v)
        return [(cands[i], float(v[i])) for i in order]

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "TestValueModel":
        return joblib.load(path)
