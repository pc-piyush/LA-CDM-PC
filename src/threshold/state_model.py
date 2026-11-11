"""Calibrated statistical model of the patient's state: p(diagnosis | history + revealed tests).

A multinomial logistic regression trained on masked copies of each training patient, so it
can score any subset of revealed tests, then temperature-scaled on the validation split.
"""

from __future__ import annotations

import random

import joblib
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression

from src.threshold.common import PatientRecord
from src.threshold.features import Featurizer, PatientFeatures


def sample_subsets(available: list[str], k: int, rng: random.Random) -> list[frozenset]:
    """Empty set, full set, and k-2 random subsets with varying density."""
    subs = [frozenset(), frozenset(available)]
    for _ in range(max(0, k - 2)):
        q = rng.uniform(0.1, 0.9)
        subs.append(frozenset(t for t in available if rng.random() < q))
    return subs


def build_rows(feat: Featurizer, records: list[PatientRecord], classes: list[str], k: int, seed: int):
    rng = random.Random(seed)
    rows, ys, pids = [], [], []
    for r in records:
        pf = feat.patient(r)
        for s in sample_subsets(sorted(pf.available), k, rng):
            rows.append(feat.vector(pf, s))
            ys.append(classes.index(r.label))
            pids.append(r.patient_id)
    return sp.vstack(rows, format="csr"), np.array(ys), pids


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    lp = log_softmax(logits / T, axis=1)
    return float(-lp[np.arange(len(y)), y].mean())


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(out)


class StateModel:
    def __init__(self, featurizer: Featurizer, classes: list[str]):
        self.feat = featurizer
        self.classes = list(classes)
        self.clf = None
        self.T = 1.0
        self.C = None
        self.report = {}

    # ---------------- training ----------------
    def fit(self, train: list[PatientRecord], val: list[PatientRecord], c_grid, k: int, seed: int,
            log=print) -> "StateModel":
        Xtr, ytr, _ = build_rows(self.feat, train, self.classes, k, seed)
        Xva, yva, _ = build_rows(self.feat, val, self.classes, k, seed + 1)
        log(f"[state-model] train rows {Xtr.shape}, val rows {Xva.shape}")
        best = None
        for C in c_grid:
            clf = LogisticRegression(C=C, max_iter=3000)
            clf.fit(Xtr, ytr)
            score = nll(clf.decision_function(Xva), yva)
            log(f"[state-model] C={C}: val NLL={score:.4f}")
            if best is None or score < best[0]:
                best = (score, C, clf)
        _, self.C, self.clf = best
        logits = self.clf.decision_function(Xva)
        res = minimize_scalar(lambda t: nll(logits, yva, t), bounds=(0.05, 10.0), method="bounded")
        self.T = float(res.x)
        p_raw, p_cal = softmax(logits, axis=1), softmax(logits / self.T, axis=1)
        self.report = {
            "C": self.C, "temperature": self.T,
            "val_nll_raw": nll(logits, yva), "val_nll_cal": nll(logits, yva, self.T),
            "val_ece_raw": ece(p_raw, yva), "val_ece_cal": ece(p_cal, yva),
            "val_acc": float((p_cal.argmax(1) == yva).mean()),
        }
        log(f"[state-model] picked C={self.C}, T={self.T:.3f}, {self.report}")
        return self

    def fit_uncalibrated(self, train: list[PatientRecord], C: float, k: int, seed: int) -> "StateModel":
        """Used for cross-fitting in the test-parameter step (same C, no calibration)."""
        X, y, _ = build_rows(self.feat, train, self.classes, k, seed)
        self.clf = LogisticRegression(C=C, max_iter=3000).fit(X, y)
        self.C, self.T = C, 1.0
        return self

    # ---------------- inference ----------------
    def proba_rows(self, X: sp.csr_matrix) -> np.ndarray:
        return softmax(self.clf.decision_function(X) / self.T, axis=1)

    def proba(self, pf: PatientFeatures, revealed) -> np.ndarray:
        return self.proba_rows(self.feat.vector(pf, revealed))[0]

    # ---------------- persistence ----------------
    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "StateModel":
        return joblib.load(path)
