"""Pauker-Kassirer test / test-treat thresholds and the per-test "is ordering justified" check.

With sensitivity s, false-positive rate f = 1 - specificity, harm ratio h = H/N (N = 1) and
test harm T in the same units:

    P_t  = (f * h + T) / (s + f * h)              below this, testing is not worth it
    P_tt = ((1 - f) * h - T) / ((1 - f) * h + (1 - s))   above this, act without testing

A test is justified for disease d when P_t(d) <= p(d) <= P_tt(d). If P_t >= P_tt the test
cannot change management for d (window empty).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pk_thresholds(sens: float, spec: float, harm_ratio: float, test_harm: float) -> tuple[float, float]:
    f = 1.0 - spec
    h, T = harm_ratio, test_harm
    p_t = (f * h + T) / (sens + f * h) if (sens + f * h) > 0 else 1.0
    denom = (1.0 - f) * h + (1.0 - sens)
    p_tt = ((1.0 - f) * h - T) / denom if denom > 0 else 0.0
    return float(np.clip(p_t, 0.0, 1.0)), float(np.clip(p_tt, 0.0, 1.0))


def build_threshold_table(test_params: pd.DataFrame, params: dict, multiplier: float = 1.0) -> pd.DataFrame:
    th = params["thresholds"]
    rows = []
    for _, r in test_params.iterrows():
        test, d = r["test"], r["disease"]
        h = th["harm_ratio"][d] * multiplier
        T = th["cost_utility_scale"] * abs(th["test_cost"][test.lower()])
        p_t, p_tt = pk_thresholds(r["sens"], r["spec"], h, T)
        rows.append({"test": test, "disease": d, "sens": r["sens"], "spec": r["spec"],
                     "harm_ratio": h, "test_harm": T, "p_t": p_t, "p_tt": p_tt,
                     "window_empty": p_t >= p_tt})
    return pd.DataFrame(rows)


class ThresholdTable:
    """Fast lookup: (test, disease) -> (P_t, P_tt)."""

    def __init__(self, table: pd.DataFrame, classes: list[str]):
        self.classes = list(classes)
        self.lo, self.hi = {}, {}
        for _, r in table.iterrows():
            key = str(r["test"]).lower()
            j = self.classes.index(r["disease"])
            self.lo.setdefault(key, np.ones(len(classes)))[j] = r["p_t"]
            self.hi.setdefault(key, np.zeros(len(classes)))[j] = r["p_tt"]

    def justified(self, test: str, p: np.ndarray, rule: str = "any") -> bool:
        key = test.lower()
        if key not in self.lo:
            return False
        lo, hi = self.lo[key], self.hi[key]
        if rule == "top":
            j = int(np.argmax(p))
            return bool(lo[j] <= p[j] <= hi[j])
        if rule == "any":
            return bool(np.any((lo <= p) & (p <= hi)))
        raise ValueError(f"unknown rule {rule!r} (use 'any' or 'top')")
