"""State-dependent rewards for LA-CDM's decision agent.

All three classes follow LA-CDM's reward interface: they are called once per GRPO batch with
the dataset columns (patient_id, patient_history, condition, test_results) and the environment
outputs (provided_tests in request order, diagnosis, invalid), and return one float per trajectory.

ThresholdTestReward      per requested test: + if the patient's probability (from the calibrated
                         state model, given the tests already revealed) sits inside the test's
                         Pauker-Kassirer window, - if outside; optional penalty for stopping while a
                         still-available test was justified.
SeverityDiagnosisReward  correct diagnosis +1; a miss costs more for more severe patients.
PotentialShapingReward   Phi(final) - Phi(initial), Phi = log p(true dx | revealed). With LA-CDM's
                         one-advantage-per-trajectory GRPO this telescoped sum is what the per-step
                         shaping adds up to (gamma = 1).

Artifacts come from scripts/threshold/s01-s03 and are loaded once per process.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from src.threshold.common import PatientRecord, read_table
from src.threshold.state_model import StateModel
from src.threshold.thresholds import ThresholdTable

_CONTEXTS: dict[str, "_Context"] = {}


class _Context:
    """Shared, cached artifacts and per-patient state-model predictions."""

    def __init__(self, artifacts_dir: str):
        self.dir = os.environ.get("THRESHOLD_ARTIFACTS_DIR") or artifacts_dir
        self.model = StateModel.load(os.path.join(self.dir, "state_model.joblib"))
        self.classes = self.model.classes
        self._thresholds: dict[str, ThresholdTable] = {}
        self._severity = None
        self._pf: dict[str, object] = {}
        self._p: dict[tuple, np.ndarray] = {}

    @staticmethod
    def get(artifacts_dir: str) -> "_Context":
        # hpg/exp_*.sh exports THRESHOLD_ARTIFACTS_DIR so each experiment reads its own artifacts
        artifacts_dir = os.environ.get("THRESHOLD_ARTIFACTS_DIR") or artifacts_dir
        key = os.path.abspath(artifacts_dir)
        if key not in _CONTEXTS:
            _CONTEXTS[key] = _Context(artifacts_dir)
        return _CONTEXTS[key]

    def thresholds(self, filename: str) -> ThresholdTable:
        if filename not in self._thresholds:
            self._thresholds[filename] = ThresholdTable(read_table(os.path.join(self.dir, filename)), self.classes)
        return self._thresholds[filename]

    def severity(self, filename: str) -> dict[str, int]:
        if self._severity is None:
            df = read_table(os.path.join(self.dir, filename))
            self._severity = {str(p): int(s) for p, s in zip(df.patient_id, df.severity)}
        return self._severity

    def proba(self, pid, history, test_results, revealed) -> np.ndarray:
        pid = str(pid)
        key = (pid, frozenset(revealed))
        if key not in self._p:
            if pid not in self._pf:
                rec = PatientRecord(pid, str(history), "", dict(test_results))
                self._pf[pid] = self.model.feat.patient(rec)
            self._p[key] = self.model.proba(self._pf[pid], revealed)
        return self._p[key]


def _original_names(test_results: dict, lowered: list[str]) -> list[str]:
    lut = {k.lower(): k for k in test_results}
    return [lut.get(t.lower(), t) for t in lowered]


class ThresholdTestReward:
    __name__ = "ThresholdTestReward"

    def __init__(self, artifacts_dir: str = "artifacts/threshold", thresholds_file: str = "thresholds.psv",
                 rule: str = "any", justified_reward: float = 0.05, unjustified_reward: float = -0.05,
                 premature_stop_reward: float = -0.1) -> None:
        self.ctx = _Context.get(artifacts_dir)
        self.table = self.ctx.thresholds(thresholds_file)
        self.rule = rule
        self.justified_reward = justified_reward
        self.unjustified_reward = unjustified_reward
        self.premature_stop_reward = premature_stop_reward

    def score(self, patient_id, patient_history, test_results, provided_tests, diagnosis) -> dict:
        """Per-trajectory details (also used by the offline replay and evaluation scripts)."""
        ordered = _original_names(test_results, provided_tests)
        revealed, steps, total = set(), [], 0.0
        for t in ordered:
            p = self.ctx.proba(patient_id, patient_history, test_results, revealed)
            ok = self.table.justified(t, p, self.rule)
            total += self.justified_reward if ok else self.unjustified_reward
            steps.append({"test": t, "p": p.round(4).tolist(), "justified": ok})
            revealed.add(t)
        premature = False
        if diagnosis is not None and self.premature_stop_reward:
            p = self.ctx.proba(patient_id, patient_history, test_results, revealed)
            available = [k for k, v in test_results.items()
                         if isinstance(v, str) and v != "not available.\n" and k not in revealed]
            premature = any(self.table.justified(t, p, self.rule) for t in available)
            if premature:
                total += self.premature_stop_reward
        return {"reward": total, "steps": steps, "premature_stop": premature,
                "n_justified": sum(s["justified"] for s in steps), "n_tests": len(steps)}

    def __call__(self, prompts, completions, patient_id, patient_history, test_results,
                 provided_tests, diagnosis, **kwargs) -> list[float]:
        return [self.score(pid, h, tr, pt, dx)["reward"]
                for pid, h, tr, pt, dx in zip(patient_id, patient_history, test_results, provided_tests, diagnosis)]


class SeverityDiagnosisReward:
    __name__ = "SeverityDiagnosisReward"

    def __init__(self, artifacts_dir: str = "artifacts/threshold", severity_file: str = "severity.psv",
                 correct_reward: float = 1.0, miss_reward: float = -0.5, undiagnosed_reward: float | None = None,
                 weights: dict | None = None, use_severity: bool = True) -> None:
        self.ctx = _Context.get(artifacts_dir)
        self.sev = self.ctx.severity(severity_file) if use_severity else {}
        self.correct_reward = correct_reward
        self.miss_reward = miss_reward
        self.undiagnosed_reward = miss_reward if undiagnosed_reward is None else undiagnosed_reward
        self.weights = {int(k): float(v) for k, v in (weights or {0: 1.0, 1: 1.5, 2: 2.0}).items()}
        self.use_severity = use_severity
        self._warned = False

    def weight(self, patient_id) -> float:
        if not self.use_severity:
            return 1.0
        lvl = self.sev.get(str(patient_id))
        if lvl is None:
            if not self._warned:
                warnings.warn(f"no severity for patient {patient_id}; using level 0 (warned once)")
                self._warned = True
            lvl = 0
        return self.weights[lvl]

    def __call__(self, prompts, completions, patient_id, condition, diagnosis, **kwargs) -> list[float]:
        out = []
        for pid, y, dx in zip(patient_id, condition, diagnosis):
            if dx is not None and dx.lower() == str(y).lower():
                out.append(self.correct_reward)
            elif dx is None:
                out.append(self.undiagnosed_reward * self.weight(pid))
            else:
                out.append(self.miss_reward * self.weight(pid))
        return out


class PotentialShapingReward:
    __name__ = "PotentialShapingReward"

    def __init__(self, artifacts_dir: str = "artifacts/threshold", scale: float = 0.2, floor: float = 0.01) -> None:
        self.ctx = _Context.get(artifacts_dir)
        self.scale = scale
        self.floor = floor

    def phi(self, pid, history, test_results, revealed, label) -> float:
        p = self.ctx.proba(pid, history, test_results, revealed)
        return float(np.log(max(p[self.ctx.classes.index(str(label).lower())], self.floor)))

    def __call__(self, prompts, completions, patient_id, patient_history, test_results, condition,
                 provided_tests, **kwargs) -> list[float]:
        out = []
        for pid, h, tr, y, pt in zip(patient_id, patient_history, test_results, condition, provided_tests):
            final = set(_original_names(tr, pt))
            out.append(self.scale * (self.phi(pid, h, tr, final, y) - self.phi(pid, h, tr, set(), y)))
        return out
