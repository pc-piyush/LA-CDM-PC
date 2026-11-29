"""How the patient state is shown to the LLM agents (decision and hypothesis agent).

    s0  raw         LA-CDM as is: every test result string verbatim.
    s1  compressed  lab panels reduced to their abnormal values ("all other values within the usual
                    range"); imaging reduced to the IMPRESSION section(s); physical exam verbatim.
    s2  evidence    s1 + one line per test saying what the result supports or argues against,
                    from the calibrated state model (change in each diagnosis' probability). A test
                    that changes nothing is called out as adding little; a normal result that lowers
                    a competitor is stated as evidence against it (a rule-out, not a wasted test).
    s3  guided      s2 + the state model's current estimate (also after the history alone) and the
                    not-yet-requested tests ranked by expected information (test-value model).

Everything here uses only training-split models and what the agent has already seen: no labels, and
no knowledge of which tests exist for this patient (listing "available" tests would leak the record's
make-up, which is correlated with the diagnosis). s0 is byte-identical to LA-CDM.

Settings: the `state_format` section of configs/threshold/params.yaml.
"""

from __future__ import annotations

import os
import re

import numpy as np

from src.threshold.common import NOT_AVAILABLE, PatientRecord, load_params
from src.threshold.features import parse_lab_string, to_number
from src.threshold.state_model import StateModel
from src.threshold.value_model import TestValueModel, kl

FORMATS = ("s0", "s1", "s2", "s3")

_IMPRESSION = re.compile(r"IMPRESSION\s*:\s*(.*?)(?=\n\s*[A-Z][A-Z /&]{3,}:|\Z)", re.S)
_SEE_ABOVE = re.compile(r"\bsee (above|findings|body|report|full)\b|\bas above\b", re.I)
_MIN_IMPRESSION_WORDS = 4
_DEFAULTS = {
    "z_abnormal": 2.0,          # |robust z| vs. the training cohort above which a lab value is shown
    "reference_ranges": {},     # optional {analyte name (lower case): [low, high]}; overrides the z rule
    "imaging": "impression",    # impression | full
    "evidence_eps": 0.05,       # |change in probability| worth mentioning in s2/s3
    "kl_little": 0.02,          # KL below this: "adds little to what was already known"
    "show_numbers": True,       # print probabilities (0.31 -> 0.58) in s2/s3
    "top_k_tests": 3,           # s3: how many next tests to suggest
    "value_model_file": "value_model.joblib",
}


class StateFormatter:
    def __init__(self, fmt: str, artifacts_dir: str | None = None, params_file: str | None = None):
        if fmt not in FORMATS:
            raise ValueError(f"state_format must be one of {FORMATS}, got {fmt!r}")
        self.fmt = fmt
        params = load_params(params_file or "configs/threshold/params.yaml")
        self.opt = {**_DEFAULTS, **(params.get("state_format") or {})}
        self.opt["reference_ranges"] = {k.lower(): v for k, v in (self.opt["reference_ranges"] or {}).items()}
        self.dir = artifacts_dir or os.environ.get("THRESHOLD_ARTIFACTS_DIR") or params["artifacts_dir"]
        self.model: StateModel | None = None
        self.value: TestValueModel | None = None
        if fmt == "s0":
            return
        self.model = StateModel.load(os.path.join(self.dir, "state_model.joblib"))
        self.feat = self.model.feat
        self.classes = self.model.classes
        self.lab_tests = {t.lower(): t for t in self.feat.lab_tests}
        self.text_tests = {t.lower(): t for t in self.feat.text_tests}
        if fmt == "s3":
            vpath = os.path.join(self.dir, self.opt["value_model_file"])
            if os.path.exists(vpath):
                self.value = TestValueModel.load(vpath)
            else:
                print(f"[state_format] {vpath} not found: s3 will show the estimate but no test ranking "
                      f"(run scripts/threshold/s08_fit_value_model.py)")
        self._pf: dict[str, object] = {}
        self._p: dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------------ state-model access
    def proba(self, pid: str, history: str, test_results: dict, revealed) -> np.ndarray:
        pid = str(pid) if pid is not None else f"h{hash(history)}"
        key = (pid, frozenset(t.lower() for t in revealed))
        if key not in self._p:
            if pid not in self._pf:
                self._pf[pid] = self.feat.patient(PatientRecord(pid, str(history), "", dict(test_results)))
            orig = self._original(test_results, revealed)
            self._p[key] = self.model.proba(self._pf[pid], orig)
        return self._p[key]

    @staticmethod
    def _original(test_results: dict, names) -> list[str]:
        lut = {k.lower(): k for k in test_results}
        return [lut.get(t.lower(), t) for t in names]

    def _estimate_line(self, p: np.ndarray, prefix: str) -> str:
        order = np.argsort(-p)
        return prefix + ", ".join(f"{self.classes[i]} {p[i]:.2f}" for i in order)

    # ------------------------------------------------------------------ public API
    def initial_note(self, pid, history, test_results) -> str:
        """Text appended to the patient history in the first prompt ("" unless s3)."""
        if self.fmt != "s3":
            return ""
        p = self.proba(pid, history, test_results, [])
        lines = [self._estimate_line(p, "Statistical model estimate from the history alone: ")]
        lines += self._next_tests(p, [], test_list=None)
        return "\n" + "\n".join(lines)

    def observation(self, pid, history, test_results: dict, test: str, result: str,
                    before: list[str], requested: list[str] | None = None,
                    test_list: list[str] | None = None) -> str:
        """Result text for one test, in this format. `test`/`before` may be lower-case names.

        `before`: tests already revealed (with results) before this one, in order.
        `requested`: every test requested so far, including this one (for s3's suggestions).
        """
        if self.fmt == "s0" or result == NOT_AVAILABLE:
            return result
        name = test.lower()
        body = self._compress(name, result)
        if self.fmt == "s1":
            return body
        if name in (b.lower() for b in before):
            return body + "Evidence: already reported above; no new information.\n"
        p0 = self.proba(pid, history, test_results, before)
        p1 = self.proba(pid, history, test_results, list(before) + [name])
        out = body + self._evidence_line(p0, p1)
        if self.fmt == "s3":
            out += self._estimate_line(p1, "Current statistical estimate: ") + "\n"
            out += "".join(x + "\n" for x in self._next_tests(p1, list(before) + [name],
                                                                 requested=requested, test_list=test_list))
        return out

    # ------------------------------------------------------------------ pieces
    def _compress(self, name: str, result: str) -> str:
        if name in self.lab_tests:
            return self._compress_lab(self.lab_tests[name], result)
        if name in self.text_tests and self.text_tests[name].lower() != "physical examination":
            if self.opt["imaging"] == "impression":
                imps = [m.group(1).strip() for m in _IMPRESSION.finditer(result) if m.group(1).strip()]
                # keep the full report when an impression is missing, trivial or points to the findings
                # (one report per study; a short or "see findings" impression would lose the findings)
                if imps and all(len(s.split()) >= _MIN_IMPRESSION_WORDS and not _SEE_ABOVE.search(s) for s in imps) \
                        and len(imps) >= result.count("FINDINGS:"):
                    return "Impression: " + " | ".join(re.sub(r"\s+", " ", s) for s in imps) + "\n"
        return result if result.endswith("\n") else result + "\n"

    def _compress_lab(self, test: str, result: str) -> str:
        parsed = parse_lab_string(result, self.feat.analytes_all.get(test, []))
        if not parsed:                       # unexpected layout: never drop information
            return result if result.endswith("\n") else result + "\n"
        kept = self.feat.analytes.get(test, [])
        stats = {a: (self.feat.mu[test][i], self.feat.sd[test][i]) for i, a in enumerate(kept)}
        rr = self.opt["reference_ranges"]
        high, low, other = [], [], []
        n_normal = 0
        for a, v in parsed.items():
            x = to_number(v)
            if a.lower() in rr and not np.isnan(x):
                lo, hi = rr[a.lower()]
                flag = "high" if x > hi else "low" if x < lo else None
            elif a in stats and not np.isnan(x):
                mu, sd = stats[a]
                z = (x - mu) / sd
                flag = "high" if z > self.opt["z_abnormal"] else "low" if z < -self.opt["z_abnormal"] else None
            else:
                other.append(f"{a} {v}")
                continue
            if flag == "high":
                high.append(f"{a} {v}")
            elif flag == "low":
                low.append(f"{a} {v}")
            else:
                n_normal += 1
        lines = [f"{len(parsed)} values reported."]
        if high:
            lines.append("High: " + "; ".join(high))
        if low:
            lines.append("Low: " + "; ".join(low))
        if n_normal:
            lines.append(("All other" if (high or low) else "All") +
                         f" {n_normal} graded values within the usual range.")
        if other:
            lines.append("Other: " + "; ".join(other))
        return "\n".join(lines) + "\n"

    def _evidence_line(self, p0: np.ndarray, p1: np.ndarray) -> str:
        eps, num = self.opt["evidence_eps"], self.opt["show_numbers"]
        d = p1 - p0
        if kl(p1, p0) < self.opt["kl_little"]:
            lead = int(np.argmax(p1))
            if d[lead] > 0:   # a confirmatory result: say so, rather than "nothing"
                return f"Evidence: consistent with the leading diagnosis ({self.classes[lead]}); adds little new information.\n"
            return "Evidence: adds little to what was already known.\n"
        fmt = (lambda i: f"{self.classes[i]} ({p0[i]:.2f} -> {p1[i]:.2f})") if num else (lambda i: self.classes[i])
        up = [fmt(i) for i in np.argsort(-d) if d[i] >= eps]
        down = [fmt(i) for i in np.argsort(d) if d[i] <= -eps]
        parts = []
        if up:
            parts.append("supports " + ", ".join(up))
        if down:
            parts.append("argues against " + ", ".join(down))
        if not parts:
            return "Evidence: small shifts only, no diagnosis changes by much.\n"
        return "Evidence: " + "; ".join(parts) + ".\n"

    def _next_tests(self, p, revealed, requested=None, test_list=None) -> list[str]:
        if self.value is None:
            return []
        done = {t.lower() for t in (requested or [])} | {t.lower() for t in revealed}
        cands = [t for t in (test_list or self.value.tests) if t.lower() not in done]
        ranked = self.value.rank(p, self._original({t: 0 for t in self.value.tests}, revealed), cands)
        k = int(self.opt["top_k_tests"])
        if not ranked:
            return []
        return ["Tests most likely to change the estimate next: " + ", ".join(t for t, _ in ranked[:k])]
