"""Severity proxy per patient (for the true diagnosis), from the data LA-CDM exposes.

Level 0 = uncomplicated, 1 = local complication, 2 = organ dysfunction. Rules live in
configs/threshold/params.yaml (severity:). These are proxies for BISAP, Tokyo grade,
complicated appendicitis and Hinchey stage, not the validated scores themselves.
"""

from __future__ import annotations

import re

import numpy as np

from src.threshold.common import NOT_AVAILABLE, PatientRecord
from src.threshold.features import parse_lab_string, to_number


def _lab_values(r: PatientRecord, analytes: dict[str, list[str]], patterns: dict[str, str]) -> dict[str, float]:
    """Worst-direction-agnostic: first value found for each named analyte across all panels."""
    out = {}
    for test, names in analytes.items():
        parsed = parse_lab_string(r.test_results.get(test, NOT_AVAILABLE), names)
        for key, pat in patterns.items():
            if key in out:
                continue
            for name, v in parsed.items():
                if re.search(pat, name, re.I):
                    x = to_number(v)
                    if not np.isnan(x):
                        out[key] = x
                        break
    return out


# ---------------------------------------------------------------------------
# Negation-aware matching (NegEx-style, deliberately small).
# A finding counts only if it is not negated in its clause and not in an indication/history section.
# ---------------------------------------------------------------------------
_REASON_SECTIONS = re.compile(
    r"(?:^|\n)\s*(?:INDICATION|CLINICAL (?:INDICATION|INFORMATION|HISTORY)|HISTORY|REASON FOR (?:EXAM|EXAMINATION|STUDY)"
    r"|COMPARISON|TECHNIQUE|DOSE)\s*:.*?(?=\n\s*[A-Z][A-Z /]{2,40}:|\Z)", re.S)
_CLAUSE_SPLIT = re.compile(r"[.;:\n]+|\b(?:but|however|although|though|except|whereas|which)\b", re.I)
_PRE_NEG = re.compile(
    r"\b(?:no|not|without|negative for|free of|absence of|absent|no evidence of|no signs? of|"
    r"rule out|r/o|ruled out|resolution of|resolved|evaluate for|evaluation for|concern for|question of|"
    r"cannot exclude|can not exclude|cannot be excluded|to exclude)\b", re.I)
_POST_NEG = re.compile(
    r"\b(?:is|are|was|were)?\s*(?:not (?:seen|identified|present|demonstrated|visualized|appreciated|evident)|"
    r"absent|ruled out|excluded|resolved|has resolved|have resolved)\b", re.I)


def strip_reason_sections(text: str) -> str:
    """Drop INDICATION / HISTORY / COMPARISON-style sections: they say what was looked for, not found."""
    return _REASON_SECTIONS.sub("\n", text)


def affirmed_matches(text: str, pattern: str) -> list[str]:
    """Matches of `pattern` that are affirmed (not negated or hypothetical) within their clause.

    Pre-negation ("no", "without", "negative for", "concern for", ...) negates every match after it in
    the same clause, so "no free air, abscess or perforation" negates all three. Post-negation
    ("... is not seen", "... has resolved") negates matches before it in the same clause.
    Returns short evidence snippets for the affirmed matches.
    """
    if not text or not pattern:
        return []
    text = strip_reason_sections(text)
    out = []
    pat = re.compile(pattern, re.I)
    for clause in _CLAUSE_SPLIT.split(text):
        if not clause or not clause.strip():
            continue
        pre = _PRE_NEG.search(clause)
        post = _POST_NEG.search(clause)
        for m in pat.finditer(clause):
            if pre and pre.start() < m.start():
                continue
            if post and post.start() >= m.end():
                continue
            snippet = clause.strip()[:120]
            if snippet not in out:
                out.append(snippet)
    return out


def severity_for(r: PatientRecord, analytes: dict[str, list[str]], params: dict, imaging_tests: list[str]):
    cfg = params["severity"]
    labs = _lab_values(r, analytes, cfg["analytes"])
    imaging = "\n".join(r.test_results.get(t, "") for t in imaging_tests
                        if isinstance(r.test_results.get(t), str) and r.test_results.get(t) != NOT_AVAILABLE)
    reasons, evidence = [], []

    od = cfg["organ_dysfunction"]
    if labs.get("creatinine", -np.inf) > od["creatinine_gt"]:
        reasons.append("creatinine")
    if labs.get("platelets", np.inf) < od["platelets_lt"]:
        reasons.append("platelets")
    if labs.get("inr", -np.inf) > od["inr_gt"]:
        reasons.append("inr")
    if reasons:
        level = 2
    else:
        level = 0
        local = cfg["local"].get(r.label, {})
        if cfg.get("negation", True):
            hits = affirmed_matches(imaging, local.get("imaging_regex", ""))
        else:  # round-1 behaviour: any mention counts (negated, hypothetical or indication text included)
            m = re.search(local["imaging_regex"], imaging.replace("\n", " "), re.I) if local.get("imaging_regex") else None
            hits = [imaging.replace("\n", " ")[max(0, m.start() - 40):m.end() + 40].strip()] if m else []
        if hits:
            reasons.append("imaging")
            evidence.extend(hits[:2])
        if "wbc_gt" in local and labs.get("wbc", -np.inf) > local["wbc_gt"]:
            reasons.append("wbc")
        if "bun_gt" in local and labs.get("bun", -np.inf) > local["bun_gt"]:
            reasons.append("bun")
        if reasons:
            level = 1

    # only count analytes that some panel can actually report (e.g. INR is in no LA-CDM panel)
    reportable = [k for k, pat in cfg["analytes"].items()
                  if any(re.search(pat, n, re.I) for names in analytes.values() for n in names)]
    n_inputs = sum(k in labs for k in reportable) + (1 if imaging.strip() else 0)
    return {"patient_id": r.patient_id, "label": r.label, "severity": level,
            "reasons": ";".join(reasons), "evidence": " || ".join(evidence), "inputs_found": n_inputs,
            "inputs_possible": len(reportable) + 1}
