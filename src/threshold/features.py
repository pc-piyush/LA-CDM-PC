"""Turn a patient's (partially revealed) record into a feature vector.

Features are built from the exact strings the LA-CDM environment shows the agent:
- the patient history summary (always known),
- lab panels: "Analyte: value unit, Analyte: value unit\n" -> one numeric feature per (panel, analyte),
- imaging and physical-exam text -> TF-IDF per test.
A test that is not yet revealed contributes zeros plus a "revealed" indicator of 0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from src.threshold.common import NOT_AVAILABLE, PatientRecord

_NUM = re.compile(r"[-+]?\d*\.?\d+")
_WORDS = [
    (re.compile(r"\b(neg|negative|none|not detected|nondetected|absent|clear)\b", re.I), 0.0),
    (re.compile(r"\b(tr|trace)\b", re.I), 0.5),
    (re.compile(r"\b(small|few|1\+)\b", re.I), 1.0),
    (re.compile(r"\b(mod|moderate|2\+)\b", re.I), 2.0),
    (re.compile(r"\b(large|many|3\+|4\+)\b", re.I), 3.0),
    (re.compile(r"\b(pos|positive|present)\b", re.I), 1.0),
]


def to_number(value: str) -> float:
    """First number in a lab value string; ordinal codes for common urinalysis words; else NaN."""
    m = _NUM.search(value)
    if m:
        try:
            return float(m.group(0))
        except ValueError:
            pass
    for pat, code in _WORDS:
        if pat.search(value):
            return code
    return float("nan")


def parse_lab_string(s: str, names: list[str]) -> dict[str, str]:
    """Split 'A: v1, B: v2' into {A: v1, B: v2} using the known analyte names (names may contain commas)."""
    if not isinstance(s, str) or s == NOT_AVAILABLE or not names:
        return {}
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    pat = re.compile(rf"(?:^|, )({alt}): (.*?)(?=, (?:{alt}): |\s*$)", re.S)
    return {m.group(1): m.group(2).strip() for m in pat.finditer(s.strip())}


@dataclass
class PatientFeatures:
    """Per-patient cache: everything needed to build a vector for any revealed subset."""
    history: sp.csr_matrix
    labs: dict[str, np.ndarray]              # lab test -> z-scored analyte values (NaN = missing)
    texts: dict[str, sp.csr_matrix]          # text test -> TF-IDF row
    available: set[str] = field(default_factory=set)


class Featurizer:
    def __init__(self, lab_tests, text_tests, analytes, history_max_features=3000,
                 text_max_features=500, min_analyte_patients=20, z_clip=5.0):
        self.lab_tests = list(lab_tests)
        self.text_tests = list(text_tests)
        self.all_tests = self.lab_tests + self.text_tests
        self.analytes_all = {t: list(v) for t, v in analytes.items()}
        self.history_max_features = history_max_features
        self.text_max_features = text_max_features
        self.min_analyte_patients = min_analyte_patients
        self.z_clip = z_clip

    # ---------- fitting (unsupervised: TF-IDF vocabularies and lab scaling) ----------
    def fit(self, records: list[PatientRecord]) -> "Featurizer":
        self.hist_vec = TfidfVectorizer(max_features=self.history_max_features, ngram_range=(1, 2),
                                        min_df=2, sublinear_tf=True, stop_words="english")
        self.hist_vec.fit([r.history for r in records])

        self.text_vecs = {}
        for t in self.text_tests:
            docs = [r.test_results.get(t, NOT_AVAILABLE) for r in records]
            docs = [d for d in docs if d != NOT_AVAILABLE]
            if len(docs) >= 5:
                v = TfidfVectorizer(max_features=self.text_max_features, ngram_range=(1, 2),
                                    min_df=2, sublinear_tf=True, stop_words="english")
                try:
                    v.fit(docs)
                    self.text_vecs[t] = v
                except ValueError:  # empty vocabulary
                    pass

        # keep analytes seen often enough; record mean / std for z-scoring
        self.analytes, self.mu, self.sd = {}, {}, {}
        for t in self.lab_tests:
            vals = {a: [] for a in self.analytes_all.get(t, [])}
            for r in records:
                parsed = parse_lab_string(r.test_results.get(t, NOT_AVAILABLE), self.analytes_all.get(t, []))
                for a, v in parsed.items():
                    x = to_number(v)
                    if not np.isnan(x):
                        vals[a].append(x)
            keep = [a for a, xs in vals.items() if len(xs) >= self.min_analyte_patients]
            self.analytes[t] = keep
            self.mu[t] = np.array([np.median(vals[a]) for a in keep], dtype=float)
            q75 = np.array([np.percentile(vals[a], 75) for a in keep], dtype=float)
            q25 = np.array([np.percentile(vals[a], 25) for a in keep], dtype=float)
            sd = (q75 - q25) / 1.349
            sd[~np.isfinite(sd) | (sd <= 0)] = 1.0
            self.sd[t] = sd

        # column layout
        self.n_hist = len(self.hist_vec.vocabulary_)
        self.lab_slices, off = {}, 0
        for t in self.lab_tests:
            k = len(self.analytes[t])
            self.lab_slices[t] = (off, k)   # k values + k missing flags
            off += 2 * k
        self.n_lab = off
        self.text_slices, off = {}, 0
        for t in self.text_tests:
            k = len(self.text_vecs[t].vocabulary_) if t in self.text_vecs else 0
            self.text_slices[t] = (off, k)
            off += k
        self.n_text = off
        self.n_reveal = len(self.all_tests)
        return self

    # ---------- per-patient cache ----------
    def patient(self, r: PatientRecord) -> PatientFeatures:
        labs = {}
        for t in self.lab_tests:
            s = r.test_results.get(t, NOT_AVAILABLE)
            parsed = parse_lab_string(s, self.analytes_all.get(t, []))
            x = np.array([to_number(parsed[a]) if a in parsed else np.nan for a in self.analytes[t]], dtype=float)
            labs[t] = np.clip((x - self.mu[t]) / self.sd[t], -self.z_clip, self.z_clip)
        texts = {}
        for t in self.text_tests:
            s = r.test_results.get(t, NOT_AVAILABLE)
            if t in self.text_vecs and s != NOT_AVAILABLE:
                texts[t] = self.text_vecs[t].transform([s]).tocsr()
        return PatientFeatures(
            history=self.hist_vec.transform([r.history]).tocsr(),
            labs=labs, texts=texts, available=set(r.available_tests()),
        )

    def vector(self, pf: PatientFeatures, revealed) -> sp.csr_matrix:
        """Feature row for one patient given the set of revealed tests (original names)."""
        revealed = set(revealed) & pf.available
        lab = np.zeros(self.n_lab)
        for t in self.lab_tests:
            if t in revealed:
                off, k = self.lab_slices[t]
                z = pf.labs[t]
                miss = np.isnan(z)
                lab[off:off + k] = np.where(miss, 0.0, z)
                lab[off + k:off + 2 * k] = miss.astype(float)
        txt_blocks = []
        for t in self.text_tests:
            off, k = self.text_slices[t]
            if k == 0:
                continue
            if t in revealed and t in pf.texts:
                txt_blocks.append(pf.texts[t])
            else:
                txt_blocks.append(sp.csr_matrix((1, k)))
        rev = np.array([1.0 if t in revealed else 0.0 for t in self.all_tests])
        parts = [pf.history, sp.csr_matrix(lab.reshape(1, -1))] + txt_blocks + [sp.csr_matrix(rev.reshape(1, -1))]
        return sp.hstack(parts, format="csr")
