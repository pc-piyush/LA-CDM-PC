"""Step 2 (CPU): per-test sensitivity / specificity by cross-fitting, then Pauker-Kassirer thresholds.

For each held-out training patient, test t (if available) and a few random contexts S of
already-known tests, compute delta = p(.|S + t) - p(.|S) with a model that never saw the patient.
Test t is "positive for d" when it raises p(d). Then
    sens(t, d) = P(positive for d | label = d),  spec(t, d) = P(not positive for d | label != d).

    python scripts/threshold/s02_estimate_thresholds.py --params configs/threshold/params.yaml

Writes to <artifacts_dir>/:
    test_params.psv            test, disease, sens, spec, counts
    thresholds.psv             P_t, P_tt per test and disease (used by the reward)
    thresholds_sensitivity.psv the same under harm-ratio multipliers

To use literature sensitivity / specificity instead, edit test_params.psv and re-run with
--reuse_test_params (rebuilds the thresholds only).
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.threshold.common import all_tests, load_params, load_split, read_table, write_table  # noqa: E402
from src.threshold.state_model import StateModel  # noqa: E402
from src.threshold.thresholds import build_threshold_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    ap.add_argument("--reuse_test_params", action="store_true",
                    help="skip estimation; rebuild thresholds from an existing (e.g. hand-edited) test_params.psv")
    args = ap.parse_args()
    params = load_params(args.params)
    out = params["artifacts_dir"]
    if args.reuse_test_params:
        write_thresholds(read_table(os.path.join(out, "test_params.psv")), params, out)
        return
    tp_cfg, sm_cfg = params["test_params"], params["state_model"]

    full = StateModel.load(os.path.join(out, "state_model.joblib"))
    feat, classes, C = full.feat, full.classes, full.C
    train, _ = load_split(params, "train")
    tests = all_tests(params)
    rng = random.Random(sm_cfg["seed"])

    order = list(range(len(train)))
    rng.shuffle(order)
    folds = [order[i::tp_cfg["n_folds"]] for i in range(tp_cfg["n_folds"])]

    # counts[test][disease] = [pos_given_d, n_d, pos_given_not_d, n_not_d]
    counts = {t: {d: [0, 0, 0, 0] for d in classes} for t in tests}
    for k, held in enumerate(folds):
        held_set = set(held)
        fit_recs = [train[i] for i in range(len(train)) if i not in held_set]
        m = StateModel(feat, classes).fit_uncalibrated(fit_recs, C, sm_cfg["subsets_per_patient"], sm_cfg["seed"] + 10 + k)
        for i in held:
            r = train[i]
            pf = feat.patient(r)
            avail = sorted(pf.available)
            y = classes.index(r.label)
            for t in avail:
                others = [x for x in avail if x != t]
                ctxs = [frozenset()] + [frozenset(x for x in others if rng.random() < rng.uniform(0.1, 0.9))
                                        for _ in range(tp_cfg["contexts_per_test"] - 1)]
                for S in ctxs:
                    delta = m.proba(pf, S | {t}) - m.proba(pf, S)
                    for j, d in enumerate(classes):
                        pos = delta[j] > tp_cfg["delta_eps"]
                        c = counts[t][d]
                        if j == y:
                            c[0] += pos
                            c[1] += 1
                        else:
                            c[2] += pos
                            c[3] += 1
        print(f"[s02] fold {k + 1}/{len(folds)} done")

    lo, hi = tp_cfg["clip"]
    rows = []
    for t in tests:
        for d in classes:
            pd_, nd, pn, nn = counts[t][d]
            sens = (pd_ + 1) / (nd + 2)                # Laplace smoothing
            spec = 1 - (pn + 1) / (nn + 2)
            rows.append({"test": t, "disease": d, "sens": float(np.clip(sens, lo, hi)),
                         "spec": float(np.clip(spec, lo, hi)), "n_with_d": nd, "n_without_d": nn})
    test_params = pd.DataFrame(rows)
    write_table(test_params, os.path.join(out, "test_params.psv"))
    write_thresholds(test_params, params, out)


def write_thresholds(test_params, params, out):
    table = build_threshold_table(test_params, params)
    write_table(table, os.path.join(out, "thresholds.psv"))
    sens_rows = []
    for mult in params["thresholds"]["sensitivity_multipliers"]:
        tt = build_threshold_table(test_params, params, multiplier=mult)
        tt.insert(0, "harm_multiplier", mult)
        sens_rows.append(tt)
    write_table(pd.concat(sens_rows), os.path.join(out, "thresholds_sensitivity.psv"))

    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[s02] {int(table.window_empty.sum())}/{len(table)} test-disease pairs have an empty window")


if __name__ == "__main__":
    main()
