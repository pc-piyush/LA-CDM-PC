"""Stage 2 (CPU): fit the test-value model V(state, test) = expected KL(after || before).

Training targets are simulated on the TRAINING split only (never on evaluation trajectories):
for each patient, draw a few small "already revealed" sets, and for each available test not in the
set, record the realized KL of revealing it. The state model is cross-fitted (each fold's patients are
scored by a model that did not see them, with the main model's temperature), so the targets are
out-of-sample like the KL that the agent will meet at test time.

    python scripts/threshold/s08_fit_value_model.py --params configs/threshold/params.yaml

Writes to <artifacts_dir>/:
    value_model.joblib        TestValueModel (used by state format s3 and a later cost-aware reward)
    value_model_report.json   validation Spearman / AUC(redundant), vs. a per-test-average baseline
    value_model_by_test.psv   per test: mean realized and predicted KL on validation, share redundant
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.threshold.common import load_params, load_split, write_table  # noqa: E402
from src.threshold.state_model import StateModel  # noqa: E402
from src.threshold.value_model import TestValueModel, kl  # noqa: E402


def simulate(records, model_for, tvm: TestValueModel, cfg: dict, rng: random.Random):
    """Rows (features, realized KL, test) for random small contexts of each patient."""
    X, y, tests = [], [], []
    for r in records:
        m = model_for(r.patient_id)
        pf = m.feat.patient(r)
        avail = sorted(pf.available)
        if not avail:
            continue
        for _ in range(cfg["contexts_per_patient"]):
            k = rng.randint(0, min(cfg["max_context_size"], len(avail) - 1)) if len(avail) > 1 else 0
            ctx = rng.sample(avail, k)
            p0 = m.proba(pf, ctx)
            for t in avail:
                if t in ctx:
                    continue
                p1 = m.proba(pf, ctx + [t])
                X.append(tvm.features(p0, ctx, t))
                y.append(kl(p1, p0))
                tests.append(t)
    return np.array(X), np.array(y), np.array(tests)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    args = ap.parse_args()
    params = load_params(args.params)
    cfg, sm_cfg = params["value_model"], params["state_model"]
    red_thr = params["info_mining"]["kl_redundant"]
    art = params["artifacts_dir"]
    rng = random.Random(cfg["seed"])

    main_model = StateModel.load(os.path.join(art, "state_model.joblib"))
    feat, classes = main_model.feat, main_model.classes
    train, _ = load_split(params, "train")
    val, _ = load_split(params, "val")
    tvm = TestValueModel(feat.all_tests, classes)

    # cross-fitted state models for the training targets
    ids = [r.patient_id for r in train]
    rng_f = random.Random(cfg["seed"] + 1)
    rng_f.shuffle(ids)
    fold_of = {pid: i % cfg["n_folds"] for i, pid in enumerate(ids)}
    fold_models = []
    for k in range(cfg["n_folds"]):
        m = StateModel(feat, classes).fit_uncalibrated([r for r in train if fold_of[r.patient_id] != k],
                                                        main_model.C, sm_cfg["subsets_per_patient"], sm_cfg["seed"] + k)
        m.T = main_model.T
        fold_models.append(m)
        print(f"[s08] fold {k + 1}/{cfg['n_folds']} state model fitted")
    Xtr, ytr, _ = simulate(train, lambda pid: fold_models[fold_of[pid]], tvm, cfg, rng)
    Xva, yva, tva = simulate(val, lambda pid: main_model, tvm, cfg, rng)
    print(f"[s08] rows: train {len(ytr)}, val {len(yva)}; train share redundant {np.mean(ytr < red_thr):.2f}")

    tvm.fit(Xtr, ytr, seed=cfg["seed"])
    pred = tvm.predict_rows(Xva)
    # baseline: average KL of the test, ignoring the state
    n_t = len(feat.all_tests)
    cand_tr = Xtr[:, -n_t:].argmax(1)
    cand_va = Xva[:, -n_t:].argmax(1)
    means = np.array([ytr[cand_tr == i].mean() if (cand_tr == i).any() else ytr.mean() for i in range(n_t)])
    base = means[cand_va]
    is_red = (yva < red_thr).astype(int)

    def auc(score):
        return float(roc_auc_score(is_red, -score)) if 0 < is_red.sum() < len(is_red) else float("nan")

    tvm.report = {
        "val_rows": int(len(yva)), "val_share_redundant": float(is_red.mean()),
        "spearman_value_model": float(spearmanr(pred, yva).correlation),
        "spearman_per_test_mean": float(spearmanr(base, yva).correlation),
        "auc_redundant_value_model": auc(pred), "auc_redundant_per_test_mean": auc(base),
        "mae_value_model": float(np.abs(pred - yva).mean()), "mae_per_test_mean": float(np.abs(base - yva).mean()),
    }
    print("[s08] " + json.dumps(tvm.report, indent=2))
    rows = []
    for t in feat.all_tests:
        m = tva == t
        if m.any():
            rows.append({"test": t, "val_rows": int(m.sum()), "mean_kl": float(yva[m].mean()),
                         "mean_pred": float(pred[m].mean()), "share_redundant": float((yva[m] < red_thr).mean())})
    write_table(pd.DataFrame(rows), os.path.join(art, "value_model_by_test.psv"))
    tvm.save(os.path.join(art, params["state_format"]["value_model_file"] if "state_format" in params else "value_model.joblib"))
    with open(os.path.join(art, "value_model_report.json"), "w") as f:
        json.dump(tvm.report, f, indent=2)
    if tvm.report["spearman_value_model"] <= tvm.report["spearman_per_test_mean"]:
        print("[s08] WARN: the state-aware model does not beat the per-test average; s3's ranking adds little")
    print(f"[s08] wrote {art}/value_model.joblib")


if __name__ == "__main__":
    main()
