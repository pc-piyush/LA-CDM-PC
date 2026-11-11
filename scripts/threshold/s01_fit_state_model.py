"""Step 1 (CPU): fit the calibrated patient-state model p(diagnosis | history + revealed tests).

    python scripts/threshold/s01_fit_state_model.py --params configs/threshold/params.yaml

Writes to <artifacts_dir>/:
    state_model.joblib       featurizer + logistic regression + temperature
    state_model_report.json  chosen C, temperature, val NLL / ECE before and after calibration
    reliability_val.psv      reliability table on masked validation rows (for the plot)
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.threshold.common import load_params, load_split, text_tests, write_table  # noqa: E402
from src.threshold.features import Featurizer  # noqa: E402
from src.threshold.state_model import StateModel, build_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    args = ap.parse_args()
    t0 = time.time()
    params = load_params(args.params)
    sm_cfg = params["state_model"]
    out = params["artifacts_dir"]
    os.makedirs(out, exist_ok=True)

    print("[s01] loading data with LA-CDM's MIMICCDMDataset ...")
    train, analytes = load_split(params, "train")
    val, _ = load_split(params, "val")
    print(f"[s01] train={len(train)} val={len(val)} patients")

    feat = Featurizer(
        lab_tests=params["data"]["lab_tests"], text_tests=text_tests(params), analytes=analytes,
        history_max_features=sm_cfg["history_max_features"], text_max_features=sm_cfg["text_max_features"],
        min_analyte_patients=sm_cfg["min_analyte_patients"], z_clip=sm_cfg["z_clip"],
    ).fit(train)
    print(f"[s01] features: history={feat.n_hist} lab={feat.n_lab} text={feat.n_text} reveal={feat.n_reveal}")
    for t in feat.lab_tests:
        print(f"[s01]   {t}: {len(feat.analytes[t])} analytes kept")

    classes = [d.lower() for d in params["data"]["disease_list"]]
    model = StateModel(feat, classes).fit(train, val, sm_cfg["c_grid"], sm_cfg["subsets_per_patient"], sm_cfg["seed"])

    # reliability table on masked validation rows
    X, y, _ = build_rows(feat, val, classes, sm_cfg["subsets_per_patient"], sm_cfg["seed"] + 1)
    p = model.proba_rows(X)
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, 11)
    rel = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rel.append({"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
                    "mean_conf": float(conf[m].mean()) if m.any() else np.nan,
                    "accuracy": float((pred[m] == y[m]).mean()) if m.any() else np.nan})
    write_table(pd.DataFrame(rel), os.path.join(out, "reliability_val.psv"))

    model.save(os.path.join(out, "state_model.joblib"))
    with open(os.path.join(out, "state_model_report.json"), "w") as f:
        json.dump(model.report, f, indent=2)
    print(f"[s01] wrote {out}/state_model.joblib in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
