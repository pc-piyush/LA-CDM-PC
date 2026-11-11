"""Step 3 (CPU): severity proxy per patient for every split.

    python scripts/threshold/s03_compute_severity.py --params configs/threshold/params.yaml

Writes <artifacts_dir>/severity.psv (patient_id, split, label, severity, reasons, inputs found).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd  # noqa: E402

from src.threshold.common import load_params, load_split, write_table  # noqa: E402
from src.threshold.severity import severity_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    args = ap.parse_args()
    params = load_params(args.params)
    rows = []
    for split in ("train", "val", "test"):
        recs, analytes = load_split(params, split)
        for r in recs:
            row = severity_for(r, analytes, params, params["data"]["imaging_tests"])
            row["split"] = split
            rows.append(row)
    df = pd.DataFrame(rows)
    write_table(df, os.path.join(params["artifacts_dir"], "severity.psv"))
    print(pd.crosstab([df.split, df.label], df.severity).to_string())
    full = (df.inputs_found == df.inputs_possible).mean()
    print(f"[s03] patients with every severity input found: {full:.1%}")


if __name__ == "__main__":
    main()
