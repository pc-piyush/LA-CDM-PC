#!/bin/bash
# CPU-only smoke test of the threshold pipeline on synthetic data (about 1 minute; login-node safe).
#   bash scripts/threshold/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
TMP=${TMPDIR:-/tmp}/lacdm_thr_smoke
rm -rf "$TMP"; mkdir -p "$TMP"
python scripts/threshold/make_synthetic_data.py --out "$TMP/data" --n 400
sed -e "s#data/#$TMP/data/#g; s#artifacts_dir: .*#artifacts_dir: $TMP/art#; s#min_analyte_patients: 20#min_analyte_patients: 10#" \
    configs/threshold/params.yaml > "$TMP/params.yaml"
python scripts/threshold/s01_fit_state_model.py --params "$TMP/params.yaml"
python scripts/threshold/s02_estimate_thresholds.py --params "$TMP/params.yaml" | tail -1
python scripts/threshold/s03_compute_severity.py --params "$TMP/params.yaml" | tail -1
python scripts/threshold/s04_offline_replay.py --params "$TMP/params.yaml" --reward_config configs/reward_function/threshold_D.yaml
python scripts/threshold/s08_fit_value_model.py --params "$TMP/params.yaml" | tail -3
echo "smoke test finished: artifacts in $TMP/art"
