#!/bin/bash
#SBATCH --job-name=lacdm-data
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Build data/ from the converted MIMIC-IV-Ext-CDM files:
#   1. stratified 80/10/10 split (LA-CDM's scripts/split_dataset.py, seed 269)
#   2. copy the lab test mapping
#   3. history summaries with Llama-3.1-8B (vLLM; same prompt and sampling as LA-CDM)
# Input: MIMIC_CDM_DIR (hpg/config.sh) must hold the four <condition>_hadm_info_first_diag.pkl
# files and lab_test_mapping.(csv|pkl) produced by ConvertPhysionet.py from the MIMIC-CDM repo.
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
for c in appendicitis cholecystitis diverticulitis pancreatitis; do
  f="$MIMIC_CDM_DIR/${c}_hadm_info_first_diag.pkl"
  [ -f "$f" ] || { echo "missing $f -- run ConvertPhysionet.py first (see docs/THRESHOLD_PIPELINE.md, step 2)" >&2; exit 1; }
done
if [ -f data/train.csv ] && [ "${OVERWRITE_DATA:-0}" != 1 ]; then
  echo "[data] data/train.csv exists; only filling missing summaries (OVERWRITE_DATA=1 to rebuild)"
else
  python scripts/split_dataset.py --data_dir "$MIMIC_CDM_DIR" --output_dir data
  (cd scripts && python -c "from pathlib import Path; from prepare_data import copy_lab_test_mapping; copy_lab_test_mapping(Path('$MIMIC_CDM_DIR'), Path('../data'))")
fi
python scripts/threshold/summarize_histories_vllm.py --data_dir data --model "$MODEL_PATH"
python - <<'PY'
import pandas as pd
for s in ("train", "val", "test"):
    d = pd.read_csv(f"data/{s}.csv")
    print(s, len(d), dict(d.Label.value_counts()), "| missing summaries:", int(d["Patient History Summary"].isna().sum()))
PY
