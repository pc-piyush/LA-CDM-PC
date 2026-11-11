#!/bin/bash
#SBATCH --job-name=lacdm-reward-prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# CPU only, after data/ exists: state model, thresholds, severity, offline replay.
# Re-running after A has been trained and evaluated adds a replay of A's real trajectories.
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
python scripts/threshold/s01_fit_state_model.py --params "$PARAMS"
python scripts/threshold/s02_estimate_thresholds.py --params "$PARAMS"
python scripts/threshold/s03_compute_severity.py --params "$PARAMS"
TRAJ=""
for f in evaluation/A_s*_st*/trajectories.jsonl evaluation/A_fullref/trajectories.jsonl; do
  [ -f "$f" ] && { TRAJ="$f"; break; }
done
for V in threshold_B threshold_C threshold_D; do
  echo "==== offline replay: $V"
  if [ -n "$TRAJ" ]; then
    python scripts/threshold/s04_offline_replay.py --params "$PARAMS" --reward_config configs/reward_function/$V.yaml --split val --trajectories "$TRAJ"
  else
    python scripts/threshold/s04_offline_replay.py --params "$PARAMS" --reward_config configs/reward_function/$V.yaml --split val
  fi
done
