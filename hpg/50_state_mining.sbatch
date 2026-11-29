#!/bin/bash
#SBATCH --job-name=lacdm-state-mine
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# State study, stages 1-2 (CPU only; README_STATE.md). Needs the state model of this experiment's
# artifacts (hpg/02_reward_prep.sbatch) and some evaluated trajectories.
#   MINE_GLOB  trajectories to mine (default: every evaluation/*/checkpoint-600/ and final dump)
#   MINE_TAG   output subfolder of <artifacts>/info_mining/ (default: $EXP_TAG)
#   SKIP_VALUE=1  do not (re)fit the value model
# e.g.  HPG_EXP=r3 sbatch --account=cai6734 hpg/50_state_mining.sbatch
set -euo pipefail
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
[ -f "$THRESHOLD_ARTIFACTS_DIR/state_model.joblib" ] || { echo "missing $THRESHOLD_ARTIFACTS_DIR/state_model.joblib (run hpg/02_reward_prep.sbatch)" >&2; exit 1; }
if [ "${SKIP_VALUE:-0}" != 1 ]; then
  python scripts/threshold/s08_fit_value_model.py --params "$PARAMS"
fi
GLOB="${MINE_GLOB:-evaluation/*/trajectories.jsonl evaluation/*/checkpoint-600/trajectories.jsonl}"
# shellcheck disable=SC2086
python scripts/threshold/s07_mine_info.py --params "$PARAMS" --tag "${MINE_TAG:-$EXP_TAG}" --trajectories $GLOB
