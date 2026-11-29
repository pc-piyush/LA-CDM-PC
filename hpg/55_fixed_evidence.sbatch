#!/bin/bash
#SBATCH --job-name=lacdm-state-fixed
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --output=logs/%x_%A_%a.out
# State study, stage 3a (GPU; README_STATE.md): same revealed tests, formats s0-s3, diagnosis only.
# Array over the (variant, seed) runs of HPG_EXP, like hpg/30_eval.sbatch.
#   EVAL_CKPT     checkpoint folder inside outputs/<run>/ (default: checkpoint-600; empty = final adapter)
#   FE_EVIDENCE   trajectories (default: that checkpoint's own test choices) | all | none
#   FE_FORMATS    default "s0 s1 s2 s3"
#   FE_SPLIT      test (default) | val
# e.g.  HPG_EXP=r3 sbatch --account=cai6734 --partition=hpg-b200 --time=04:00:00 --array=0-15 hpg/55_fixed_evidence.sbatch
set -euo pipefail
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "array job: submit with --array=0-$(( $(n_jobs) - 1 ))" >&2; exit 1; }
read -r V SD RUN <<< "$(job_for_index "$SLURM_ARRAY_TASK_ID")"
preflight "$V"
CKPT="${EVAL_CKPT-checkpoint-600}"
EVID="${FE_EVIDENCE:-trajectories}"
SPLIT="${FE_SPLIT:-test}"
ADAPTER="outputs/$RUN${CKPT:+/$CKPT}"
TRAJ="evaluation/$RUN${CKPT:+/$CKPT}/trajectories.jsonl"
[ -f "$ADAPTER/adapter_config.json" ] || { echo "no adapter in $ADAPTER" >&2; exit 1; }
EXTRA=()
if [ "$EVID" = trajectories ]; then
  [ -f "$TRAJ" ] || { echo "no $TRAJ: evaluate this checkpoint first (hpg/30_eval.sbatch with EVAL_CKPT=$CKPT)" >&2; exit 1; }
  [ "$SPLIT" = test ] || { echo "FE_EVIDENCE=trajectories uses test-split dumps; set FE_SPLIT=test" >&2; exit 1; }
  EXTRA=(--trajectories "$TRAJ")
fi
LABEL="${RUN}_${CKPT:-final}_${EVID}_${SPLIT}"
echo "[fixed-evidence] run=$RUN adapter=$ADAPTER evidence=$EVID split=$SPLIT -> evaluation/fixed_evidence/$LABEL"
# shellcheck disable=SC2086
python scripts/threshold/s09_fixed_evidence_eval.py --model "$MODEL_PATH" --adapter "$ADAPTER" \
  --evidence "$EVID" "${EXTRA[@]}" --split "$SPLIT" --formats ${FE_FORMATS:-s0 s1 s2 s3} \
  --params "$PARAMS" --artifacts_dir "$THRESHOLD_ARTIFACTS_DIR" --label "$LABEL" --seed "$SD"
