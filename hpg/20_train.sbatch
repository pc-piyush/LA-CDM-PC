#!/bin/bash
#SBATCH --job-name=lacdm-thr-train
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128gb
#SBATCH --output=logs/%x_%A_%a.out
# Phase 4: one training run per array index = (variant, seed) from TRAIN_VARIANTS x SEEDS in
# hpg/config.sh, all with the same MAX_STEPS. Resubmitting an index resumes from its last checkpoint.
#   sbatch --account=<group> --partition=hpg-b200 --time=24:00:00 --array=0-7 hpg/20_train.sbatch
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
check_budget
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
  echo "This is an array job: submit with --array=0-$(( $(n_jobs) - 1 )) (or use: bash hpg/submit_all.sh --from train)." >&2
  for i in $(seq 0 $(( $(n_jobs) - 1 ))); do echo "  [$i] $(job_for_index "$i")" >&2; done
  exit 1
fi
if [ "$SLURM_ARRAY_TASK_ID" -ge "$(n_jobs)" ]; then
  echo "array index $SLURM_ARRAY_TASK_ID is out of range (0-$(( $(n_jobs) - 1 )))" >&2; exit 1
fi
read -r V SD RUN <<< "$(job_for_index "$SLURM_ARRAY_TASK_ID")"
preflight "$V"
OUT="outputs/$RUN"
if [ -f "$OUT/DONE" ]; then
  echo "[train] $RUN already finished ($OUT/DONE exists; delete it to retrain). Nothing to do."; exit 0
fi
RESUME=null
LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
if [ -n "$LAST" ]; then RESUME="$LAST"; echo "[train] resuming $RUN from $LAST"; fi
echo "[train] run=$RUN variant=$V seed=$SD max_steps=$MAX_STEPS overrides: $(all_overrides "$V")"
python -m accelerate.commands.launch --num_processes 1 -m src.train \
  model=llama31_8b model.model_name="$MODEL_PATH" $(all_overrides "$V") \
  training.seed="$SD" training.max_train_steps="$MAX_STEPS" training.resume_from_checkpoint="$RESUME" \
  experiment.name="$RUN" wandb.mode="$WANDB_MODE" \
  hydra.run.dir="$OUT"
touch "$OUT/DONE"
