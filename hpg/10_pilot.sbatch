#!/bin/bash
#SBATCH --job-name=lacdm-thr-pilot
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128gb
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
# Pilot: 30 decision-agent GRPO steps each for A (LA-CDM reward) and C (threshold + severity,
# unscaled advantages). Checks that training runs, measures seconds/step (sets TRAIN_TIME), and
# lets you compare C's reward_std / loss scale with A's before committing GPU time.
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
PV=(A C); V=${PV[$SLURM_ARRAY_TASK_ID]}
preflight "$V"
START=$(date +%s)
python -m accelerate.commands.launch --num_processes 1 -m src.train \
  model=llama31_8b model.model_name="$MODEL_PATH" $(variant_overrides "$V") \
  training.max_train_steps=30 training.eval_strategy=no training.save_strategy=no \
  training.seed="${SEEDS[0]}" experiment.name="pilot_${V}_${EXP_TAG}" wandb.mode="$WANDB_MODE" \
  hydra.run.dir="outputs/pilot_${V}_${EXP_TAG}"
echo "[pilot $V] 30 steps took $(( $(date +%s) - START )) s including model + vLLM load"
