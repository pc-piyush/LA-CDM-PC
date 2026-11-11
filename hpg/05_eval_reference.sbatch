#!/bin/bash
#SBATCH --job-name=lacdm-eval-Afull
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# OPTIONAL: evaluate an already-trained LA-CDM adapter (BASELINE_ADAPTER) as an extra reference,
# "A_fullref". Not part of the fresh-start flow; the comparison uses the A_s<seed>_st<steps> runs.
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
if [ -z "$BASELINE_ADAPTER" ]; then echo "BASELINE_ADAPTER is empty; set it in hpg/config.sh" >&2; exit 1; fi
python -m accelerate.commands.launch --num_processes 1 -m src.evaluate \
  model=llama31_8b model.model_name="$MODEL_PATH" \
  experiment.name=A_fullref wandb.mode="$WANDB_MODE" \
  evaluation.adapter_dir="$BASELINE_ADAPTER" \
  evaluation.metrics_output_file=evaluation/A_fullref/test_metrics.json \
  evaluation.trajectory_dump_file=evaluation/A_fullref/trajectories.jsonl \
  hydra.run.dir=evaluation/A_fullref/hydra
