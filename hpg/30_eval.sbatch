#!/bin/bash
#SBATCH --job-name=lacdm-thr-eval
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --output=logs/%x_%A_%a.out
# Phase 5: evaluate each trained (variant, seed) on the FULL test split and dump trajectories.
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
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
ADAPTER="outputs/$RUN"
if [ ! -f "$ADAPTER/adapter_config.json" ]; then echo "no adapter in $ADAPTER (training not finished?)" >&2; exit 1; fi
python -m accelerate.commands.launch --num_processes 1 -m src.evaluate \
  model=llama31_8b model.model_name="$MODEL_PATH" $(variant_overrides "$V") training.seed="$SD" \
  experiment.name="$RUN" wandb.mode="$WANDB_MODE" \
  evaluation.adapter_dir="$ADAPTER" \
  evaluation.metrics_output_file="evaluation/$RUN/test_metrics.json" \
  evaluation.trajectory_dump_file="evaluation/$RUN/trajectories.jsonl" \
  hydra.run.dir="evaluation/$RUN/hydra"
