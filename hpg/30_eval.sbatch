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
# Optional (all default to the original behaviour: final adapter, test split, evaluation/<run>/):
#   EVAL_CKPT=checkpoint-600   evaluate outputs/<run>/checkpoint-600 instead of the final adapter
#   EVAL_SPLIT=val             score on validation (checkpoint selection) instead of test
#   EVAL_LABEL=<name>          write to evaluation/<run>/<name>/ (default: EVAL_CKPT, plus "_val" for val)
# e.g. the round-2 step-600 checkpoints:  HPG_EXP=neg EVAL_CKPT=checkpoint-600 sbatch ... --array=0-15 hpg/30_eval.sbatch
EVAL_SPLIT="${EVAL_SPLIT:-test}"
ADAPTER="outputs/$RUN${EVAL_CKPT:+/$EVAL_CKPT}"
LABEL="${EVAL_LABEL:-${EVAL_CKPT:-}}"
if [ "$EVAL_SPLIT" != test ]; then LABEL="${LABEL:+${LABEL}_}$EVAL_SPLIT"; fi
EDIR="evaluation/$RUN${LABEL:+/$LABEL}"
if [ ! -f "$ADAPTER/adapter_config.json" ]; then echo "no adapter in $ADAPTER (training not finished, or checkpoint not kept?)" >&2; exit 1; fi
echo "[eval] run=$RUN adapter=$ADAPTER split=$EVAL_SPLIT -> $EDIR | overrides: $(all_overrides "$V")"
python -m accelerate.commands.launch --num_processes 1 -m src.evaluate \
  model=llama31_8b model.model_name="$MODEL_PATH" $(all_overrides "$V") training.seed="$SD" \
  experiment.name="$RUN" wandb.mode="$WANDB_MODE" \
  evaluation.adapter_dir="$ADAPTER" evaluation.split="$EVAL_SPLIT" \
  evaluation.metrics_output_file="$EDIR/${EVAL_SPLIT}_metrics.json" \
  evaluation.trajectory_dump_file="$EDIR/trajectories.jsonl" \
  hydra.run.dir="$EDIR/hydra"
