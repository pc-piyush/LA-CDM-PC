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
read -r -a PV <<< "${PILOT_VARIANTS:-A C}"; V=${PV[$SLURM_ARRAY_TASK_ID]}
preflight "$V"
# Experiments that select checkpoints by validation (r3: load_best_model_at_end=true) cannot run with
# evaluation off, so their pilot runs 20 steps with validation + a checkpoint every 10 steps. This also
# exercises best-checkpoint loading, selection.json and the collapse guard. Others: 30 steps, no eval.
case " $(all_overrides "$V") " in
  *" training.load_best_model_at_end=true "*)
    NSTEPS=20; PILOT_ARGS="training.max_train_steps=20 training.eval_steps=10 training.save_steps=10" ;;
  *)
    NSTEPS=30; PILOT_ARGS="training.max_train_steps=30 training.eval_strategy=no training.save_strategy=no" ;;
esac
rm -rf "outputs/pilot_${V}_${EXP_TAG}"   # a pilot never resumes
START=$(date +%s)
python -m accelerate.commands.launch --num_processes 1 -m src.train \
  model=llama31_8b model.model_name="$MODEL_PATH" $(all_overrides "$V") $PILOT_ARGS \
  training.seed="${SEEDS[0]}" experiment.name="pilot_${V}_${EXP_TAG}" wandb.mode="$WANDB_MODE" \
  hydra.run.dir="outputs/pilot_${V}_${EXP_TAG}"
echo "[pilot $V] $NSTEPS steps took $(( $(date +%s) - START )) s including model + vLLM load"
