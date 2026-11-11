#!/bin/bash
#SBATCH --job-name=lacdm-thr-analyze
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Phase 5: compare runs. Seeds of the same variant are pooled; A is the reference.
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
# ANALYZE_TAGS: which experiments to include (default: this one). Severity labels for the
# "missed severe" metric come from THIS experiment's artifacts, so compare experiments under "neg":
#   HPG_EXP=neg ANALYZE_TAGS="neg orig" sbatch --account=<group> hpg/40_analyze.sbatch
TAGS="${ANALYZE_TAGS:-$EXP_TAG}"
REF="${ANALYZE_REF:-A_neg}"
OUTSUB="eval"; [ "$TAGS" != "$EXP_TAG" ] && OUTSUB="eval_compare"
RUNS=()
for tag in $TAGS; do
  for d in evaluation/*_st${MAX_STEPS}_${tag}/; do
    n=$(basename "$d"); [ -f "$d/trajectories.jsonl" ] || continue
    RUNS+=("$n=$d/trajectories.jsonl")
  done
done
[ -f evaluation/A_fullref/trajectories.jsonl ] && RUNS+=("A_fullref=evaluation/A_fullref/trajectories.jsonl")
echo "[analyze] tags: $TAGS | reference: $REF | runs: ${RUNS[*]}"
python scripts/threshold/s05_analyze_eval.py --params "$PARAMS" --runs "${RUNS[@]}" --pool_seeds --reference "$REF" --out_subdir "$OUTSUB"
