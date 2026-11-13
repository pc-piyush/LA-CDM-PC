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
# ANALYZE_LABEL: read evaluation/<run>/<label>/ (e.g. checkpoint-600, from 30_eval's EVAL_CKPT)
# instead of evaluation/<run>/; the tables then go to eval[_compare]_<label>/.
# ANALYZE_REF: reference variant for paired differences (default: EXP_REF from the experiment
# file, else A_<tag>; round 3 uses A_fix_r3).
TAGS="${ANALYZE_TAGS:-$EXP_TAG}"
REF="${ANALYZE_REF:-${EXP_REF:-A_${EXP_TAG}}}"
LABEL="${ANALYZE_LABEL:-}"
OUTSUB="eval"
# An experiment reusing another's artifacts folder (r3 -> threshold_neg) gets its own subfolder.
[ "$ARTIFACTS_TAG" != "$EXP_TAG" ] && OUTSUB="eval_${EXP_TAG}"
[ "$TAGS" != "$EXP_TAG" ] && OUTSUB="${OUTSUB}_compare"
OUTSUB="$OUTSUB${LABEL:+_$LABEL}"
RUNS=()
for tag in $TAGS; do
  for d in evaluation/*_st${MAX_STEPS}_${tag}/; do
    n=$(basename "$d"); f="$d${LABEL:+$LABEL/}trajectories.jsonl"; [ -f "$f" ] || continue
    RUNS+=("$n=$f")
  done
done
[ -z "$LABEL" ] && [ -f evaluation/A_fullref/trajectories.jsonl ] && RUNS+=("A_fullref=evaluation/A_fullref/trajectories.jsonl")
echo "[analyze] tags: $TAGS | label: ${LABEL:-final} | reference: $REF | runs: ${RUNS[*]}"
python scripts/threshold/s05_analyze_eval.py --params "$PARAMS" --runs "${RUNS[@]}" --pool_seeds --reference "$REF" --out_subdir "$OUTSUB"
# Hypothesis tests (exact McNemar, paired permutation, Holm, Wilson, Fisher on collapse counts) and
# the seed-level table. COMPARE: "X:Y" pairs to test (default: every variant vs the reference).
python scripts/threshold/s06_stats.py --runs "${RUNS[@]}" --reference "$REF" \
  --out "$THRESHOLD_ARTIFACTS_DIR/$OUTSUB" ${COMPARE:+--compare $COMPARE}
