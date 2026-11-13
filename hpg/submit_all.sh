#!/bin/bash
# Submit the pipeline with Slurm dependencies (run from anywhere).
#
#   bash hpg/submit_all.sh                  # data -> reward prep -> pilot, then STOP for review
#   bash hpg/submit_all.sh --from prep      # data/ already built
#   bash hpg/submit_all.sh --from train     # after a good pilot: TRAIN_VARIANTS x SEEDS -> eval -> analyze
#   bash hpg/submit_all.sh --no-pilot       # everything in one go (not recommended the first time)
#   bash hpg/submit_all.sh --array 2-3      # only some (variant, seed) runs; indices are printed below
#   bash hpg/submit_all.sh --exp orig ...   # another experiment (hpg/exp_orig.sh); default: neg
set -euo pipefail
# --exp must be known before config.sh is read (it picks hpg/exp_<name>.sh)
args=("$@")
for ((k=0; k<${#args[@]}; k++)); do
  if [ "${args[$k]}" = "--exp" ]; then export HPG_EXP="${args[$((k+1))]}"; fi
done
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"; mkdir -p logs
FROM=data; PILOT=1; ARRAY="0-$(( $(n_jobs) - 1 ))"
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift ;;
    --exp) shift ;;   # handled above
    --no-pilot) PILOT=0 ;;
    --array) ARRAY="$2"; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac; shift
done
case "$FROM" in data|prep|train) ;; *) echo "--from must be data, prep or train"; exit 1 ;; esac
if [ "$ARTIFACTS_TAG" != "$EXP_TAG" ] && [ "$FROM" != train ]; then
  echo "experiment $HPG_EXP reuses the reward files of experiment $ARTIFACTS_TAG ($THRESHOLD_ARTIFACTS_DIR);"
  echo "build them there (--exp $ARTIFACTS_TAG --from prep), then run this one with --from train"; exit 1
fi
check_budget
echo "experiment: $HPG_EXP (tag $EXP_TAG, params $PARAMS, artifacts $THRESHOLD_ARTIFACTS_DIR)"
echo "variants: ${TRAIN_VARIANTS[*]} | seeds: ${SEEDS[*]} | MAX_STEPS=$MAX_STEPS | partition $GPU_PARTITION"
for i in $(seq 0 $(( $(n_jobs) - 1 ))); do echo "  [$i] $(job_for_index "$i")"; done
common=(--account="$HPG_ACCOUNT" --qos="$HPG_QOS" --parsable)
gpu=("${common[@]}" --partition="$GPU_PARTITION")
dep=()

if [ "$FROM" = data ]; then
  j=$(sbatch "${gpu[@]}" --time="$DATA_TIME" hpg/01_prepare_data.sbatch); echo "data          $j"
  dep=(--dependency="afterok:$j")
fi
if [ "$FROM" = data ] || [ "$FROM" = prep ]; then
  j=$(sbatch "${common[@]}" "${dep[@]}" hpg/02_reward_prep.sbatch); echo "reward prep   $j"
  dep=(--dependency="afterok:$j")
  if [ -n "$BASELINE_ADAPTER" ]; then
    r=$(sbatch "${gpu[@]}" --time="$EVAL_TIME" "${dep[@]}" hpg/05_eval_reference.sbatch); echo "eval A_fullref $r"
  fi
  if [ "$PILOT" = 1 ]; then
    p=$(sbatch "${gpu[@]}" --time="$PILOT_TIME" "${dep[@]}" hpg/10_pilot.sbatch); echo "pilot         $p"
    echo
    echo "Stopping here. Read logs/lacdm-reward-prep_*.out (all PASS?) and logs/lacdm-thr-pilot_*.out,"
    echo "set TRAIN_TIME from the pilot's seconds/step, then:  bash hpg/submit_all.sh --from train"
    exit 0
  fi
fi
t=$(sbatch "${gpu[@]}" --time="$TRAIN_TIME" --array="$ARRAY" "${dep[@]}" hpg/20_train.sbatch); echo "train         $t (array $ARRAY)"
e=$(sbatch "${gpu[@]}" --time="$EVAL_TIME" --array="$ARRAY" --dependency="aftercorr:$t" hpg/30_eval.sbatch); echo "eval          $e"
a=$(sbatch "${common[@]}" --dependency="afterany:$e" hpg/40_analyze.sbatch); echo "analyze       $a"
