#!/bin/bash
# ---------------------------------------------------------------------------
# HiPerGator settings for LA-CDM + threshold rewards. Edit once; every hpg/* script sources it.
# Experiment settings (variants, seeds, steps, params) live in hpg/exp_<name>.sh, picked by HPG_EXP.
# ---------------------------------------------------------------------------

# --- Slurm account ----------------------------------------------------------
# Your group (or the course group). `module load ufrc; slurmInfo -g <group>` shows its GPU allocation.
export HPG_ACCOUNT="${HPG_ACCOUNT:-uf-odsri}"
export HPG_QOS="${HPG_QOS:-$HPG_ACCOUNT}"
export HPG_USER="${USER:-$(id -un)}"
# Group whose /blue space holds the repo, model copy, data and caches. Defaults to the Slurm account;
# set it separately to charge a different group's allocation while keeping files where they are.
export HPG_STORAGE_GROUP="${HPG_STORAGE_GROUP:-cai6734}"

# --- Locations (all on /blue: $HOME has a small quota) ---------------------
export REPO_DIR="${REPO_DIR:-/blue/$HPG_STORAGE_GROUP/$HPG_USER/LA-CDM}"
export ENV_ACTIVATE="${ENV_ACTIVATE:-source $REPO_DIR/.venv/bin/activate}"   # created by hpg/setup_env.sh
export MODULES="${MODULES:-}"                                                # usually empty (wheels bundle CUDA)
export HF_HOME="${HF_HOME:-/blue/$HPG_STORAGE_GROUP/$HPG_USER/hf_cache}"
# Llama 8B Instruct in Hugging Face format. UFRC hosts Llama models under /data/ai/models/nlp/llama
# (see docs.rc.ufl.edu/quickstart/ai_models); `bash hpg/find_model.sh` lists the HF-format 8B Instruct
# folders. Read-only use from /data is fine; copying to /blue is optional.
export MODEL_PATH="${MODEL_PATH:-/blue/cai6734/piyushchaudhari/models/Meta-Llama-3-8B-Instruct-hf-eot}"
# Folder with the 4 <condition>_hadm_info_first_diag.pkl files + lab_test_mapping, produced by
# ConvertPhysionet.py (MIMIC-CDM repo) from the PhysioNet MIMIC-IV-Ext-CDM download.
export MIMIC_CDM_DIR="${MIMIC_CDM_DIR:-/blue/cai6734/piyushchaudhari/mimic-iv-ext-cdm}"

# --- GPU -------------------------------------------------------------------
# hpg-b200 (180 GB, sm_100) is the target. hpg-rtx6000 (96 GB, sm_120) is a fallback: vLLM's
# prebuilt kernels cover sm_120 less well, so run check_env there first. hpg-turin's 24 GB L4 is
# too small for 8B training + vLLM.
export GPU_PARTITION="${GPU_PARTITION:-hpg-b200}"
# Leave empty. If vLLM fails on Blackwell with an attention-kernel error, try XFORMERS or FLASHINFER.
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-}"
export DATA_TIME="${DATA_TIME:-03:00:00}"
export PILOT_TIME="${PILOT_TIME:-04:00:00}"
export TRAIN_TIME="${TRAIN_TIME:-24:00:00}"   # a run that hits this resumes from its last checkpoint when resubmitted
export EVAL_TIME="${EVAL_TIME:-04:00:00}"

# --- Experiment ------------------------------------------------------------
# Each experiment has its own settings file, hpg/exp_<name>.sh (tag, params, variants, seeds, steps).
# Choose one with HPG_EXP (submit_all.sh --exp <name>, or HPG_EXP=<name> sbatch ...). Jobs read the
# file named by HPG_EXP, so editing one experiment never changes another's queued jobs.
export HPG_EXP="${HPG_EXP:-neg}"
_EXP_FILE="$(dirname "${BASH_SOURCE[0]}")/exp_${HPG_EXP}.sh"
if [ ! -f "$_EXP_FILE" ]; then echo "no experiment file $_EXP_FILE" >&2; return 1 2>/dev/null || exit 1; fi
# Experiment-scoped settings come only from the experiment file, never from an earlier export.
unset EXP_OVERRIDES ARTIFACTS_TAG EXP_REF
# shellcheck disable=SC1090
source "$_EXP_FILE"
# ARTIFACTS_TAG lets an experiment reuse another's reward files (round 3 reads artifacts/threshold_neg).
# EXP_OVERRIDES (from the experiment file) and EXTRA_OVERRIDES (from the environment, e.g. for a
# one-off evaluation) are Hydra overrides added to every train / eval / pilot command.
ARTIFACTS_TAG="${ARTIFACTS_TAG:-$EXP_TAG}"
EXP_OVERRIDES="${EXP_OVERRIDES:-}"
export EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"
export EXP_TAG PARAMS MAX_STEPS ARTIFACTS_TAG EXP_OVERRIDES
export THRESHOLD_ARTIFACTS_DIR="artifacts/threshold_${ARTIFACTS_TAG}"
export WANDB_MODE="${WANDB_MODE:-offline}"    # online | offline | disabled

# Optional: an already-trained LA-CDM adapter to evaluate as an extra reference ("A_fullref").
# Not needed when starting fresh.
export BASELINE_ADAPTER="${BASELINE_ADAPTER:-}"

# ---------------------------------------------------------------------------
variant_overrides() {
  # Hydra overrides for a variant name
  case "$1" in
    A)      echo "reward_function=defaults training.scale_rewards=true" ;;
    A_fix)  echo "reward_function=defaults_fix training.scale_rewards=true" ;;
    B)      echo "reward_function=threshold_B training.scale_rewards=true" ;;
    B_cost) echo "reward_function=threshold_B_cost training.scale_rewards=true" ;;
    C)      echo "reward_function=threshold_C training.scale_rewards=false" ;;
    D)      echo "reward_function=threshold_D training.scale_rewards=false" ;;
    B_miss) echo "reward_function=threshold_B_miss training.scale_rewards=false" ;;
    # patient-state formats (README_STATE.md); A_fix reward
    A_fix_s1) echo "reward_function=defaults_fix training.scale_rewards=true environment.state_format=s1" ;;
    A_fix_s2) echo "reward_function=defaults_fix training.scale_rewards=true environment.state_format=s2" ;;
    A_fix_s3) echo "reward_function=defaults_fix training.scale_rewards=true environment.state_format=s3" ;;
    *)      echo "unknown variant $1" >&2; return 1 ;;
  esac
}

all_overrides() {
  # variant overrides + experiment-wide overrides + one-off overrides
  echo "$(variant_overrides "$1") $EXP_OVERRIDES $EXTRA_OVERRIDES"
}

n_jobs() { echo $(( ${#TRAIN_VARIANTS[@]} * ${#SEEDS[@]} )); }

job_for_index() {
  # array index -> "VARIANT SEED RUN_NAME"
  local i=$1 ns=${#SEEDS[@]}
  local v=${TRAIN_VARIANTS[$(( i / ns ))]} sd=${SEEDS[$(( i % ns ))]}
  echo "$v $sd ${v}_s${sd}_st${MAX_STEPS}_${EXP_TAG}"
}

check_budget() {
  if [ "$MAX_STEPS" != "-1" ] && [ $(( MAX_STEPS % 300 )) -ne 0 ]; then
    echo "MAX_STEPS=$MAX_STEPS is not a multiple of 300: runs would stop mid-cycle" >&2; return 1
  fi
}

hpg_setup() {
  set -euo pipefail
  cd "$REPO_DIR"
  if [ -n "$MODULES" ]; then module load $MODULES; fi
  eval "$ENV_ACTIVATE"
  export VLLM_USE_V1=0                 # LA-CDM's trainer syncs weights through vLLM's V0 engine
  export TOKENIZERS_PARALLELISM=false
  export HYDRA_FULL_ERROR=1            # full Python traceback instead of "Error executing job with overrides"
  export HF_HOME WANDB_MODE MODEL_PATH
  if [ -n "$VLLM_ATTENTION_BACKEND" ]; then export VLLM_ATTENTION_BACKEND; else unset VLLM_ATTENTION_BACKEND; fi
  mkdir -p logs
  echo "[hpg] host=$(hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none} repo=$REPO_DIR exp=$HPG_EXP (tag $EXP_TAG, params $PARAMS, artifacts $THRESHOLD_ARTIFACTS_DIR)"
}

preflight() {
  # Fail fast, with a clear message, before loading an 8B model. Usage: preflight <variant>
  local v="${1:-A}" ok=1
  [ -f "$MODEL_PATH/config.json" ] || { echo "[preflight] MODEL_PATH=$MODEL_PATH has no config.json (run hpg/find_model.sh, set MODEL_PATH)" >&2; ok=0; }
  for f in data/train.csv data/val.csv data/test.csv data/lab_test_mapping.csv; do
    [ -f "$f" ] || { echo "[preflight] missing $f (run hpg/01_prepare_data.sbatch)" >&2; ok=0; }
  done
  if [ "$v" != A ] && [ "$v" != A_fix ]; then
    for f in state_model.joblib thresholds.psv severity.psv; do
      [ -f "$THRESHOLD_ARTIFACTS_DIR/$f" ] || { echo "[preflight] missing $THRESHOLD_ARTIFACTS_DIR/$f (run hpg/02_reward_prep.sbatch for experiment $HPG_EXP first)" >&2; ok=0; }
    done
  fi
  if [[ "$v" == *_s3 ]]; then
    [ -f "$THRESHOLD_ARTIFACTS_DIR/value_model.joblib" ] || { echo "[preflight] missing $THRESHOLD_ARTIFACTS_DIR/value_model.joblib (run hpg/50_state_mining.sbatch)" >&2; ok=0; }
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local gpu mem
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "[preflight] GPU: $gpu, ${mem} MiB"
    if [ "${mem:-0}" -lt 40000 ] && [ "${ALLOW_SMALL_GPU:-0}" != 1 ]; then
      echo "[preflight] this GPU has <40 GB; an 8B model + vLLM on one GPU will run out of memory." >&2
      echo "[preflight] submit with --partition=hpg-b200 (check: slurmInfo -g $HPG_ACCOUNT). ALLOW_SMALL_GPU=1 overrides." >&2
      ok=0
    fi
  fi
  [ "$ok" = 1 ] || exit 1
  echo "[preflight] OK for variant $v"
}