#!/bin/bash
# Experiment "state" (README_STATE.md, stage 3c): does a better patient-state format help after GRPO?
# Same reward as round 3's deciding baseline (A_fix), lenient parser, validation-based checkpoint,
# collapse guard; only environment.state_format differs. Pick the formats from the fixed-evidence
# results (hpg/55_fixed_evidence.sbatch) before submitting: keep A_fix (s0) and the best one or two.
# Needs value_model.joblib in the artifacts for s3 (hpg/50_state_mining.sbatch).
EXP_TAG=state
ARTIFACTS_TAG=neg
PARAMS=configs/threshold/params.yaml
MAX_STEPS=900
TRAIN_VARIANTS=(A_fix A_fix_s2)
SEEDS=(269 270 271)
EXP_REF=A_fix_state
EXP_OVERRIDES="environment.lenient_parsing=true \
training.metric_for_best_model=all/macro_f1 training.greater_is_better=true \
training.load_best_model_at_end=true \
training.collapse_guard.enabled=true"
