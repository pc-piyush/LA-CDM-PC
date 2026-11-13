#!/bin/bash
# Experiment "r3" (round 3): is the threshold reward still better once the LA-CDM baseline is fixed?
#   A      LA-CDM's reward (paper)
#   A_fix  A, but failed episodes (no diagnosis) pay no test cost
#   B      threshold test reward
#   D      B + severity-weighted misses (negation-aware rules) + shaping
# Optional: add B_miss (B with a flat -0.75 miss penalty) to TRAIN_VARIANTS.
# Every variant uses the lenient action parser, validation every 100 steps with the checkpoint chosen
# by validation macro-F1, and the collapse guard. Reward files are reused from experiment "neg"
# (same params.yaml), so start from training:  bash hpg/submit_all.sh --exp r3 --from train
EXP_TAG=r3
ARTIFACTS_TAG=neg
PARAMS=configs/threshold/params.yaml
MAX_STEPS=900
TRAIN_VARIANTS=(A A_fix B D)
SEEDS=(269 270 271 272)
EXP_REF=A_fix_r3      # analysis reference: the deciding comparison is threshold variants vs A_fix
EXP_OVERRIDES="environment.lenient_parsing=true \
training.metric_for_best_model=all/macro_f1 training.greater_is_better=true \
training.load_best_model_at_end=true \
training.collapse_guard.enabled=true"
