#!/bin/bash
# Experiment "orig": the round-1 severity rules (no negation handling), to compare C and D before and
# after the fix on the same seeds. A and B do not use severity, so they are not repeated here: the
# analysis takes A and B from experiment "neg".
EXP_TAG=orig
PARAMS=configs/threshold/params_orig.yaml
MAX_STEPS=900
TRAIN_VARIANTS=(C D)
SEEDS=(269 270 271 272)
