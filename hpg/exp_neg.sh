#!/bin/bash
# Experiment "neg": severity rules WITH negation handling (the corrected version). Main experiment.
EXP_TAG=neg
PARAMS=configs/threshold/params.yaml
MAX_STEPS=900                      # multiple of 300; -1 = LA-CDM's full schedule
TRAIN_VARIANTS=(A B C D)           # array index = variant_position * n_seeds + seed_position
SEEDS=(269 270 271 272)
