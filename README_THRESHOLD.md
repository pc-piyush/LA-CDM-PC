# Threshold-aware rewards for LA-CDM (Llama 8B Instruct, UF HiPerGator): quick start

This branch adds a reward to LA-CDM's decision agent that depends on the patient's state. Each test
request is scored against Pauker–Kassirer decision thresholds, using a calibrated model of
p(diagnosis | what is known so far). Misses can be weighted by severity. Everything is trained from
scratch on UFRC's shared Llama 8B Instruct (`/data/ai/models/nlp/llama`), the baseline included.

**Full methods, design, step-by-step instructions and the issues-and-fixes list:
[docs/THRESHOLD_PIPELINE.md](docs/THRESHOLD_PIPELINE.md).**

**Follow-on study (patient-state formats, redundant tests, test value): [README_STATE.md](README_STATE.md).**

## Variants

| Name | Reward | Advantages |
| --- | --- | --- |
| A | LA-CDM: diagnosis + format + flat test cost | std-scaled |
| B | diagnosis + format + threshold test reward | std-scaled |
| C | severity-weighted diagnosis + format + threshold test reward | unscaled |
| D | C + potential-based shaping | unscaled |
| B_cost (optional) | B + flat test cost | std-scaled |

`hpg/config.sh` sets `TRAIN_VARIANTS` (A B C D), `SEEDS` (269 270) and `MAX_STEPS` (900, a multiple of
300). Each Slurm array index is one (variant, seed) run, named `<variant>_s<seed>_st<steps>`.

## Commands, start to finish

```bash
# once: access to PhysioNet MIMIC-IV-Ext-CDM and a HiPerGator GPU group
cd /blue/<group>/$USER && git clone <your fork> LA-CDM && cd LA-CDM && git checkout threshold-reward
nano hpg/config.sh                         # HPG_ACCOUNT and paths
bash hpg/setup_env.sh                      # .venv for Blackwell GPUs (torch 2.7+cu128, vLLM 0.9.2)
bash hpg/find_model.sh                     # UFRC's shared Llama 8B Instruct (HF format); set MODEL_PATH
bash scripts/threshold/smoke_test.sh       # CPU, synthetic data
sbatch --account=<group> --partition=hpg-b200 hpg/check_env.sbatch   # must print "check_env: ALL OK"
#   if it notes the eos token: bash hpg/fix_tokenizer_eos.sh and update MODEL_PATH

# data: PhysioNet download -> ConvertPhysionet.py (MIMIC-CDM repo) -> set MIMIC_CDM_DIR in config.sh
bash hpg/submit_all.sh                     # data -> reward prep -> pilot (A and C), then stops
# read the three logs (guide, step 3), set TRAIN_TIME from the pilot, then:
bash hpg/submit_all.sh --from train        # all runs -> evaluation -> analysis
```

## Pipeline stages

| Stage | Script | Hardware | Output |
| --- | --- | --- | --- |
| Environment check | `hpg/check_env.sbatch` | GPU, minutes | log |
| Data | `hpg/01_prepare_data.sbatch` | GPU, ~1 h | `data/{train,val,test}.csv`, `data/lab_test_mapping.csv` |
| Reward prep | `hpg/02_reward_prep.sbatch` → `scripts/threshold/s01`–`s04` | CPU | `artifacts/threshold/`: state model, thresholds, severity, replay checks |
| Pilot | `hpg/10_pilot.sbatch` | GPU, ~1 h × 2 | seconds/step; reward scale of A vs C |
| Train | `hpg/20_train.sbatch` (array) | GPU, MAX_STEPS × s/step | `outputs/<run>/` (LoRA adapter, checkpoints) |
| Evaluate | `hpg/30_eval.sbatch` (array) | GPU, 1–2 h | `evaluation/<run>/test_metrics.json`, `trajectories.jsonl` |
| Analyze | `hpg/40_analyze.sbatch` → `s05` | CPU | `artifacts/threshold/eval/results.psv`, `per_run.psv`, `by_severity.psv` |

Output tables are pipe-delimited with every field quoted. Read them with `pd.read_csv(path, sep="|")`.

Before the main runs, review the values marked `REVIEW` in `configs/threshold/params.yaml`: the harm
ratios and the severity rules.
