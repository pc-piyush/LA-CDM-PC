# Threshold-aware rewards for LA-CDM: methods, pipeline, issues and fixes

A fresh-start guide. Everything is built from scratch on UF HiPerGator: environment, data, baseline and new
variants, all on the Llama 8B Instruct model UFRC hosts under `/data/ai/models/nlp/llama`. Code: branch `threshold-reward` of LA-CDM (Bani-Harouni et al.,
ICLR 2026).

**Status.**
- **Tested:** the CPU steps (state model, thresholds, severity, offline replay, analysis) run end to end
  on synthetic data in the MIMIC-IV-Ext-CDM format, and all checks pass.
- **Not yet run:** the environment install, data preparation, training and evaluation could not be run
  where this was written. `hpg/check_env.sbatch` and the pilot are their first real runs.

---

## 1. Question and design

LA-CDM's decision agent is trained with GRPO. It gets a fixed reward for a correct diagnosis and a fixed
per-test cost (`R_cost = −Σ c(t)`), whatever the patient's state when the test was ordered. We replace
the flat cost with a reward based on the patient's state: a calibrated statistical model estimates
p(diagnosis | history + tests revealed so far), and each test request is scored against classic
Pauker–Kassirer decision thresholds. A miss can also be weighted by the patient's severity.

Qwen models aren't permitted on HiPerGator, and no LA-CDM checkpoint exists for Llama. The study is
therefore a **method comparison under a fixed training budget**. The baseline (A, LA-CDM's own reward)
and every new variant are trained from scratch with the same steps, seeds and hyperparameters, then
evaluated on the full test split.

---

## 2. Background: what LA-CDM does (unchanged here)

- **Data:** MIMIC-IV-Ext-CDM, 2,400 patients, 4 abdominal diagnoses, stratified 80/10/10 split (seed 269):
  1,920 train, 240 validation, 240 test.
- **Tests:** 12 orderable tests (7 lab panels, CT, MRI, radiograph, ultrasound, physical exam).
- **Agents:** one LoRA-adapted LLM plays two roles. The hypothesis agent states a hypothesis and a
  confidence. The decision agent requests a test or gives a diagnosis.
- **Training:** a cyclic schedule of 100 steps each: decision-agent GRPO → hypothesis-agent SFT →
  confidence-calibration GRPO. 8 rollouts per patient per GRPO group.
- **Decision-agent reward:** diagnosis (correct 1, else 0) + format (valid 1) + test cost (−Σ c(t)).

---

## 3. Methods

### 3.1 Patient-state model

A multinomial logistic regression for p(d | history, revealed tests), d ∈ {appendicitis, cholecystitis,
diverticulitis, pancreatitis}.

- **Inputs are the agent's own strings.** Records are loaded through LA-CDM's `MIMICCDMDataset`, so the
  model sees exactly the text the environment shows.
- **Features** (`src/threshold/features.py`):
  - History summary: TF-IDF (1–2-grams, ≤3,000 terms). Always present.
  - Each lab panel: one robust z-score per analyte (median / IQR from train, clipped at ±5), plus a
    missing flag per analyte. Values are parsed with the analyte names from the lab mapping.
  - Each imaging test and the physical exam: TF-IDF (≤500 terms each).
  - One "revealed" indicator per test. Unrevealed tests contribute zeros.
- **Training on partial information:** each training patient appears 16 times. One copy has no tests
  revealed, one has all available tests, and 14 have random subsets of varying density. The model can
  therefore score any state the agent can reach.
- **Model selection and calibration:**
  - L2 strength C is chosen from {0.03, 0.1, 0.3, 1} by validation NLL on masked validation copies.
  - The model is then temperature-scaled on the same validation rows.
  - Reported: NLL and ECE before and after calibration, plus a reliability table.
- **No leakage:** the model is fitted on train and calibrated on val. Test is never touched.

### 3.2 Test characteristics by cross-fitting

For each test t and disease d we need a sensitivity and specificity. We estimate them from data,
relative to what the state model can learn from each test:

1. Split train into 5 folds. For each fold, refit the model (same C) on the other 4.
2. For each held-out patient, each available test t, and 4 random contexts S of already-known tests
   (including none), compute Δ = p(·|S ∪ {t}) − p(·|S).
3. Test t is "positive for d" when Δ_d > 0. Then:
   - sens(t, d) = P(positive for d | true d)
   - spec(t, d) = P(not positive for d | true ≠ d)

Both use Laplace smoothing and are clipped to [0.02, 0.98]. To use published values instead, edit
`test_params.psv` and run `s02_estimate_thresholds.py --reuse_test_params`.

### 3.3 Pauker–Kassirer thresholds

Notation: s = sensitivity, f = 1 − specificity, h = H/N (harm of a false positive relative to a missed
disease, N = 1), T = test harm in the same units, where T = 0.1 × |LA-CDM cost|.

```latex
P_t = \frac{f h + T}{s + f h}, \qquad P_{tt} = \frac{(1-f) h - T}{(1-f) h + (1-s)}
```

- Testing is justified for d when P_t ≤ p(d) ≤ P_tt.
- If P_t ≥ P_tt, the test can never change management for d (empty window).
- The formulas were checked against a published worked example (s = 0.90, spec = 0.85, h = 0.1,
  T = 0.02 → P_t = 0.038, P_tt = 0.351).

**Multi-class rule.**
- `any` (default): a test is justified if its window contains p(d) for at least one disease.
- `top` (ablation): only the current most likely disease counts.

### 3.4 Rewards (`src/reward_function/threshold_reward.py`)

| Component | Definition | Default |
| --- | --- | --- |
| `ThresholdTestReward` | For each test in request order: p = state model given the tests already revealed; +a if justified, −b if not. If the agent diagnoses while some still-available test is justified: −c. | a = 0.05, b = 0.05, c = 0.1 |
| `SeverityDiagnosisReward` | Correct: +1. Wrong or no diagnosis: −0.5 × w(severity). | w = 1.0 / 1.5 / 2.0 for levels 0 / 1 / 2 |
| `PotentialShapingReward` | 0.2 × [Φ(final state) − Φ(no tests)], Φ = log max(p(true d), 0.01) | scale 0.2 |
| `FormatReward` | unchanged from LA-CDM | |

Test cost does not disappear in variant B. It enters through T, which narrows the window for
expensive tests.

### 3.5 Severity proxy (`src/threshold/severity.py`)

Computed for the true diagnosis, using all of the patient's data. This privileged information is used
only in the training reward, never at inference.

| Level | Rule |
| --- | --- |
| 2: organ dysfunction | creatinine > 2.0 mg/dL, or platelets < 100 K/µL (an INR > 1.5 rule exists, but INR is in none of LA-CDM's lab panels) |
| 1: local complication | appendicitis: perforation, abscess, phlegmon or free air on imaging; cholecystitis: gangrene, emphysematous, pericholecystic fluid or abscess on imaging, or WBC > 18; diverticulitis: perforation, abscess, fistula, free air or obstruction; pancreatitis: necrosis, pseudocyst, pleural effusion or peripancreatic collection, or BUN > 25 |
| 0 | none of the above |

These are proxies for BISAP, the Tokyo grade, complicated appendicitis and Hinchey stage, not the
validated scores. They are marked `REVIEW` in `configs/threshold/params.yaml`.

### 3.6 Advantage normalization

LA-CDM computes the decision agent's advantage as (r − mean_group) / (std_group + 1e-4), once per
trajectory. The flag `training.scale_rewards` keeps this (true) or drops the division (false). Variants
C and D use false (section 7, issues 3–5).

---

## 4. Experimental design

| Choice | Setting | Why |
| --- | --- | --- |
| Variants | A (LA-CDM reward), B (threshold test reward), C (B + severity-weighted misses, unscaled), D (C + shaping, unscaled); optional B_cost (B + flat cost) | Isolates each component |
| Training | all variants from scratch on the shared Llama 8B Instruct, LoRA r = 8, LA-CDM's hyperparameters | Same starting point for everyone |
| Budget | `MAX_STEPS` = 900 (3 full cycles) for every run | Cost scales with optimizer steps, not with how many patients are in the pool |
| Training data | full training split (1,920 patients) | At a fixed step budget, more patients cost nothing and reduce memorization |
| Budget granularity | multiple of 300, enforced | Every run completes whole DA → SFT → calibration cycles |
| Seeds | 2 per variant (269, 270) | For a method comparison, run-to-run variance matters more than training length |
| Evaluation | full test split (240), 1 trajectory per patient | Already small; evaluation is cheap |
| Statistics | bootstrap over patients (1,000×), pooling seeds; paired differences vs A | Same patients in every run |
| State model, thresholds | fitted once on train/val, shared by all variants | They are part of the reward, not the policy |
| Optional check | A and the best variant at full budget (`MAX_STEPS=-1`) | Denser rewards often help early; the ranking may change later |

Approximate test-set composition, from the MIMIC-CDM class balance: ~96 appendicitis, ~65 cholecystitis,
~54 pancreatitis, ~26 diverticulitis. Diverticulitis F1 and the severe-patient metrics will be noisy.

**Primary metrics:** macro-F1, accuracy, mean test cost (USD), tests per patient.
**Secondary:**
- share of tests ordered inside their window
- premature-stop rate
- accuracy by severity level
- miss rate among severe patients (level ≥ 1)
- ECE

---

## 5. From zero to results on HiPerGator

### Step 0: Access (start these first; they have lead times)

| What | Where | Note |
| --- | --- | --- |
| PhysioNet credentialed access + signed data use agreement for MIMIC-IV-Ext-CDM | physionet.org (CITI human-subjects course required) | Approval can take days to weeks. Confirm the agreement allows processing on HiPerGator. |
| HiPerGator account and a group with GPU allocation | UFRC; `module load ufrc; slurmInfo -g <group>` | Ask your instructor which group to charge |
| Llama 8B Instruct | already on HiPerGator: `/data/ai/models/nlp/llama` ([UFRC AI models](https://docs.rc.ufl.edu/quickstart/ai_models/)) | No download. Read the README in the model folder for its license terms. |
| Weights & Biases account (optional) | wandb.ai | The default `WANDB_MODE=offline` works without it |

### Step 1: Code and environment (about 1 hour)

```bash
cd /blue/<group>/$USER
git clone <your fork of LA-CDM> LA-CDM && cd LA-CDM && git checkout threshold-reward
nano hpg/config.sh          # HPG_ACCOUNT; check the /blue paths
bash hpg/setup_env.sh       # creates .venv: torch 2.7.0+cu128, vLLM 0.9.2, transformers 4.51.3, TRL 0.15.2
bash hpg/find_model.sh      # lists HF-format 8B Instruct folders under /data/ai/models/nlp/llama
nano hpg/config.sh          # MODEL_PATH = the folder you pick
bash scripts/threshold/smoke_test.sh                                   # CPU, synthetic data, ~1 min
sbatch --account=<group> --partition=hpg-b200 hpg/check_env.sbatch     # must end with "check_env: ALL OK"
```

**Which model folder.** It must be Hugging Face format: `config.json`, tokenizer files and
`*.safetensors`. Meta's original `consolidated.*.pth` checkpoints won't load in vLLM or transformers.
UFRC's listing names Llama 2 and Llama 3 (added April 2024), so the shared copy is probably
Llama 3 8B Instruct, not 3.1. That is fine for LA-CDM: its prompts stay under 4,096 tokens, inside
Llama 3's 8,192-token context. `find_model.sh` prints each folder's context length: 131,072 means 3.1,
8,192 means 3. Name the exact model in the write-up.

`check_env` first checks the model folder is in Hugging Face format, then runs four checks:
1. PyTorch has kernels for the GPU.
2. vLLM's V0 engine loads Llama and generates text.
3. The V0 weight-sync path that LA-CDM's trainer uses exists.
4. One LoRA forward and backward pass runs in bf16.

It also prints the tokenizer's end-of-sequence token. If it prints a NOTE that it isn't `<|eot_id|>`,
run `bash hpg/fix_tokenizer_eos.sh` and point `MODEL_PATH` at the folder it prints (issue 18).

If check 2 fails with an attention-kernel error, set `VLLM_ATTENTION_BACKEND=XFORMERS` (or `FLASHINFER`)
in `config.sh` and rerun.

### Step 2: Data (about 1 hour after access is granted)

1. Download MIMIC-IV-Ext-CDM from PhysioNet to `/blue/<group>/$USER/mimic-iv-ext-cdm/`.
2. Convert it with the MIMIC-CDM repository's Option 1:
   - Clone `github.com/paulhager/MIMIC-Clinical-Decision-Making-Dataset`.
   - Make a separate Python 3.10 venv and run `pip install --no-deps -r requirements.txt`.
   - Set `base_new` in `ConvertPhysionet.py` to the download folder.
   - Run `python ConvertPhysionet.py`.
3. Point `MIMIC_CDM_DIR` in `config.sh` at the folder holding the four
   `<condition>_hadm_info_first_diag.pkl` files and the lab test mapping.

`hpg/01_prepare_data.sbatch` (submitted in step 3) then:
- runs LA-CDM's stratified split;
- copies the lab mapping;
- writes the history summaries with the same Llama model through vLLM (LA-CDM's prompt and sampling, seeded per
  patient).

### Step 3: Data → reward preparation → pilot

```bash
bash hpg/submit_all.sh       # prints the run table, submits data -> reward prep -> pilot, then stops
```

Check three logs before going further.

**`logs/lacdm-data_*.out`:** 1,920 / 240 / 240 patients, all four labels in each split, no missing
summaries.

**`logs/lacdm-reward-prep_*.out` and `artifacts/threshold/`:**
1. `state_model_report.json`: calibrated validation ECE should be low (a few %).
2. `thresholds.psv`: look for implausible windows and note the empty ones. `thresholds_sensitivity.psv`
   shows how the windows move when the harm ratios are halved or doubled.
3. `severity.psv`: the level distribution per diagnosis, and how many patients had every input.
   Spot-check about 20 rows with `severity` 1: the `evidence` column shows the sentence that triggered
   each imaging flag. Expect a minority of patients at level 1 or 2, not most of them.
4. Offline replay, for each of B, C and D, should print **PASS** for:
   - the reward varies within GRPO groups;
   - a threshold-following policy beats random ordering and ordering every test;
   - severity reaches advantages only when unscaled (C and D).

**`logs/lacdm-thr-pilot_*_{0,1}.out`:** 30 decision-agent steps each for A and C.
1. Both run to the end.
2. C's `reward_std` and loss are in a sensible range compared with A's.
3. Seconds per step: set `TRAIN_TIME` ≈ `MAX_STEPS` × s/step × 1.3 + 30 min.

### Step 4: Main runs, evaluation, analysis

```bash
bash hpg/submit_all.sh --from train      # (variants x seeds) training jobs -> evaluation -> analysis
```

- A job that hits its time limit resumes from its last checkpoint (saved every 100 steps) when you
  resubmit that array index:
  `sbatch --account=<group> --partition=hpg-b200 --time=<TRAIN_TIME> --array=<index> hpg/20_train.sbatch`
- Once A is evaluated, rerun `sbatch --account=<group> hpg/02_reward_prep.sbatch`. This adds a replay of
  A's real trajectories: the share of its tests that were justified.
- Optional full-budget check:
  `MAX_STEPS=-1 TRAIN_VARIANTS="A C" SEEDS=269 bash hpg/submit_all.sh --from train`

### Experiments: `neg` (corrected severity) and `orig` (round-1 severity)

Each experiment has a settings file, `hpg/exp_<name>.sh`, holding its tag, params file, variants, seeds and
step budget. Run names end in the tag (`C_s271_st900_neg`), and each experiment keeps its reward files
in `artifacts/threshold_<tag>/`, so two experiments never overwrite each other. Pick one with
`--exp <name>` on `submit_all.sh` (default `neg`), or `HPG_EXP=<name> sbatch ...` for a single job.

| Experiment | Severity rules | Variants | Seeds | Purpose |
| --- | --- | --- | --- | --- |
| `neg` | negation-aware (`params.yaml`) | A, B, C, D | 269–272 | main result |
| `orig` | round 1, no negation (`params_orig.yaml`, `negation: false`) | C, D | 269–272 | C and D before vs after the fix |
| `r3` | negation-aware (reuses `threshold_neg`) | A, A_fix, B, D | 269–272 | fixed baseline (see Round 3 below) |

A and B don't use severity, so they run only under `neg` and serve as the shared baseline.

Compare everything in one table, using the corrected severity labels for the "missed severe" metric:
```bash
HPG_EXP=neg ANALYZE_TAGS="neg orig" sbatch --account=<group> hpg/40_analyze.sbatch
# -> artifacts/threshold_neg/eval_compare/results.psv  (variants A_neg, B_neg, C_neg, D_neg, C_orig, D_orig)
```

### Round 3 (`r3`): does the threshold reward still help against a fixed baseline?

Rounds 1–2 compared against an A that was probably handicapped by two problems (issues 31–32,
identified in a classmate's fork, `github.com/OmerKahveci03/LA-CDM-FORK`; the code here is our own).
Round 3 retrains with both fixed. Every r3 run uses:

- the lenient action parser (`environment.lenient_parsing=true`);
- validation every 100 steps, with the adapter chosen by **validation** macro-F1
  (`training.metric_for_best_model=all/macro_f1`, `load_best_model_at_end=true`). The chosen adapter is
  `outputs/<run>/`; the last step's is `outputs/<run>/checkpoint-900`; `outputs/<run>/selection.json`
  records the chosen checkpoint and the validation curve;
- the collapse guard (`training.collapse_guard.enabled=true`): if validation `none_fraction` stays
  above 0.5 for 2 evaluations in a row, the run stops and writes `COLLAPSED.json`.

| Variant | Reward |
| --- | --- |
| A | LA-CDM's reward (paper) |
| A_fix | A, but an episode with no diagnosis pays no test cost (`charge_invalid: false`) |
| B | threshold test reward |
| D | B + severity-weighted misses (negation-aware rules) + shaping |
| B_miss (optional) | B with a flat −0.75 miss penalty, unscaled: tests whether C_orig's edge came from a larger uniform miss penalty |

The deciding comparison is B and D vs **A_fix** (the analysis reference for r3). A vs A_fix shows how
much the cost-on-failure fix alone matters.

```bash
# r3 reuses the neg reward files (artifacts/threshold_neg), so start at training
bash hpg/submit_all.sh --exp r3 --from train        # 16 runs -> eval -> analyze (+ s06 stats)
# tables: artifacts/threshold_neg/eval_r3/{results,per_run,by_severity,seeds,variants,tests}.psv
```

**Quick win, no retraining: the round-2 step-600 checkpoints.** Exploratory only: step 600 was chosen
from another project's run, not by our own validation, so report it as such.
```bash
HPG_EXP=neg  EVAL_CKPT=checkpoint-600 sbatch --account=cai6734 --partition=hpg-b200 --time=04:00:00 --array=0-15 hpg/30_eval.sbatch
HPG_EXP=orig EVAL_CKPT=checkpoint-600 sbatch --account=cai6734 --partition=hpg-b200 --time=04:00:00 --array=0-7  hpg/30_eval.sbatch
# after both finish:
HPG_EXP=neg ANALYZE_TAGS="neg orig" ANALYZE_LABEL=checkpoint-600 sbatch --account=cai6734 hpg/40_analyze.sbatch
# -> artifacts/threshold_neg/eval_compare_checkpoint-600/
```
These use the round-2 (strict) parser, so they compare like with like against the round-2 step-900
numbers. Add `EXTRA_OVERRIDES="environment.lenient_parsing=true" EVAL_LABEL=ck600_lenient` to see how
much the parser alone changes A at evaluation time. `EVAL_SPLIT=val` scores a checkpoint on validation
instead (to choose among the kept checkpoints 500–900 without touching test).

**Statistics** (`scripts/threshold/s06_stats.py`, run by `40_analyze.sbatch` after s05):
- exact McNemar test on per-patient correctness for each seed both variants ran;
- paired permutation tests over patients (10,000; seeds pooled) for the accuracy and macro-F1
  differences;
- Fisher's exact test on collapse counts (`COMPARE="B_r3+D_r3:A_r3"` joins variants);
- Holm correction within each test family, Wilson 95% intervals for accuracy;
- `seeds.psv`: every run, including collapsed ones (accuracy, macro-F1, none_fraction, end reasons,
  share of patients the lenient parser rescued).

Collapsed runs are kept in the tests by default (collapse is an outcome of the method);
`--exclude_collapsed` gives the sensitivity analysis.

### Step 5: Results

`artifacts/threshold/eval/` holds:
- `results.psv`: per variant, seeds pooled, value, 95% CI, seed range, and the paired difference vs A
  with its CI.
- `per_run.psv`: one row per run.
- `by_severity.psv`: metrics by severity level.

Adapters are in `outputs/<variant>_s<seed>_st<steps>/`. Per-patient trajectories are in
`evaluation/<run>/trajectories.jsonl`.

### Timeline and compute

| Stage | Wall time | GPU-hours |
| --- | --- | --- |
| Access (PhysioNet) | days to weeks | 0 |
| Environment + check_env (model is already on HiPerGator) | ~half a day, including any debugging | < 1 |
| Data conversion + summaries | ~1–2 h | ~1 |
| Reward prep (CPU) | < 1 h | 0 |
| Pilot (A, C) | ~1–2 h | ~2–4 |
| Main runs: 8 × `MAX_STEPS` × s/step | for example, 900 steps at 60 s/step ≈ 15 h per run, run in parallel | ~8 × 15 = 120 (illustrative; replace with your pilot's s/step) |
| Evaluation (8 runs) | 1–2 h each | ~8–16 |

---

## 6. What the branch adds or changes in LA-CDM

The changes to existing LA-CDM files are small. Except for the loss-schedule fix (issue 9), each sits
behind a default that reproduces the original behaviour. The loss-schedule fix applies to every variant,
A included.

| File | Change |
| --- | --- |
| `src/trainer/cdm_grpo_trainer.py` | `scale_rewards`; per-patient eval trajectory dump; schedule phase from `global_step` (training mode only); vLLM profiling patch tolerates newer vLLM |
| `src/trainer/loss_scheduler.py` | `at_step(global_step)` |
| `src/train.py`, `src/evaluate.py`, `src/utils/setup.py` | `resume_from_checkpoint`, `trajectory_dump_file`, `max_train_steps` |
| `configs/` | `model/llama31_8b.yaml`, `reward_function/threshold_{B,B_cost,C,D}.yaml`, `threshold/params.yaml`, new keys in `training/` and `evaluation/` |
| new | `src/threshold/*`, `src/reward_function/threshold_reward.py`, `scripts/threshold/*` (incl. vLLM summarizer, synthetic data, smoke test), `hpg/*` (incl. `find_model.sh`, `fix_tokenizer_eos.sh`) |

---

## 7. Issues found and how they were handled

| # | Issue | Effect if ignored | Fix / handling | Status |
| --- | --- | --- | --- | --- |
| 1 | Qwen models aren't permitted on HiPerGator | LA-CDM can't run as released | UFRC's shared Llama 8B Instruct for the agent and for the history summaries (`MODEL_PATH`; `configs/model/llama31_8b.yaml` holds the LoRA settings) | done |
| 2 | The summaries differ from the paper's (different model, sampling) | Absolute numbers won't match the LA-CDM paper | All variants share the same `data/`; compare within this study, not with the paper's tables | by design |
| 3 | GRPO subtracts the group mean, so any reward term that is constant across a patient's rollouts cancels | A per-patient severity bonus or penalty would teach nothing | Severity applies only to misses, so it varies within the group; the test reward depends on the state at each request | done; replay check |
| 4 | GRPO also divides by the group std, which undoes per-patient multiplicative weights | Severity weights would only rebalance the diagnosis and test terms within a patient | `training.scale_rewards=false` for C and D | done; replay check |
| 5 | Without std scaling, advantages are smaller (about the group's reward spread instead of about 1) | C and D may learn more slowly at the same learning rate | The pilot compares C with A; raise the LR or reward weights if C lags | check at pilot |
| 6 | LA-CDM gives one advantage per trajectory, shared by all its tokens | Per-test credit is blurred | Documented; per-turn advantages would need a larger trainer change | open (limitation) |
| 7 | With trajectory-level advantages, potential-based shaping telescopes to Φ(final) − Φ(start), and Φ(start) is the same within a group | D's "dense per-step signal" is really "reward the final p(true d)" | Implemented directly in that form; D interpreted accordingly | done; caveat in write-up |
| 8 | A test reward that ignores the patient's state would give every rollout the same score per test | No learning signal | p is recomputed at each request from the tests revealed so far | done |
| 9 | LA-CDM's loss scheduler keeps its own step counter, which is not checkpointed and is advanced by evaluation passes that call `compute_loss` | Runs drift into the wrong phase after a resume or periodic evals | Phase computed from `global_step`, only in training mode | done (all variants) |
| 10 | A step budget that isn't a multiple of 300 stops runs mid-cycle | Uneven training of the hypothesis agent across variants | `check_budget` refuses other values | done |
| 11 | One seed per variant | Differences may be noise | 2 seeds, pooled bootstrap, seed range reported | done |
| 12 | Small test split (240) | Low power, especially for diverticulitis (~26) and severe patients | Never subsample the test set; paired bootstrap CIs; report effect sizes | done |
| 13 | LA-CDM pins torch 2.6 + CUDA 12.4 / vLLM 0.8.1, which have no kernels for HiPerGator's Blackwell GPUs (B200 sm_100, RTX PRO 6000 sm_120); the L4 has only 24 GB | Crashes or out-of-memory errors | `hpg/setup_env.sh`: torch 2.7.0+cu128 (from the PyTorch cu128 index; PyPI's build is CUDA 12.6), vLLM 0.9.2, transformers 4.51.3, TRL 0.15.2; B200 as the target | untested combination; gated by `check_env` + pilot |
| 14 | LA-CDM's trainer reaches into vLLM's V0 engine (`llm_engine.model_executor.driver_worker...`); V0 removal began in vLLM 0.10 and finished in 0.11 | Weight sync fails on newer vLLM | Pin vLLM 0.9.2 with `VLLM_USE_V1=0`; `check_env` tests the exact path | gated by `check_env` |
| 15 | TRL 0.15's vLLM profiling patch targets a vLLM method that may no longer exist | AttributeError at trainer start | `patch(..., create=True)` | done |
| 16 | vLLM attention kernels on Blackwell can be incomplete | Generation errors | `VLLM_ATTENTION_BACKEND` setting in `config.sh` (XFORMERS / FLASHINFER) | fallback ready |
| 17 | LA-CDM's summarizer calls Hugging Face `generate()` once per patient, in 4-bit | Many GPU-hours; bitsandbytes on Blackwell is another risk | `scripts/threshold/summarize_histories_vllm.py`: same prompt and sampling, batched in bf16, seeded per patient, resumable | done |
| 18 | The shared copy may be Llama 3 (not 3.1), and older Llama 3 Instruct tokenizer configs set the end-of-sequence token to `<|end_of_text|>`, while chat turns end with `<|eot_id|>` | LA-CDM appends `eos_token` to the hypothesis agent's SFT labels and strips it from decision-agent turns, so the wrong token gets trained | `find_model.sh` reports the version; `check_env` flags the token; `fix_tokenizer_eos.sh` makes a /blue copy (weights symlinked) with `<|eot_id|>` as the end-of-sequence token | check at step 1 |
| 19 | PhysioNet credentialing lead time | Can stall the whole project | Start it first; meanwhile everything runs on synthetic data (`smoke_test.sh`) | step 0 |
| 20 | Slurm time limits | Lost runs | Checkpoints every 100 steps; automatic resume on resubmission | done |
| 21 | LA-CDM writes only aggregate eval metrics | No per-patient analysis or replay | `evaluation.trajectory_dump_file` | done |
| 22 | Lab analyte names contain commas (e.g. "Bilirubin, Total") | Naive splitting mis-parses values | The parser uses the known analyte names from the lab mapping | done; unit-checked |
| 23 | Requested-but-unavailable tests are not in `provided_tests` | Neither the original cost nor the new reward scores them | Same as LA-CDM; noted | open (inherited) |
| 24 | INR is in none of the 7 lab panels | The INR severity rule never fires | Kept for completeness; only reportable analytes count toward "inputs possible" | done |
| 25 | Severity uses all of a patient's data | Leakage if used at inference | Used only inside the training reward | by design |
| 26 | State model or thresholds fitted on evaluation data | Optimistic results | Fit on train, calibrate on val, cross-fit sens/spec; test untouched | done |
| 27 | Data-driven "sensitivity/specificity" differ from published test characteristics | Thresholds reflect what the model can learn from the text | Documented; harm-ratio sensitivity grid; literature values via `--reuse_test_params` | by design |
| 28 | Harm ratios and severity rules are judgment calls | Results depend on them | Marked `REVIEW`; ×0.5 / ×1 / ×2 grid; clinician review recommended | open (decision) |
| 29 | A joblib-pickled scikit-learn model may not load under another version | Reward fails to load at training time | The state model is fitted in the training environment (`02_reward_prep.sbatch`) | done |
| 30 | Round 1: the severity proxy flagged 65% of test patients as level 1. Imaging rules matched negated or hypothetical findings ("no perforation or abscess", "evaluate for perforation"), and two patterns ("pericholecystic fluid", "peripancreatic fluid") are common in uncomplicated disease | "Missed severe" was close to the overall miss rate; C and D trained with a near-uniform 1.5× miss penalty | Negation-aware matching (clause-scoped pre- and post-negation, hypothetical cues, indication sections dropped); the two broad patterns narrowed; `severity.psv` records the evidence snippet for each imaging flag | fixed; C and D need retraining |
| 31 | Llama 3 writes `**Action:**` in bold, often skips `Thought:`, and asks for "Complete Blood Count (CBC)"; LA-CDM's strict parser rejects all three | Episodes end with no diagnosis; A is handicapped | `environment.lenient_parsing`: markup, missing `Thought:`, label case and a bracketed abbreviation or expansion are accepted, but only names on the test / disease lists (no bare abbreviations or synonyms). `n_lenient` counts rescued turns. Default off (rounds 1–2 unchanged). Credit: issue identified in `OmerKahveci03/LA-CDM-FORK` | r3 |
| 32 | LA-CDM charges test cost to failed episodes | If every rollout fails, the one that failed before ordering any test scores best: GRPO teaches failing early (the A collapse) | `TestCostReward(charge_invalid=false)` in variant A_fix. Same credit | r3 |
| 33 | Eval classification metrics were added only in `log()` | Logged, but missing from what `evaluate()` returns, so `metric_for_best_model` could not use them and `test_metrics.json` lacked them | Computed in `evaluation_loop` | done (all runs) |
| 34 | No checkpoint selection; collapsed runs train to the end | Last-step adapters only; GPU time spent on dead runs | Validation macro-F1 selection, collapse guard, `selection.json`; per-episode `end_reason` (diagnosis / format_error / max_steps / max_length) in logs and dumps | r3 |
| 35 | r3 shares `artifacts/threshold_neg` with `neg` | Analysis or reward prep could overwrite `neg` files | r3 tables go to `eval_r3/`; `submit_all.sh` refuses `--from prep` for an experiment that reuses another's artifacts | done |

---

## 8. Limitations to state in the write-up

- Results hold for a fixed 900-step budget on the Llama 8B Instruct version used (state which). They are not a reproduction of the LA-CDM
  paper's numbers.
- Per-test credit assignment is limited by trajectory-level advantages (issue 6).
- Thresholds depend on harm ratios and on model-derived test characteristics. Severity levels are proxies.
- The study covers a single dataset with four diagnoses and a 240-patient test set.

## 9. Open decisions

- [ ] Harm ratios and severity rules: literature only, or with clinician review
- [ ] Multi-class rule for the main runs: `any` (default) or `top`
- [ ] `MAX_STEPS` and the number of seeds, given the course deadline and the pilot's seconds/step
- [ ] Whether to add the B_cost ablation and the full-budget check
