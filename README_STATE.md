# Patient-state modelling and test value for LA-CDM

This is a follow-on study to the threshold-reward work ([README_THRESHOLD.md](README_THRESHOLD.md)).
It asks two questions:

1. **Which ordered tests told the agent nothing?** We measure this from real agent trajectories and
   use it to optimise test cost.
2. **Does the agent diagnose better when the patient state is written differently?** The test choice
   stays the same; only the way the results are shown changes.

The tool for both is the calibrated state model the threshold reward already uses: a logistic
regression giving p(diagnosis | history + revealed tests), at `artifacts/threshold_<tag>/state_model.joblib`.

> **Data rule:** files marked *patient-level* below (`steps.psv`, `predictions.jsonl`,
> `trajectories.jsonl`) stay on HiPerGator. Only aggregated tables may leave it.

---

## 1. The idea

Each ordered test changes the state model's estimate p by some amount. Comparing the estimate before
and after the result sorts each order into one of these groups:

| Category | Rule (in order) | Meaning |
| --- | --- | --- |
| `unavailable` | the test is not in the record | wasted turn, no result |
| `redundant` | KL(after ‖ before) < 0.02 | the result barely moved anything: a cost-optimization target |
| `informative` | log p(true dx) up by ≥ 0.10 | moved toward the right answer |
| `misleading` | log p(true dx) down by ≥ 0.10 | moved away from it |
| `rule_out` | a wrong diagnosis down by ≥ 0.05 | a normal result that excludes a competitor. **Information, not waste** |
| `minor` | anything else | small, undirected change |

The `rule_out` group matters. A test that leaves the leading diagnosis unchanged is not automatically
useless, because a normal lipase that lowers pancreatitis is evidence. The study keeps "redundant"
(nothing moved) separate from "rule-out" (a competitor moved down).

The same signal improves the **patient state** the LLM sees. Today the agent sees the raw transcript
(S0). Long panels of mostly normal labs bury the signal, and nothing states what a normal result
rules out. Formats S1–S3 change only how test results are written:

| Format | What the agents (decision and hypothesis) see for each test result |
| --- | --- |
| **s0 raw** | LA-CDM unchanged, byte for byte |
| **s1 compressed** | Labs: only abnormal values, plus "All other *n* graded values within the usual range". Imaging: the IMPRESSION section (the full report when the impression is missing, short or says "see findings"). Physical exam: verbatim |
| **s2 evidence** | s1 plus one line from the state model: `Evidence: supports cholecystitis (0.31 -> 0.58); argues against pancreatitis (0.30 -> 0.12).` A result that changes little says so, and is called "consistent with the leading diagnosis" when it confirms it |
| **s3 guided** | s2 plus the model's current estimate (also after the history alone) and `Tests most likely to change the estimate next: …`, ranked by the test-value model |

Example (s3, synthetic data):

```
Observation: 8 values reported.
High: Glucose 180.0 mg/dL
All other 7 graded values within the usual range.
Evidence: supports pancreatitis (0.88 -> 0.98).
Current statistical estimate: pancreatitis 0.98, appendicitis 0.01, diverticulitis 0.01, cholecystitis 0.00
Tests most likely to change the estimate next: Basic Metabolic Panel, Physical Examination, Liver Function Panel
```

**What the formats never use.** They never use labels. They never reveal which tests exist for the
patient: listing "available tests" would leak how the record is made up, and that correlates with the
diagnosis. The state model and the value model are fitted on the training split only.

---

## 2. Workflow

```
Stage 1  s07  mine trajectories → label each order → redundancy tables, $ wasted       (CPU)
Stage 2  s08  value model V(state, test) = expected KL, trained on the train split     (CPU)
Stage 3a s09  fixed-evidence eval: same tests, formats s0–s3, diagnosis only            (GPU, inference)
Stage 3b      full-episode eval of existing checkpoints with state_format=s1/s2/s3      (GPU, inference)
Stage 3c      GRPO: A_fix (s0) vs A_fix_s2 (or the best format from 3a)                 (GPU, training)
Stage 4       cost-aware reward from V (next step, not built yet)
```

Stages 1–3b need no training. If a format wins in 3a, that result stands even if training slips.

### Files

| File | Role |
| --- | --- |
| `src/threshold/state_format.py` | `StateFormatter`: formats s0–s3 |
| `src/threshold/value_model.py` | `TestValueModel` (expected KL of a test), with `kl` and `entropy` helpers |
| `src/environment/environment.py` | `state_format` option; per-request `test_log` (test, availability, LLM hypothesis and confidence before and after); `requested_tests` |
| `src/trainer/cdm_grpo_trainer.py` | trajectory dumps now include `requested_tests`, `request_count`, `test_log` |
| `scripts/threshold/s07_mine_info.py` | Stage 1 |
| `scripts/threshold/s08_fit_value_model.py` | Stage 2 |
| `scripts/threshold/s09_fixed_evidence_eval.py` | Stage 3a |
| `hpg/50_state_mining.sbatch` | runs s08, then s07 |
| `hpg/55_fixed_evidence.sbatch` | runs s09 over the (variant, seed) runs of an experiment |
| `hpg/exp_state.sh` | Stage 3c experiment (A_fix vs A_fix_s2, 3 seeds, 900 steps) |
| `hpg/config.sh` | new variants `A_fix_s1`, `A_fix_s2`, `A_fix_s3` |
| `configs/threshold/params.yaml` | new sections `state_format`, `info_mining`, `value_model` |
| `configs/environment/*.yaml` | `state_format: s0` (default), `state_artifacts_dir`, `state_params_file` |

With the default `state_format: s0`, training and evaluation behave as before. The only addition is
the extra fields in the trajectory dump.

---

## 3. Commands (HiPerGator)

Run from `/blue/cai6734/<user>/LA-CDM` after syncing this code. The `neg` artifacts (state model)
already exist, and the `r3` and `state` experiments reuse them.

```bash
# --- 0. (recommended) re-dump the step-600 checkpoints with the new per-test log ----------------
#     Round-2 dumps have no unavailable requests and no hypothesis log. s07 still works on them,
#     but the "LLM vs model" table needs a fresh dump.
HPG_EXP=neg EVAL_CKPT=checkpoint-600 EVAL_LABEL=checkpoint-600_s0 \
  sbatch --account=uf-odsri --partition=hpg-b200 --time=04:00:00 --array=0-15 hpg/30_eval.sbatch

# --- 1+2. value model, then mine trajectories (CPU, ~1 h) ---------------------------------------
HPG_EXP=neg MINE_GLOB='evaluation/*_neg/checkpoint-600_s0/trajectories.jsonl' MINE_TAG=neg_ckpt600 \
  sbatch --account=uf-odsri hpg/50_state_mining.sbatch
# -> artifacts/threshold_neg/value_model.joblib, value_model_report.json, value_model_by_test.psv
# -> artifacts/threshold_neg/info_mining/neg_ckpt600/{by_run,by_test,by_context,redundancy_rules,llm_vs_model}.psv

# --- 3a. fixed-evidence: same tests, four formats (GPU, inference only) --------------------------
#     Evidence = each checkpoint's own test choices. Also run FE_EVIDENCE=all (full-information
#     ceiling) and FE_EVIDENCE=none (history only).
HPG_EXP=neg EVAL_CKPT=checkpoint-600 \
  sbatch --account=uf-odsri --partition=hpg-b200 --time=04:00:00 --array=0-15 hpg/55_fixed_evidence.sbatch
HPG_EXP=neg EVAL_CKPT=checkpoint-600 FE_EVIDENCE=all \
  sbatch --account=uf-odsri --partition=hpg-b200 --time=04:00:00 --array=0-15 hpg/55_fixed_evidence.sbatch
# -> evaluation/fixed_evidence/<run>_checkpoint-600_<evidence>_test/summary.psv

# --- 3b. full episodes with a new format (the agent also chooses tests) -------------------------
for F in s1 s2 s3; do
  HPG_EXP=neg EVAL_CKPT=checkpoint-600 EVAL_LABEL=checkpoint-600_$F \
  EXTRA_OVERRIDES="environment.state_format=$F" \
  sbatch --account=uf-odsri --partition=hpg-b200 --time=04:00:00 --array=0-15 hpg/30_eval.sbatch
done
# compare (same tables as rounds 2-3), one label at a time:
HPG_EXP=neg ANALYZE_LABEL=checkpoint-600_s2 sbatch --account=uf-odsri hpg/40_analyze.sbatch

# --- 3c. training (after 3a/3b pick a format; edit TRAIN_VARIANTS in hpg/exp_state.sh) ----------
bash hpg/submit_all.sh --exp state --from train
```

Once round 3 has finished, repeat steps 0–3b with `HPG_EXP=r3`. Its runs include A_fix, the fair
baseline. For r3, use checkpoint names from `outputs/<run>/`, or set `EVAL_CKPT=` to evaluate the
final (best-on-validation) adapter.

**Local check, no GPU:** the synthetic-data smoke test (`bash scripts/threshold/smoke_test.sh`) now
also fits the value model. s07 and s09 were checked locally with a stubbed LLM.

---

## 4. Outputs and how to read them

**`info_mining/<tag>/by_run.psv`** (Stage 1). One row per run:
- `usd_per_patient` and `usd_redundant_per_patient`: how much of the spend went on tests that moved
  nothing. This is the cost-optimization headroom.
- `share_*`: the category mix.
- `unavailable_per_patient`, `repeat_requests_per_patient`: wasted turns.

**`by_context.psv` and `redundancy_rules.psv`.** Rows look like "after CT and labs, ultrasound is
redundant in 82% of orders (n = 57)". Cells with n < `min_n` (20) are suppressed, as a stability and
privacy floor. These are interpretable findings you can report directly.

**`llm_vs_model.psv`.** For each category: how often the LLM's own hypothesis changed and its mean
confidence change. Two signs that the LLM does not use the evidence well, which S2 targets directly:
- the LLM changes its mind after `redundant` tests;
- it does not react to `rule_out` tests.

**`value_model_report.json`** (Stage 2). Spearman correlation and AUC for "redundant", compared with a
per-test-average baseline. If V does not beat the baseline, S3's ranking adds nothing (the script
prints a WARN).

**`fixed_evidence/*/summary.psv`** (Stage 3a). One row per format, with:
- `accuracy`, `macro_f1`, `diagnosed`;
- `nudged`: the share that asked for another test and was told none are left;
- `mean_prompt_tokens`;
- `over_env_max_length`: the share that would hit the 4,096-token training limit. S0 with many tests
  can exceed it, and that alone is a reason a compressed state could help.

Compare formats **within** a run (same patients, same tests). Use paired tests across patients
(exact McNemar; `scripts/threshold/s06_stats.py` has the helpers) and report seeds separately.

**How to interpret the results:**
- **S1 > S0:** the presentation itself was a bottleneck.
- **S2 > S1:** explicit rule-in/rule-out statements help.
- **S3 ≈ the state model alone:** the LLM is just copying the estimate. Report S2 as the main result
  and S3 as an upper bound.
- **S2 beats S0 in 3a but not in 3b:** the format helps the diagnosis but not test choice. That
  motivates training (3c).

---

## 5. Settings (`configs/threshold/params.yaml`)

```yaml
state_format:
  z_abnormal: 2.0          # lab value listed when |robust z| vs. the training cohort > 2
  reference_ranges: {}     # {analyte (lower case): [low, high]}; overrides the z rule. REVIEW
  imaging: impression      # or full
  evidence_eps: 0.05       # probability change worth naming
  kl_little: 0.02          # below this: "adds little"
  show_numbers: true
  top_k_tests: 3
info_mining:  {kl_redundant: 0.02, dlogp_informative: 0.10, rule_out_drop: 0.05, min_n: 20, redundant_rule_share: 0.6}
value_model:  {contexts_per_patient: 6, max_context_size: 3, n_folds: 5, seed: 269}
```

Keep `kl_little` (formats) and `kl_redundant` (mining) equal, so that "adds little" in the prompt
means the same thing as "redundant" in the tables.

---

## 6. Caveats

- **"Usual range" means usual for this cohort.** Without `reference_ranges`, a lab value counts as
  abnormal relative to the training cohort's median and IQR. Every patient in the cohort is an
  abdominal emergency, so a moderately raised white count can look "usual". Fill in
  `reference_ranges` (units must match the lab strings) before relying on S1. If the original
  MIMIC-CDM pickles carry per-test reference ranges, they are the better source.
- **The state model is the yardstick.** Imaging and exam text enter it as TF-IDF, so it may
  undervalue a report a clinician would find decisive. The mined categories describe what *this
  model* learned from each result. Check `state_model_report.json` (validation ECE) first.
- **Information depends on order.** The same test can be redundant after a CT and informative
  before it. That is why the tables are keyed by context and V is conditioned on the state.
  Per-test averages hide this.
- **Fixed-evidence turns are scripted.** In 3a the "Action: Test" turns are inserted, not generated.
  This is identical across formats, so comparisons between formats are fair, but absolute accuracy
  can differ from a real episode.
- **No training-time shortcuts.** V is trained on simulated contexts from training patients, never
  on evaluation trajectories. The value model and the mined tables use the true label only for
  analysis or training, never inside the prompt.

---

## 7. Next: a cost-aware reward from the same signal (Stage 4, not built yet)

Once Stages 1–3 show where the waste is, replace the flat test cost (or the threshold window) with:

```
per test:  + α · clip(V(state, test))         (expected information when ordered)
           − cost(test) · 1[realized KL < kl_redundant]   (pay only for tests that moved nothing)
           − c_unavail                        (requesting a test the record lacks)
rule_out results are never charged
```

Then sweep α and the cost scale to trace a cost-per-patient against macro-F1 curve, compared with
A_fix. This uses `TestValueModel` and the `kl` helper as they are. The new piece is a reward class in
`src/reward_function/`, which can read `test_log` from the reward kwargs. That is already wired up.
