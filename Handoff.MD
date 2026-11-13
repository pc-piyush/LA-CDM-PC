# LA-CDM threshold rewards: project handoff (CAI6734)

Status as of Nov 12, 2026. Read this first when continuing the project in a new chat.

---

## Part 1: The ideas in plain language

### What LA-CDM is

LA-CDM is an AI "junior doctor" built on a language model. It sees a patient's history and must
diagnose one of four abdominal conditions: appendicitis, cholecystitis, diverticulitis or
pancreatitis. Before deciding, it can order tests one at a time: blood panels, urinalysis, CT,
ultrasound, MRI, X-ray or a physical exam. Each test reveals its result.

The same model plays two roles:
- the **hypothesis agent**, which says "I think it's X, and I'm this confident";
- the **decision agent**, which says "order test Y" or "the diagnosis is X".

### How it learns: rewards and GRPO

The model learns by trial and error. For each patient it plays out several attempts (rollouts) and
gets a score (a **reward**) for each one. **GRPO** compares the attempts for the same patient: the
better-than-average ones are reinforced and the worse ones discouraged. Only *differences* between
attempts teach anything. If all attempts for a patient score the same, nothing is learned from
that patient.

### What the original reward does, and its weakness

The original LA-CDM reward is +1 for a correct diagnosis, 0 for a wrong one, and minus the price of
every test ordered. A CT costs the same whether the doctor is clueless or already almost certain.
So the AI learns "tests are expensive", but not "*when* is a test worth it".

### Our idea: threshold rewards

Doctors have a classic rule for when a test is worth ordering, from **Pauker and Kassirer** (1980):

- If you're **almost sure it's not** the disease, don't test. The result won't change anything.
- If you're **almost sure it is**, don't test either. Just act.
- **Test only in the uncertain middle.** That range is the "testing window", between a lower
  threshold (P_t) and an upper threshold (P_tt).

Where the window sits depends on how good the test is (sensitivity, specificity), how costly or
risky it is, and how bad a false alarm is compared with a missed disease.

To know "how sure" the AI should be at each moment, we built a separate, simple statistical model.
It's a calibrated logistic regression that reads the same information the AI has seen so far and
estimates the probability of each disease. Then:

- **Ordering a test inside its window: +0.05** (a sensible test).
- **Ordering a test outside its window: −0.05** (a pointless test).
- **Diagnosing while a useful test was still available: −0.1** (stopped too early).

This is the **threshold reward**. It judges each test by the patient's situation at the moment the
test is ordered, not by a fixed price.

### Severity weighting

Missing a severe case (perforated appendix, necrotic pancreas, organ failure) is worse than missing
a mild one. So in some variants, a missed diagnosis costs more for severe patients:

- level 0 (uncomplicated) ×1.0
- level 1 (local complication) ×1.5
- level 2 (organ dysfunction) ×2.0

Severity is estimated from lab values and keywords in the imaging reports.

### Shaping

A small bonus for raising the statistical model's probability of the correct disease between the
start and the end of the episode.

### The variants compared

| Variant | Reward in plain words |
| --- | --- |
| **A** | The original LA-CDM reward (flat test prices). The baseline. |
| **B** | Threshold reward instead of flat prices. |
| **C** | B + severity-weighted penalty for misses. |
| **D** | C + shaping bonus. |

C and D also turn off one part of GRPO's normalization ("scale_rewards=false"). Otherwise GRPO
would cancel out the severity weights.

### "orig" and "neg": two versions of the severity rules

- **orig** (original): the first version of the severity rules. It searched imaging reports for
  words like "abscess" or "perforation" **without understanding negation**. So "no abscess or
  perforation" counted as a complication. It flagged about 65% of test patients as complicated,
  far too many.
- **neg** (negation-aware): the fixed version. It ignores negated findings ("no ...", "without
  ...", "... is not seen", "... has resolved"), uncertain ones ("evaluate for ...", "cannot
  exclude ..."), and the reason-for-exam section. It also stopped counting findings that are
  common even in mild cases. About 35% are now flagged.

Only C and D use severity, so only C and D were run under both versions. A and B are identical
under both.

### Other terms

- **Seed:** the random starting point of a training run. Different seeds give somewhat different
  results, so each variant is trained with several seeds (269, 270, 271, 272) and averaged.
- **Steps / budget:** every run trains for exactly 900 steps (3 full cycles of 300), so the
  comparison is fair.
- **Macro-F1:** accuracy-like score that treats all four diseases equally, so the rare one
  (diverticulitis) counts as much as the common one (appendicitis).
- **Collapse:** a training run where the AI learns to stop giving any diagnosis at all.
- **Justified share:** fraction of ordered tests that fell inside their testing window.
- **Premature stop:** diagnosing while a useful test was still available.

---

## Part 2: Setup (what exists)

- **Cluster:** UF HiPerGator, B200 GPUs (`hpg-b200`). The 24 GB L4s are too small for this.
- **Model:** UFRC's shared Meta-Llama-3-8B-Instruct, using a lightweight copy with the end-of-turn
  token fixed (`.../models/Meta-Llama-3-8B-Instruct-hf-eot`). Qwen isn't allowed on HiPerGator.
- **Data:** MIMIC-IV-Ext-CDM, 1,920 train / 240 validation / 240 test patients. History summaries
  written by the same Llama model.
- **Code:** LA-CDM, branch `threshold-reward`, at `/blue/cai6734/piyushchaudhari/LA-CDM`.
  - `hpg/config.sh`: account, GPU partition, paths.
  - `hpg/exp_neg.sh`, `hpg/exp_orig.sh`: variants, seeds and steps for each experiment.
  - `bash hpg/submit_all.sh --exp <neg|orig> --from <data|prep|train> [--no-pilot] [--array ...]`
    runs the pipeline.
  - Docs in the repo: `PROJECT_README.md` (design and rationale), `docs/THRESHOLD_PIPELINE.md`
    (methods, run guide, issues table).
- **Data rule:** never share patient-level files (`severity.psv`, `trajectories.jsonl`, `data/`)
  outside HiPerGator, including with AI chat tools. That's a condition of the PhysioNet data use
  agreement. Only share aggregated tables and summary counts.

---

## Part 3: Results so far

### Round 1 (2 seeds, original severity rules)

- One A run (seed 269) collapsed to 0% accuracy.
- B, C and D beat the valid A run by 5–8 macro-F1 points.
- Problem found: the severity rules flagged 65% of patients because they ignored negation. This led
  to the "neg" fix.

### Round 2 (4 seeds; "neg" = A, B, C, D; "orig" = C, D)

Means over valid seeds:

| Variant | Macro-F1 | Accuracy | Tests per patient | Cost per patient |
| --- | --- | --- | --- | --- |
| A (2 of 4 seeds valid) | 0.585 | 0.535 | 1.82 | $902 |
| B | 0.693 | 0.648 | 1.41 | $1,316 |
| C_neg | 0.687 | 0.674 | 1.76 | $1,378 |
| D_neg | 0.701 | 0.682 | 1.52 | $1,321 |
| C_orig | 0.742 | 0.715 | 1.63 | $1,390 |
| D_orig | 0.677 | 0.658 | 1.45 | $1,290 |

**Findings:**
- **A collapsed in 3 of 6 seeds across both rounds; threshold variants in 0 of 26** (p ≈ 0.004).
  Collapsed runs gave no diagnosis for 238–240 of 240 patients. Even the best A seed left 59 of 240
  undiagnosed; it was 69% accurate on the ones it did diagnose.
- **Threshold variants beat valid A by about 10–12 macro-F1 points.** 19 of 20 runs were above the
  best A run.
- **Severity weighting and shaping added nothing measurable** (B vs. C vs. D: p > 0.25).
- **C_orig did best, probably by accident:** its broken severity rules made a nearly uniform,
  larger penalty for misses. A stronger miss penalty may be what helps.
- **Trade-off:** threshold variants cost about $400–480 more per patient. They order fewer but more
  expensive tests.
- **Premature stops stayed around 50%** in every variant.

### Compared with the LA-CDM paper

- The paper reports about 81% accuracy and 0.81 macro-F1 (Qwen 2.5), and 0.774 macro-F1 in its
  earlier Llama version.
- Our numbers are lower: shorter training, a different model and summaries, no
  validation-based checkpoint choice, and the collapse described below.

---

## Part 4: The key new insight (from a classmate's fork)

A classmate's public fork, `github.com/OmerKahveci03/LA-CDM-FORK`, the same course and setup,
diagnosed the same collapse. **Credit them if used, and check course policy before reusing code.**

1. **Llama formats its answers differently.** It writes `**Action:**` in bold, skips `Thought:`,
   and asks for "Complete Blood Count (CBC)". LA-CDM's strict parser rejects these, so episodes end
   with no diagnosis.
2. **Test cost is charged even to failed episodes.** When all attempts for a patient fail, the one
   that failed *before ordering any test* scores best. GRPO then teaches the model to fail early.
   This is exactly our A collapse.
3. **With both fixed, their single Llama 3 8B LA-CDM run reached 85.4% accuracy and 84.0 macro-F1**
   at step 600. Accuracy then declined with longer training, as the agent stopped ordering tests.

**What this means:** our A baseline is most likely handicapped by these bugs. "Threshold beats
LA-CDM" currently compares against a weakened baseline. The fair question is whether the threshold
reward still helps once the baseline is fixed.

---

## Part 5: Next steps (round 3 plan: code written Nov 12, not yet run on HiPerGator)

**Status:** steps 1–5 are implemented in the local copy (`LA-CDM-PC`, uncommitted). Experiment
`hpg/exp_r3.sh`, statistics `scripts/threshold/s06_stats.py`, run guide in
`docs/THRESHOLD_PIPELINE.md` ("Round 3", issues 31–35). Parser, cost reward, collapse guard and
statistics were tested locally on synthetic inputs; nothing has run on GPU yet. Next: sync to
`/blue/.../LA-CDM`, run the step-600 evaluations, then `bash hpg/submit_all.sh --exp r3 --from train`.

1. **Implement, writing the code ourselves:**
   - a lenient action parser (bold labels, missing "Thought:");
   - test-name matching for bracketed abbreviations, only for listed tests;
   - `charge_invalid: false`, so failed episodes get no test cost;
   - an end reason recorded for each episode.
2. **Add validation every 100 steps,** pick the checkpoint by validation score (never by test), and
   add a collapse guard.
3. **Round 3 variants:** A (paper's reward), A_fix (no cost on failed episodes), B, D_neg.
   Optionally B with a bigger miss penalty (−0.75), to test the C_orig effect. 4 seeds, 900 steps.
4. **Statistics:** exact McNemar tests for paired accuracy, paired permutation tests, Holm
   correction, Wilson intervals. Report seed-level results too.
5. **Quick win with no retraining:** evaluate the existing step-600 checkpoints. They're already
   saved.

**The deciding comparison:** threshold variants vs. A_fix.
- If they beat it: the threshold reward genuinely helps.
- If not: the honest result is that the threshold reward mainly protected against a
  failure mode that has a simpler fix.

---

## Part 6: Commands reference

```bash
cd /blue/cai6734/piyushchaudhari/LA-CDM
# run an experiment (rebuild reward files, train, evaluate, analyze)
bash hpg/submit_all.sh --exp neg  --from prep --no-pilot
bash hpg/submit_all.sh --exp orig --from prep --no-pilot
# combined comparison table (after both finish)
HPG_EXP=neg ANALYZE_TAGS="neg orig" sbatch --account=cai6734 hpg/40_analyze.sbatch
# -> artifacts/threshold_neg/eval_compare/{results,per_run,by_severity}.psv
# follow a job
bash hpg/watch.sh <jobid>
```