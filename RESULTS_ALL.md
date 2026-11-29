# Threshold-aware rewards for LA-CDM: all experiments and results

CAI6734 project. This document describes every experiment we ran, the choices we made and why, and
the results. It also compares them with the original LA-CDM paper and with a classmate's
reproduction (Omer, `github.com/OmerKahveci03/LA-CDM-FORK`).

All numbers are on the 240-patient MIMIC-IV-Ext-CDM test split. Only aggregate results appear here,
as the PhysioNet data use agreement requires.

---

## Summary

- **Question.** LA-CDM charges a fixed price for each diagnostic test. We replaced that price with a
  reward based on the classic Pauker–Kassirer testing thresholds: a test is rewarded when the
  patient's current probability of disease falls inside that test's "testing window", and penalized
  otherwise.
- **Rounds 1–2** looked like a clear win. The threshold variants beat our LA-CDM baseline by about
  10–12 macro-F1 points, and never collapsed (0 of 26 runs), while the baseline collapsed in 3 of 6.
  A collapsed run is one that stops giving any diagnosis.
- **Omer's fork** showed that our baseline was weakened by two problems unrelated to the reward
  design: a strict action parser that rejected Llama's formatting, and test costs charged to failed
  episodes. With both fixed, his single LA-CDM run on Llama 3 8B reached 85.4% accuracy.
- **Round 3** fixed both problems and added validation-based checkpoint selection. Against the fixed
  baseline (A_fix):
  - Collapse still happened in every reward type except D: A 3/4, A_fix 1/4, B 1/4, D 0/4.
  - Among runs that trained successfully, the threshold test reward (B) was 4–5 points better than
    A_fix on matched seeds. This was not significant after correction (macro-F1 p = 0.048 raw,
    0.14 Holm).
  - Severity weighting and shaping (D) added nothing.
- **Conclusion.** Most of the advantage we saw in rounds 1–2 came from protection against a failure
  mode that has a simpler fix. A small benefit of the threshold reward on successful runs is
  plausible but not established. Our absolute numbers (best run 73.8% accuracy) stay below the paper
  (~81%) and Omer's run (85.4%).

---

## 1. Background: LA-CDM

LA-CDM (Bani-Harouni et al., ICLR 2026) trains one language model to diagnose emergency patients with
abdominal pain into one of four conditions: appendicitis, cholecystitis, diverticulitis or
pancreatitis. The model plays two roles:

- the **hypothesis agent** states the most likely diagnosis and a confidence (0–10);
- the **decision agent** either requests one of 12 tests (7 lab panels, CT, MRI, radiograph,
  ultrasound, physical exam) or gives the final diagnosis.

Training cycles through three 100-step phases:
1. decision-agent reinforcement learning (GRPO);
2. hypothesis-agent supervised fine-tuning;
3. confidence calibration.

GRPO plays out 8 attempts (rollouts) per patient and reinforces the attempts that score above the
group average.

**LA-CDM's decision-agent reward:**
- +1 for a correct diagnosis;
- +1 for a correctly formatted episode;
- minus a fixed cost for each test ordered (a CT always costs the same, whatever the patient's state).

---

## 2. Our method

### 2.1 Idea

Pauker and Kassirer (1980): a test is worth ordering only when the probability of disease lies
between a lower threshold P_t and an upper threshold P_tt.
- Below P_t, a result cannot change the decision not to treat.
- Above P_tt, the decision to treat is already made.

The window depends on:
- the test's sensitivity (s) and false-positive rate (f = 1 − specificity);
- the harm of treating a patient who does not have the disease, relative to missing the disease
  (h = H/N);
- the test's own harm or cost (T).

```
P_t  = (f·h + T) / (s + f·h)
P_tt = ((1−f)·h − T) / ((1−f)·h + (1−s))
```

We checked the formulas against a published worked example (s = 0.90, spec = 0.85, h = 0.1,
T = 0.02 gives P_t = 0.038 and P_tt = 0.351).

### 2.2 Components

| Component | What we built | Why |
| --- | --- | --- |
| Patient-state model | Calibrated multinomial logistic regression estimating p(diagnosis \| history + tests revealed so far). Features: TF-IDF of the history and imaging text, robust z-scores of lab values, and a "revealed" flag per test. Each training patient appears 16 times with different subsets of tests revealed. L2 strength chosen and temperature-scaled on validation. | The reward needs "how sure should the doctor be right now" at every step. A simple, calibrated, separately trained model gives a stable estimate that the policy cannot game. Partial-information copies let it score any state the agent can reach. |
| Test characteristics | Sensitivity and specificity per (test, disease), estimated by 5-fold cross-fitting on train: a test counts as "positive for d" if revealing it raises p(d). | No published values exist for "this lab panel as text, for this disease". Cross-fitting avoids scoring patients the model was trained on. |
| Harm values | h = 0.25–0.35 per disease. T = 0.1 × LA-CDM's own test cost. | Judgment calls, kept in one file (`configs/threshold/params.yaml`). Reusing LA-CDM's costs ties T to the baseline's prices. |
| Multi-class rule | A test is justified if its window contains p(d) for at least one disease ("any") | With four diseases, a test can matter for a non-leading diagnosis. |
| Test reward | +0.05 for each test ordered inside its window, −0.05 outside, −0.1 for diagnosing while a still-available test was justified ("premature stop") | Each test is judged by the patient's state when it was ordered, not by a fixed price. Small magnitudes keep diagnosis correctness the dominant term. |
| Severity weighting | A wrong or missing diagnosis costs −0.5 × weight (1.0 / 1.5 / 2.0 for uncomplicated / local complication / organ dysfunction). Severity is estimated from lab values (creatinine, platelets, WBC, BUN) and complication words in imaging reports. | Missing a perforated appendix is worse than missing a mild case. The rules are proxies for BISAP, the Tokyo grades and the Hinchey stage, not validated scores. |
| Shaping | 0.2 × [log p(true diagnosis \| final state) − log p(true diagnosis \| no tests)] | A bonus for tests that moved the state model toward the right answer. With one advantage per trajectory this collapses to rewarding the final probability. |
| Advantage scaling | `scale_rewards=false` for variants with severity weights | GRPO divides by the group's standard deviation, which would cancel per-patient weights. |

### 2.3 Variants

| Variant | Diagnosis term | Test term | Other |
| --- | --- | --- | --- |
| **A** | LA-CDM (+1 / 0) | LA-CDM flat cost | baseline |
| **A_fix** (round 3) | LA-CDM | LA-CDM flat cost, but **no cost when the episode ends without a diagnosis** | fixed baseline |
| **B** | LA-CDM | threshold reward | |
| **C** | severity-weighted miss penalty | threshold reward | unscaled advantages |
| **D** | severity-weighted miss penalty | threshold reward | + shaping, unscaled advantages |

Plus two versions of the severity rules for C and D:
- **orig:** keyword search over imaging reports with no negation handling;
- **neg:** negation-aware, explained under round 2.

---

## 3. Setup common to all rounds

| Setting | Our choice | Paper / Omer | Why |
| --- | --- | --- | --- |
| Model | Meta-Llama-3-8B-Instruct (UFRC's shared copy, tokenizer fixed to end turns with `<\|eot_id\|>`), LoRA r = 8 | Paper: Qwen 2.5 (plus an earlier Llama version). Omer: Llama 3 8B | Qwen is not allowed on UF HiPerGator. |
| Data | MIMIC-IV-Ext-CDM, stratified split 1,920 / 240 / 240 (seed 269). History summaries written by the same Llama model. | Paper: same dataset, summaries from its own model | All variants share the same data, so comparisons within this study are fair. Absolute numbers are not directly comparable with the paper's. |
| Training budget | **900 steps** (3 full cycles of the 300-step schedule), identical for every run | Paper: full schedule (2 epochs over the training set) | GPU budget, and a fixed budget keeps the method comparison fair. Runs must end on whole cycles. |
| Seeds | 2 (round 1), then 4 per variant (269–272) | Paper: not compared here. Omer: 1 run | Run-to-run variation turned out to be the largest effect in the study. |
| Evaluation | Full test split, 1 trajectory per patient, undiagnosed patients counted as wrong | Same metrics | |
| Hardware | 1 × B200 GPU per run (HiPerGator), vLLM 0.9.2, TRL 0.15.2 | | B200 is the only HiPerGator GPU with enough memory, and it needed newer libraries than LA-CDM pins. |

Metrics:
- macro-F1 (each disease weighted equally) and accuracy;
- tests and USD cost per patient;
- **justified share** (fraction of tests ordered inside their window);
- **premature-stop rate**;
- miss rate among severe patients;
- **collapse:** more than 50% of test patients left without a diagnosis.

---

## 4. Round 1: first comparison (2 seeds, original severity rules)

**Setup.** A, B, C, D × seeds 269 and 270, 900 steps each; severity rules without negation handling.

**Results.**
- One of the two A runs (seed 269) collapsed to 0% accuracy.
- B, C and D beat the remaining A run by 5–8 macro-F1 points.

**Problem found.** The severity rules flagged about 65% of test patients as complicated, far more
than is clinically plausible. Imaging keyword matching treated negated or hypothetical mentions as
findings: "no abscess or perforation", "evaluate for perforation". Two patterns ("pericholecystic
fluid", "peripancreatic fluid") are also common in uncomplicated disease. The "severity weighting"
in C and D was therefore close to a uniform 1.5× miss penalty.

**Choice.** We wrote negation-aware rules ("neg"):
- ignore negated, hypothetical and resolved findings, and the reason-for-exam section;
- narrow the two broad patterns.

We kept the old rules ("orig") so that C and D could be compared before and after the fix. Under
"neg", about 35% of patients are flagged.

---

## 5. Round 2: 4 seeds, both severity versions (28 runs)

**Setup.**
- Experiment "neg": A, B, C, D × 4 seeds.
- Experiment "orig": C, D × 4 seeds. A and B don't use severity, so they are shared with "neg".
- 900 steps; the final adapter was evaluated (no checkpoint selection).

**Results** (mean over runs that didn't collapse):

| Variant | Macro-F1 | Accuracy | Tests / patient | Cost / patient |
| --- | --- | --- | --- | --- |
| A (2 of 4 seeds valid) | 0.585 | 0.535 | 1.82 | $902 |
| B | 0.693 | 0.648 | 1.41 | $1,316 |
| C_neg | 0.687 | 0.674 | 1.76 | $1,378 |
| D_neg | 0.701 | 0.682 | 1.52 | $1,321 |
| C_orig | **0.742** | **0.715** | 1.63 | $1,390 |
| D_orig | 0.677 | 0.658 | 1.45 | $1,290 |

**Findings.**
- **Collapse.** A collapsed in 3 of 6 runs across rounds 1–2; the threshold variants in 0 of 26
  (Fisher p ≈ 0.004).
  - Collapsed runs left 238–240 of 240 patients undiagnosed.
  - Even the best A run left 59 patients undiagnosed, while being 69% accurate on those it diagnosed.
- **Size of the gap.** The threshold variants beat valid A by about 10–12 macro-F1 points, and 19 of
  20 threshold runs scored above the best A run.
- **Severity and shaping added nothing measurable** (B vs C vs D: p > 0.25).
- **C_orig scored best, probably by accident.** Its faulty severity rules amounted to a larger,
  nearly uniform miss penalty (about −0.75 instead of −0.5). A stronger miss penalty may be what
  helps.
- **Cost trade-off.** Threshold variants cost about $400–480 more per patient: fewer tests, but
  more expensive ones (more imaging).
- **Premature stops** stayed around 50% in every variant.

At this point the conclusion looked like "threshold rewards beat LA-CDM". The next section explains
why that was premature.

### 5.1 The same runs at step 600

Omer's best LA-CDM result came at step 600, with accuracy falling afterwards. So we also evaluated
the saved step-600 checkpoints of all 24 round-2 runs, with the same strict parser as at step 900.
This is exploratory: step 600 was chosen from Omer's run, not by our own validation.

Means over runs that didn't collapse, at step 600 and (from the round-2 table) at step 900:

| Variant | Macro-F1 at 600 | at 900 | Accuracy at 600 | at 900 | Undiagnosed at 600 | Tests at 600 | Cost at 600 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A (2 of 4 valid at 600) | 0.500 | 0.585 | 0.483 | 0.535 | 29.6% | 1.94 | $864 |
| B | 0.657 | 0.693 | 0.627 | 0.648 | 20.9% | 1.54 | $1,362 |
| C_neg | 0.679 | 0.687 | 0.667 | 0.674 | 14.8% | 1.82 | $1,420 |
| D_neg | 0.649 | 0.701 | 0.610 | 0.682 | 23.2% | 1.60 | $1,307 |
| C_orig | **0.692** | **0.742** | **0.677** | **0.715** | 15.5% | 1.75 | $1,436 |
| D_orig | 0.649 | 0.677 | 0.622 | 0.658 | 21.8% | 1.57 | $1,312 |

- **Every variant was better at step 900 than at 600**: macro-F1 1–8 points lower at 600 (A −8.5,
  D_neg −5.2, C_orig −5.0, B −3.6, D_orig −2.8, C_neg −0.8). Omer's early peak does not appear in
  our setup. The likely reason: his run had both fixes, while round 2 still used the strict parser
  and charged costs to failed episodes, so our runs were still improving at step 600.
- **A had already collapsed by step 600** in 2 of 4 seeds (269: 97% undiagnosed; 272: 100%). No
  threshold run had collapsed (0 of 20).
- **The ranking is the same as at step 900:** C_orig and C_neg on top, A last.
- **Undiagnosed patients (15–30%, almost all format errors) explain most of the gap** to the
  paper. Accuracy on diagnosed patients is 0.78–0.80 for the threshold variants (0.69 for A).
- These step-900 figures are from the round-2 summary table. No paired test of step 600 vs 900 was
  run.

---

## 6. What Omer's fork showed

Omer, working on the same course setup, diagnosed the same collapse and found two causes:

1. **Llama formats its actions differently from Qwen.** It writes `**Action:**` in bold, often skips
   the `Thought:` line, and asks for "Complete Blood Count (CBC)". LA-CDM's strict regular-expression
   parser rejects all three, so the episode ends with no diagnosis.
2. **Test costs are charged to failed episodes.** When all 8 rollouts for a patient fail, the one
   that failed *before ordering any test* has the highest (least negative) reward. GRPO therefore
   teaches the model to fail early. This is exactly the A collapse.

With both fixed, his single LA-CDM run on Llama 3 8B reached **85.4% accuracy and 0.840 macro-F1 at
step 600**. Accuracy then declined with further training, as the agent stopped ordering tests.

**What this meant for us.** Our baseline A was handicapped by problems that the threshold reward
happens to avoid: it never makes a failed rollout the best one. So "threshold beats LA-CDM" might
only mean "threshold avoids a bug". The fair question became: **does the threshold reward still help
against a fixed baseline?**

Credit: both problems were identified in Omer's fork. Our round-3 code was written independently
from that description.

---

## 7. Round 3: fixed baseline (16 runs)

### 7.1 Changes and why

| Change | Detail | Why |
| --- | --- | --- |
| Lenient action parser (all variants) | Accepts bold or code markup, a missing `Thought:`, any letter case, and a value on the next line. Also accepts "Name (ABBR)" or "ABBR (Name)", but only when the result is a listed test or disease: bare abbreviations ("CBC") and synonyms ("acute appendicitis") are still rejected. | Fixes problem 1 without rewarding answers that don't follow the instructions. We record how often the lenient parser rescued a turn. |
| A_fix | No test cost for episodes that end without a diagnosis | Fixes problem 2 and isolates its effect (A vs A_fix). |
| Validation-based checkpoint selection | Validation every 100 steps; the adapter with the best validation macro-F1 is the one evaluated | Rounds 1–2 evaluated the last step. Omer's peak at step 600 suggested the last step is not the best. Selecting on validation (never on test) is the principled fix. |
| Bug fix | Validation metrics were previously added only to the logs and not returned by `evaluate()`, so they could not drive checkpoint selection | Needed for the previous row. |
| Collapse guard | Stop a run if more than 50% of validation patients are undiagnosed at 2 evaluations in a row | Saves GPU time on runs that won't recover. |
| End reason per episode | diagnosis / format_error / max_steps / max_length | Shows *why* patients go undiagnosed. |
| Variants | A, A_fix, B, D_neg × 4 seeds, 900 steps. C dropped (no better than B or D in round 2). D kept as the full method. B_miss (B with a −0.75 miss penalty) prepared but not run. | Focus on the deciding comparison: threshold vs A_fix. |
| Statistics | Exact McNemar per matched seed, paired permutation tests over patients (10,000), Fisher's exact test on collapse counts, Holm correction within each test family, Wilson intervals; seed-level reporting | Paired designs use the fact that every run sees the same 240 patients. Holm controls for multiple comparisons. Seed-level reporting exposes run-to-run variation. |
| Primary analysis | Collapsed runs **included** (collapse is an outcome of the reward); runs without collapse as a pre-stated secondary analysis | Excluding failures would flatter whichever method fails. |

### 7.2 Results: all runs

Means over 4 seeds:

| Variant | Collapsed | Accuracy | Macro-F1 | Tests / patient | Cost / patient | Justified share | Premature stop | Missed severe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | **3 / 4** | 0.176 | 0.195 | 1.16 | $465 | 0.48 | 0.16 | 0.81 |
| A_fix | 1 / 4 | 0.546 | 0.574 | 1.62 | $1,133 | 0.57 | 0.44 | 0.48 |
| B | 1 / 4 | 0.608 | 0.648 | 1.48 | $1,325 | 0.65 | 0.46 | 0.39 |
| D | **0 / 4** | 0.627 | 0.654 | 1.81 | $1,409 | 0.62 | 0.50 | 0.35 |

Per-seed accuracy:

| Seed | A | A_fix | B | D |
| --- | --- | --- | --- | --- |
| 269 | 0.600 | 0.583 | *0.279* | 0.633 |
| 270 | *0.104* | *0.263* | **0.738** | 0.646 |
| 271 | *0.000* | 0.721 | 0.704 | 0.633 |
| 272 | *0.000* | 0.617 | 0.713 | 0.596 |

*Italic* = collapsed run.

**Observations.**
- **Fixing cost-on-failure reduced collapse (3/4 → 1/4) but did not remove it.** That difference is
  not significant (Fisher p = 0.49).
- **A threshold variant collapsed for the first time** (B, seed 269). Pooling all rounds, threshold
  runs collapsed 1 of 34 times vs A_fix's 1 of 4 (p = 0.20). The round-2 "threshold prevents
  collapse" result was largely a comparison against the broken baseline.
- **Collapse is now a formatting failure.** Collapsed runs end almost every episode in
  `format_error`; none end by running out of steps or tokens. The lenient parser rescued about 10%
  of patients per run, but even in runs that didn't collapse, 12–22% of patients still end in a
  format error.
- **The pooled paired tests looked strongly in favor of the threshold variants**: B +6.3 accuracy and
  D +8.1, both p_holm ≈ 0.0004. These are **misleading**. They treat the patients as the only source
  of randomness and hold the trained models fixed. The advantage comes mostly from which seeds
  collapsed: A_fix at seed 270, offset partly by B at seed 269. Seed by seed, B wins 2 of 4
  (differences −30, +48, −2, +10) and D wins 2 of 4 (+5, +38, −9, −2).

### 7.3 Results: runs that didn't collapse (secondary analysis)

| Variant | Runs | Accuracy | Macro-F1 | Undiagnosed | Accuracy when diagnosed | Tests | Cost | Justified share | Missed severe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1 | 0.600 | 0.628 | 19.2% | 0.742 | 2.04 | $889 | 0.49 | 0.34 |
| A_fix | 3 | 0.640 | 0.656 | 16.7% | 0.767 | 1.68 | $1,228 | 0.58 | 0.38 |
| **B** | 3 | **0.718** | **0.730** | **12.2%** | **0.818** | 1.50 | $1,350 | **0.66** | **0.29** |
| D | 4 | 0.627 | 0.654 | 19.8% | 0.782 | 1.82 | $1,409 | 0.62 | 0.35 |

Paired tests, using only seeds where both runs didn't collapse:

| Comparison | Seeds | Accuracy diff | p (raw / Holm) | Macro-F1 diff | p (raw / Holm) |
| --- | --- | --- | --- | --- | --- |
| B vs A_fix | 271, 272 | +4.0 | 0.12 / 0.37 | +5.1 | 0.048 / 0.14 |
| D vs A_fix | 269, 271, 272 | −1.9 | 0.40 / 0.80 | −0.9 | 0.67 / 1.0 |
| A vs A_fix | 269 | +1.7 | 0.76 / 0.80 | +1.9 | 0.68 / 1.0 |

**Interpretation.**
- **B.** Better than A_fix by about 8 points on average, but by only **4–5 points when matched by
  seed**. B's best seed (270) has no A_fix partner, and A_fix's weakest kept seed (269) has no B
  partner. The gain comes from:
  - fewer undiagnosed patients (12% vs 17%);
  - higher accuracy when it does diagnose (0.82 vs 0.77);
  - more tests inside their window (66% vs 58%) and fewer tests overall;
  - at about $120 more per patient.

  The macro-F1 difference is nominally significant (p = 0.048) but not after Holm correction, and it
  rests on two seed pairs, one of which is a tie.
- **D.** No better than A_fix. Adding severity weighting and shaping to B costs about 8 points
  relative to B, and D orders the most tests. Severe patients do not benefit: on level-2 patients
  (only 11), D's accuracy is 0.48 vs B's 0.64.
- **A vs A_fix.** When the paper's reward trains successfully, it matches A_fix. The two baselines
  differ in how often they collapse, not in quality when they work.
- **Premature stops** stay around 50% in every variant. No reward changed them.

---

## 8. Comparison with the LA-CDM paper and Omer's run

| Source | Model | Training | Selection | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| LA-CDM paper | Qwen 2.5 | full schedule | paper's protocol | ~0.81 | ~0.81 |
| LA-CDM paper (earlier Llama version) | Llama | full schedule | paper's protocol | – | 0.774 |
| Omer (LA-CDM, both fixes) | Llama 3 8B | 1 run, reported at step 600 | step 600 | **0.854** | **0.840** |
| Ours, round 2: A (valid seeds) | Llama 3 8B | 900 steps | last step | 0.535 | 0.585 |
| Ours, round 2: best variant (C_orig) | Llama 3 8B | 900 steps | last step | 0.715 | 0.742 |
| Ours, round 2: C_orig at step 600 | Llama 3 8B | 600 steps | fixed step (Omer's) | 0.677 | 0.692 |
| Ours, round 3: A_fix (all / no collapse) | Llama 3 8B | 900 steps | validation | 0.546 / 0.640 | 0.574 / 0.656 |
| Ours, round 3: B (all / no collapse) | Llama 3 8B | 900 steps | validation | 0.608 / 0.718 | 0.648 / 0.730 |
| Ours, best single run (B, seed 270) | Llama 3 8B | 900 steps | validation | 0.738 | 0.730 |

**Why our numbers are lower:**
- **Undiagnosed patients account for most of the gap.** Our accuracy *on diagnosed patients* is
  0.77–0.82, close to Omer's 85%. Every variant still leaves 12–20% of patients undiagnosed through
  format errors, and these count as wrong.
- **Shorter training.** 900 steps vs the paper's full schedule.
- **Different model and summaries.** Llama 3 8B instead of Qwen 2.5, and history summaries written
  by Llama.
- **One run vs four.** Omer reports one run at a well-performing step. We average four seeds,
  including collapsed ones. Our best single run (0.738) is the fairer comparison, and it is still
  about 12 points lower.
- **Parser coverage.** Our lenient parser deliberately accepts only listed names. If Omer's parser
  accepts more variants (abbreviations alone, synonyms), it would leave fewer patients undiagnosed.
  We have not compared the two parsers directly.

---

## 9. Conclusions

1. **Most of the round-2 advantage was protection against a failure mode.** The threshold reward
   never makes a failed, test-free rollout the best one, so it avoided the collapse that LA-CDM's
   cost-on-failure caused. Once that is fixed, the large gap disappears.
2. **A small benefit of the threshold test reward (B) on successful runs is plausible but not
   established**: +4–5 points on matched seeds, p = 0.14 after correction. B also orders tests that
   fit the thresholds better, and fewer of them, at a higher USD cost.
3. **Severity weighting and potential shaping (C, D) did not help** in any round.
4. **Training collapse is the largest source of variation** in this setup and affects every reward
   type. It now shows up as formatting failure, not as the cost-driven early stopping seen before.
5. **Absolute performance is below the paper and Omer's run**, mainly because of undiagnosed patients.

## 10. Limitations

- 4 seeds per variant. Seed variation dominates, so 2–3 matched pairs without collapse give little
  statistical power.
- One dataset, four diagnoses, 240 test patients (about 26 diverticulitis, 11 at severity level 2).
- Fixed budget of 900 steps. The ranking may differ with full training.
- The thresholds depend on judgment calls (harm ratios) and on test characteristics derived from the
  state model, not from published sensitivities. The severity levels are proxies.
- One advantage per trajectory: GRPO cannot credit individual tests, which blurs the per-test signal.
- Rounds 1–2 evaluated the last step, while round 3 used validation selection, so round-to-round
  comparisons mix in that difference.
- The secondary analysis that excludes collapsed runs conditions on an outcome and favors variants
  whose failures were excluded.

## 11. What would settle the question

1. **More seeds for B and A_fix only** (at least 4 more each). This gives more matched pairs without
   collapse, plus a usable estimate of each reward's collapse rate.
2. **Look at what the model writes in format-error episodes** (on HiPerGator only). If those are
   reasonable answers, a broader parser would reduce undiagnosed patients for every variant, and
   would likely close much of the gap with the paper and Omer.
3. **Run B_miss** (B with a −0.75 miss penalty) to test whether C_orig's round-2 edge came from a
   larger uniform miss penalty.
4. **Train longer than 900 steps.** The round-2 step-600 checkpoints (section 5.1) were worse than
   step 900 for every variant, so these runs were probably still improving at step 900. Validation
   selection over a longer run would show where performance peaks under our setup.

---

## Appendix: where things are

| What | Where |
| --- | --- |
| Methods, run guide, issues table | `docs/THRESHOLD_PIPELINE.md` |
| Round-3 run steps | `RUN_ROUND3.md` |
| Project handoff (rounds 1–2, plan) | `Handoff.MD` |
| Round-3 tables (all runs) | `results/` (`results.psv`, `per_run.psv`, `by_severity.psv`, `seeds.psv`, `variants.psv`, `tests.psv`) |
| Round-3 tables (no collapsed runs) | `results/eval_r3_nocollapse/` |
| Round-2 step-600 tables | `results/eval_compare_checkpoint-600/` |
| Reward code | `src/reward_function/threshold_reward.py`, `src/reward_function/test_cost_reward.py` |
| Parser and end reasons | `src/environment/environment.py` |
| Checkpoint selection, collapse guard | `src/train.py`, `src/trainer/callbacks.py`, `src/trainer/cdm_grpo_trainer.py` |
| Statistics | `scripts/threshold/s05_analyze_eval.py`, `scripts/threshold/s06_stats.py` |
