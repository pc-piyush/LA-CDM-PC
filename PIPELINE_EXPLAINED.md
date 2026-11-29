# How the project works, in plain language

This is a guide to the whole project: what the AI does, what we changed, how the experiments fit
together, and what results we expect. No machine-learning background is assumed.

For commands and file names, see [README_STATE.md](README_STATE.md) (the state study) and
[README_THRESHOLD.md](README_THRESHOLD.md) (the threshold reward).

---

## 1. The setting: an AI junior doctor

A patient arrives at the emergency department with abdominal pain. The AI reads a short history and
must decide which of four conditions it is:

**appendicitis · cholecystitis (gallbladder) · diverticulitis (colon) · pancreatitis**

Before deciding, it can order tests one at a time and read each result. The tests are blood panels,
urinalysis, CT, ultrasound, MRI, X-ray and a physical exam.

```
history → "order CBC" → result → "order CT" → result → "diagnosis: appendicitis"
```

A good doctor gets the diagnosis right **and** doesn't order tests that won't change anything.
Tests cost money, time and sometimes radiation.

The AI is a language model (Llama 3, 8B) that learns by trial and error. It handles each patient
several times. Attempts that score better than its other attempts are reinforced, and worse ones are
discouraged. The score is called the **reward**.

---

## 2. What we have done so far (rounds 1–3)

| Round | Question | What we found |
| --- | --- | --- |
| 1–2 | Original reward ("+1 if correct, minus the price of each test") vs. our **threshold reward** ("test only when you're genuinely unsure") | The threshold reward was about 10–12 macro-F1 points better. The original reward collapsed in 3 of 6 seeds: the AI learned to give no diagnosis at all. |
| 2 | Does weighting severe cases more help? | No measurable effect. |
| 3 (running) | Was the original reward unfairly handicapped by bugs (answer formatting, charging failed attempts for tests)? | Fixed baseline "A_fix" vs. threshold reward. This is the deciding comparison. |

Two problems remained in every version:
- **About 50% premature stops.** The AI diagnoses while a useful test was still available.
- **High cost.** Threshold variants spent $400–480 more per patient than the original reward.

---

## 3. The new idea: change what the AI *sees*, not only what it's *rewarded for*

So far we have only changed the reward. But the AI's view of the patient may be its main weakness.
Today it sees a raw transcript: the history, then each test result pasted in full. A blood panel is
a long list like:

```
White Blood Cells: 15.2 K/uL, Red Blood Cells: 4.5 m/uL, Hemoglobin: 13.9 g/dL, Hematocrit: 41.0 %,
MCV: 90.0 fL, MCH: 30.1 pg, Platelet Count: 250 K/uL, Neutrophils: 85.0 %, Lymphocytes: 9.1 %, ...
```

One value matters (white cells are high). The rest are noise. Nothing tells the AI what the result
means: what it points to, and what it rules out.

**The new study asks two things:**
1. Which tests the AI ordered taught it nothing? Those are where the money is wasted.
2. If we write the patient's state more clearly, does the AI diagnose better, with the same tests?

### The key tool: a simple "second opinion" model

We already have a small statistical model, a calibrated logistic regression. Given the history and
any set of test results, it estimates the chance of each disease, for example "appendicitis 62%,
cholecystitis 20%, ...". It's fast, trained only on training patients, and never sees the answers
for the patients we evaluate.

For every test the AI orders, we compare that model's estimate **before** and **after** the result.
The size of the change is how much the test told us.

### Not every "no change" is waste

| What happened | Example | Label |
| --- | --- | --- |
| Nothing moved | Ultrasound after a CT that already showed appendicitis | **redundant**: wasted money |
| A normal result pushed a competing disease down | Normal lipase means pancreatitis is now unlikely | **rule-out**: useful |
| The right answer became more likely | CT shows an inflamed appendix | **informative** |
| The right answer became less likely | Unusual result pointing elsewhere | **misleading** |
| The test isn't in the record | MRI was never done for this patient | **unavailable**: wasted turn |

This distinction is the heart of the study. A naive "did the top diagnosis change?" rule would call
rule-out tests useless, even though excluding diseases is half of diagnosis.

---

## 4. The pipeline, step by step

```
                 ┌────────────────────────────────────────────────┐
                 │  Existing: trained AI checkpoints + their       │
                 │  recorded test patients (trajectories)          │
                 └───────────────┬────────────────────────────────┘
                                 │
   Stage 1 ─ MINE                ▼                       (no GPU)
   "Which tests told us nothing?"  →  redundancy tables, $ wasted
                                 │
   Stage 2 ─ VALUE MODEL         ▼                       (no GPU)
   "Before ordering, how much is this test likely to tell us?"
                                 │
   Stage 3a ─ SAME TESTS, NEW WRITING        (GPU, no training)
   Same tests per patient; four ways of writing the results
                                 │
   Stage 3b ─ FULL EPISODES, NEW WRITING     (GPU, no training)
   The AI chooses its own tests again, seeing the new format
                                 │
   Stage 3c ─ RETRAIN WITH THE BEST FORMAT   (GPU, training)
                                 │
   Stage 4 ─ COST-AWARE REWARD (next)
   Charge only for tests that turned out redundant
```

Stages 1–3b need **no training**. They reuse the AI checkpoints we already have, so they are cheap and
fast. Even if training runs slip, they produce results.

### Stage 1: Mine the trajectories

**What it does:** goes through every test every trained AI ordered for the test patients, labels it
(redundant, rule-out, and so on), and adds up the cost.

**Output, in plain words:**
- "Run X spent $1,300 per patient, of which $500 went on tests that changed nothing."
- "After a CT plus blood work, an ultrasound was redundant 80% of the time."
- "The AI changed its own guess after redundant tests 40% of the time." That would mean it reacts to
  noise.

### Stage 2: The test-value model

Stage 1 judges tests after the fact. When ordering, the AI doesn't know the result yet. So we train
a small model to predict: *given what's known now, how much is this test likely to tell us?*

It learns from training patients only, by simulating "we already know A and B; what does adding C
tell us?" across many combinations. We check it against a simple rule ("CT is usually informative")
to see whether knowing the current situation adds anything.

### Stage 3: Four ways to write the patient's state

The same CBC result, written four ways:

**S0, raw (today):**
```
White Blood Cells: 15.2 K/uL, Red Blood Cells: 4.5 m/uL, Hemoglobin: 13.9 g/dL, ... (20 values)
```

**S1, compressed:** show only what's abnormal.
```
20 values reported.
High: White Blood Cells 15.2 K/uL; Neutrophils 85.0 %
All other 18 graded values within the usual range.
```

**S2, compressed + meaning:** add what the result points to and away from.
```
...
Evidence: supports appendicitis (0.40 -> 0.55); argues against cholecystitis (0.30 -> 0.18).
```

**S3, everything + guidance:** add the current overall estimate and which tests would help most next.
```
...
Current statistical estimate: appendicitis 0.55, diverticulitis 0.22, cholecystitis 0.18, pancreatitis 0.05
Tests most likely to change the estimate next: CT, Ultrasound, Physical Examination
```

**Three ways of testing these formats:**
- **3a, same tests.** Each patient gets exactly the same test results in all four formats; only the
  writing differs. Any difference in accuracy is caused by the writing alone. We run it three ways:
  - with the tests the AI itself chose;
  - with **all** tests, the "perfect information" ceiling;
  - with **none**, the history only, as a floor.
- **3b, full episodes.** The AI picks its own tests again while seeing the new format. This shows
  whether clearer writing also changes *which* tests it orders and *when* it stops.
- **3c, retrain.** Train a new AI from scratch with the winning format, against the A_fix baseline
  from round 3.

### Stage 4: Cost-aware reward (planned)

Charge the AI for a test only if it turned out to be redundant. Never charge for rule-out tests, and
give a small bonus for tests the value model rated as worth ordering. This targets cost directly
without discouraging useful testing.

---

## 5. Expected results

These are **predictions made before running anything**, with the reasoning behind each. Writing them
down first lets us judge the real results honestly. Numbers in round brackets are rough guesses, not
measurements.

### Stage 1: mining

| Expectation | Why |
| --- | --- |
| A large share of spending goes on redundant tests (perhaps a third to half) | Threshold variants ordered fewer but costlier tests, often imaging. Imaging after imaging rarely adds much. |
| The most redundant combinations: ultrasound or X-ray after CT, and overlapping blood panels (Basic panel after Comprehensive panel, which contains it) | These tests overlap heavily in what they measure. |
| CT is the most often "informative" test | It distinguishes all four diseases. |
| Rule-out tests are a real share (perhaps 10–20%) | Normal lipase and normal liver tests routinely exclude pancreatitis and gallbladder disease. |
| MRI requests are frequently "unavailable" | MRI is rare in these records. |
| The AI's own guess changes after redundant tests more than it should | Raw transcripts make it hard to tell signal from noise. |

### Stage 2: value model

- **Expected:** it beats the simple per-test average clearly, because the same test is worth a lot
  before a CT and little after one.
- **If not:** the ranking in S3 adds nothing, and S2 becomes the main format.

### Stage 3a: same tests, new writing

| Format | Expected change vs. S0 | Reasoning |
| --- | --- | --- |
| S1 | Small gain or no change (0–2 macro-F1 points), much shorter prompts | Less noise. The risk is hiding a value that mattered. |
| S2 | Clear gain (perhaps 2–5 points), largest for diverticulitis and pancreatitis | The AI is told explicitly what each result rules in and out. Those two classes are where lab and rule-out evidence matters most. |
| S3 | Highest accuracy, but close to the statistical model's own accuracy | The AI may simply copy the estimate, so S3 counts as an upper bound, not the main result. |
| All-tests ceiling | Above every own-choice result | More information. The gap shows how much better test choice could help. |

We also expect fewer prompts that exceed the 4,096-token limit used in training under S1–S3, because
raw lab panels are long.

### Stage 3b: full episodes

- **Expected:** fewer premature stops with S2 and S3 (from about 50% down toward 35–40%). The AI
  can now see that a competing disease hasn't been ruled out yet.
- **Expected:** a similar or lower cost per patient, because "adds little" lines discourage repeat
  imaging.
- **Possible surprise:** accuracy rises in 3a but not in 3b. That means the format helps the
  diagnosis, but a model trained on raw text doesn't change its test-ordering habits. That is the
  reason for 3c.

### Stage 3c: retraining

- **Expected:** A_fix with S2 beats A_fix with S0 on macro-F1 and has fewer premature stops, at
  similar cost.
- This would be the strongest result: an improvement from **state modelling alone**, without touching
  the reward.

### How each outcome would be read

| What we see | What it means | What we do next |
| --- | --- | --- |
| S2 > S0 in 3a and 3b | The state representation was a real bottleneck | Train S2 (3c); make it the main finding |
| S1 ≈ S0, S2 > S1 | Shortening alone doesn't help; explaining evidence does | Emphasise the evidence lines |
| S3 ≫ S2, S3 ≈ the statistical model | The AI is copying the estimate | Report S2 as the main result, S3 as an upper bound |
| Nothing beats S0 | The AI already extracts what it needs from raw text | Focus on Stage 4 (cost reward) and report the mining as the contribution |
| Mining shows little redundancy | Spending is mostly justified | The cost gap comes from expensive but useful tests; report that honestly |

---

## 6. Why this is a fair test

- **No cheating with answers.** The formats never use the correct diagnosis. The statistical model
  and the value model are trained only on training patients.
- **No hidden hints.** The formats never say which tests exist in a patient's record. That would leak
  information, because which tests were done correlates with the disease.
- **Fair comparison.** In 3a every format gets exactly the same patients and tests. In 3c every arm
  gets the same reward, steps and seeds.
- **Statistics.** Paired tests across the same patients (exact McNemar), several seeds, and seed-level
  results reported, not only averages.
- **Privacy.** Patient-level files stay on HiPerGator. Only summary tables are shared.

---

## 7. Known limitations

- **"Usual range" is relative to this group of patients** unless clinical reference ranges are filled
  in. In a group of abdominal emergencies, a mildly raised white count can look "usual".
- **The statistical model is the yardstick.** It reads imaging reports through simple word-frequency
  features, so it may undervalue a report a doctor would find decisive.
- **Order matters.** A test's value depends on what came before it. The tables are therefore broken
  down by context.
- **This is a research setting**, not a clinical tool. There are four diseases and one hospital's
  records.

---

## 8. Glossary

| Term | Meaning |
| --- | --- |
| **Macro-F1** | Accuracy-like score that weighs all four diseases equally |
| **Trajectory** | One full record of the AI handling one patient: tests ordered, results, diagnosis |
| **Checkpoint** | A saved copy of the AI partway through training (e.g. after 600 steps) |
| **Reward** | The score that tells the AI how well an attempt went |
| **Premature stop** | Diagnosing while a useful test was still available |
| **KL divergence** | A standard measure of how much a set of probabilities changed; here, how much a test told us |
| **Calibrated** | When the model says 70%, it is right about 70% of the time |
| **A_fix** | The original LA-CDM reward with its bugs fixed: the fair baseline |
| **S0–S3** | The four ways of writing the patient's state (raw, compressed, + evidence, + guidance) |
