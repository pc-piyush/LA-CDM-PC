# Who Should Diagnose?

**Decoupling the hypothesis and decision agents in language-agent clinical decision making**

Omer Kahveci · Piyush Chaudhari · Edward Kempa · Mombo Ngu · William Kieffer

---

## 1. Roadmap

| Part | Time | Content |
|---|---|---|
| **I · The field** | 10 min | How well do LLMs diagnose when they must gather information? Hager et al. 2024 → LA-CDM (2025/26) → LDTL (2026) |
| **II · Our project** | 20 min | Reproduce LA-CDM, find its bottleneck, decouple the two agents, and test who should make the final call |

> One question runs through the talk: **which part of a two-agent diagnostic system actually limits it?**

---

# Part I · The field: Before LA-CDM

*How do LLMs do when **they** have to decide which tests to order?*

---

## 2. Diagnosis is a loop, not a lookup

![Clinician diagnostic loop](figs/clinician_loop.svg)

> Exam-style benchmarks hand the model *everything*. Real diagnosis means **choosing** what to look at next.

---

## 3. MIMIC-CDM: a benchmark for the loop

*Hager et al., 2024*

![MIMIC-CDM cohort](figs/cohort.png)

| Number | Meaning |
|---|---|
| **2,400** | ED patients with acute abdominal pain (MIMIC-IV) |
| **12** | requestable tests: exam, 7 lab panels, 4 imaging types |
| **5,959** | radiology reports |
| **~139k** | lab results |

> The model **requests** information through tool calls; the framework returns the real result.

---

## 4. LLMs lose ground when they must gather information

![Hager et al. accuracy, full information vs autonomous](figs/hager.png)

> Best open 70B model: **55%** autonomous vs physicians **88–93%**.

---

## 5. Why they fail

| Failure mode | Evidence |
|---|---|
| **Skip the right tests** | Often diagnosed without abdominal imaging; no model consistently ordered guideline lab panels |
| **Misread lab values** | Frequently misclassified results as low / normal / high against reference ranges |
| **Brittle to wording & order** | "final" vs "primary" diagnosis, or the order of results, shifted accuracy by up to ~10–18 pts |
| **More information can hurt** | Some pathologies scored higher with only a subset of the data |

> Conclusion of Hager et al.: off-the-shelf LLMs are **not ready** for autonomous clinical decision making → *train* for it.

---

## 6. LA-CDM: two agents, one model

*Bani-Harouni et al., ICLR 2026*

![LA-CDM architecture](figs/lacdm_arch.svg)

> The **hypothesis agent** states a belief + confidence; the **decision agent** orders a test or diagnoses. Both share weights.

---

## 7. LA-CDM training: three objectives in a cycle

![LA-CDM training cycle](figs/cycle.svg)

- **R<sub>DA</sub>** = 𝟙[correct] + 𝟙[valid format] − Σ cost(test)
- **R<sub>conf</sub>** = log c if right, log(1 − c) if wrong

> Costs are scaled so ordering **every** test cancels a correct diagnosis.

---

## 8. LA-CDM results

![LA-CDM results](figs/lacdm.png)

> Training lifts accuracy **+17 pts** over the zero-shot agent *and* cuts cost, but stays well below having all tests.

---

## 9. LDTL: decouple the diagnoser from the planner

*Shen et al., 2026*

![LDTL architecture](figs/ldtl_arch.svg)

> Train a strong diagnoser **first**, freeze it, then teach the planner which tests most raise its belief in the truth.

---

## 10. LDTL's surprising baseline

![LDTL results](figs/ldtl.png)

> A **random** planner with a strong diagnoser beats LA-CDM. → Is LA-CDM limited by *search* or by *diagnosis*?

---

# Part II · Our project: Who should diagnose?

*Reproduce LA-CDM · locate the bottleneck · decouple the agents*

---

## 11. Our setup

| | |
|---|---|
| **Backbone** | Llama-3-8B-Instruct + LoRA (r = 8). Qwen not available on HiPerGator |
| **Compute** | 2 × NVIDIA L4 per run: train on one, vLLM on the other. ≈ 20 h per 700 steps |
| **Data** | MIMIC-CDM, 1,920 / 240 / 240 split + 152 external case reports |
| **Pre-registered** | every hypothesis, comparison and decision rule written **before** results |
| **Validation picks** | checkpoints chosen on validation, test run once |
| **Paired statistics** | same 240 patients for every system |

---

## 12. Getting the reproduction to train

**Collapse: 100% undiagnosed by step 400**

1. Llama asked for "Complete Blood Count **(CBC)**" → rejected → unparseable reply.
2. Failed episodes were still charged for tests → when all 4 rollouts fail, the one that fails **earliest** scores highest → GRPO learns to fail early.

**Fixes**

1. Accept a listed name + bracketed abbreviation.
2. Don't charge invalid episodes (deviation from paper).
3. Auto-stop if ≥ 95% of validation episodes are undiagnosed.

> Group-relative RL rewards *any* difference within a group, including how quickly a rollout fails.

---

## 13. The reproduction matches the paper

![Reproduction vs paper](figs/repro.png)

> 85.4% accuracy (84.3% per-class) at **$1,259**. The paper's 81.3% and $1,296 lie inside our 95% intervals.

---

## 14. How we judge a difference

| Method | Used for |
|---|---|
| **McNemar** | exact test on the patients two systems disagree on |
| **Bootstrap** | paired 95% CI of the accuracy difference (2,000 resamples) |
| **Permutation** | paired test for cost and test counts |
| **Holm** | correction within each family of comparisons |

> With 240 patients a paired difference needs to be roughly **± 4–7 points** to be detectable.

---

## 15. H1 · Does the DA's choice of tests matter?

![H1: DA tests vs random vs all tests](figs/h1.png)

> Rejected: the DA **searches well**. But even with every test the HA reaches only 86% → **the diagnosis is the ceiling**.

---

## 16. Our architecture vs LA-CDM

![Our architecture vs LA-CDM](figs/ours_arch.svg)

> Give the HA **its own adapter**, train it on its own, **freeze it**, then train a fresh DA against it.

---

## 17. H2 · Training the HA on its own

![Four SFT views per patient](figs/sft_views.svg)

> Score every HA the same way: read its probability for each disease name after **"Hypothesis:"**.

---

## 18. H2 · A much better diagnoser on partial records

![H2: shared HA vs separately trained HA](figs/h2.png)

> **+15 to +16 pts** with little information; no detectable gain once the record is complete. Better calibrated (ECE 4.5% vs 5.6%).

---

## 19. H3 · Retrain the DA against the frozen HA

![GRPO against a frozen HA](figs/grpo.svg)

| Variant | Reward |
|---|---|
| **H3a · original reward** | correct + format − test cost |
| **H3b · + belief reward** | reward also adds the HA's final probability of the true disease |

---

## 20. H3 · Same accuracy, 19% cheaper

![Accuracy vs cost per system](figs/acc_cost.png)

> H3a: 85.8% vs 85.4% (n.s.) at **$1,025 vs $1,259**. H3b: **−10.8 pts**; the belief reward is gamed.

---

## 21. Where the savings and the damage come from

![Test mix per system](figs/testmix.png)

> H3a keeps **CT** and drops ultrasound. H3b and H3d (later) **abandon CT** for cheap panels.

---

## 22. H4 · A contrastive HA that can keep learning

![Contrastive HA architecture](figs/clm_arch.svg)

> Only two small heads (≈ 7M params each) train → they can update **online** while the DA trains.

---

## 23. H4 · Results

| Result | Hypothesis | Detail |
|---|---|---|
| **89.2%** | **H4a** | CLM HA alone vs 88.8% for the fine-tuned HA → **non-inferior** (margin −3) |
| **82.9%** | **H4b** | baseline DA + CLM HA (−2.5 vs baseline, n.s.) |
| **84.2 vs 82.1** | **H4c** | heads learn online vs frozen: +2.1 [−2.5, +6.7], p = 0.47 → **not supported** |

> The CLM's accuracy is mostly **inherited** from the fine-tuned adapter (plain Llama: 85.4%). Online loss ≈ 0.05, so there is little left to learn.

---

## 24. Who should make the final call?

![DA diagnosis vs deferring to the HA](figs/defer.png)

> In **all 7 systems** the HA's final hypothesis ≥ the DA's own diagnosis. The DA overrides a correct HA more than it corrects a wrong one.

---

## 25. Why? Hide the HA from the DA

![DA accuracy with the HA hidden](figs/hidden.png)

> The DA still **chooses good tests** without the HA; it needs the HA to **name the disease**.

---

## 26. Best system: H3a + defer

![Accuracy vs cost, with defer](figs/acc_cost_defer.png)

| | |
|---|---|
| **88.3%** | vs 85.4% baseline · +2.9 [−1.7, +7.5], p = 0.30 |
| **−19%** | cost: $1,025 vs $1,259 |
| **83.8%** | H3c: DA *trained* to defer, significantly worse (−4.6) |

---

## 27. Training longer learns to skip tests

![Test count and accuracy over training steps](figs/drift.png)

> 1 CT costs ≈ **13 accuracy points** of reward. The frozen HA is ~78% from history alone, ~88% with tests → **skipping tests is reward-optimal**.

---

## 28. H3d · Halve the cost weight → more CT? No.

| | |
|---|---|
| **75.4%** | vs H3a 85.8% · −10.4 [−15.4, −5.4], p < 0.001 |
| **0%** | patients given a CT (H3a: 67%) |
| **2.06 tests · $467** | more tests, but cheap ones: blood count 96%, metabolic 49%, X-ray 37% |

> A cheaper CT should be *more* attractive. GRPO with 1 patient × 4 rollouts seems to **lock into whichever strategy it finds early** → path dependence.

---

## 29. External validation · 152 published case reports

![External validation results](figs/external.png)

> H3a's saving **replicates** (−$298, p < 0.001). The jointly trained CLM system is the only one that drops.

---

## 30. Scorecard

| Hypothesis | Result | Verdict |
|---|---|---|
| **H1** random tests ≈ the DA's tests | +22.5 pts for the DA's tests | ❌ rejected |
| **H2** separately trained HA is better | +15–16 on partial records | ✅ supported (partial) |
| **H3a** DA vs frozen HA is more accurate | +0.4 n.s. · −$234 / case | ➖ cheaper, not better |
| **H3b** belief reward helps | −10.8, CT abandoned | ❌ rejected (worse) |
| **H3c** train the DA to defer | −4.6 vs H3a + defer | ❌ rejected (worse) |
| **H3d** halve the cost weight | −10.4, no CT | ❌ rejected (worse) |
| **H4a** contrastive HA non-inferior | 89.2 vs 88.8 | ✅ supported |
| **H4c** online-learning HA helps | +2.1 n.s. | ❌ not supported |
| **A1** defer beats the DA | ahead 7/7, significant 1/7 | ➖ consistent, weak |

---

## 31. Takeaways

1. **The search is good; the diagnosis is the limit.** DA tests ≫ random; HA ceiling ~86–90%.
2. **Decouple and freeze the HA.** Same accuracy, 19% cheaper, on MIMIC and external data.
3. **Let the HA have the final word.** HA ≥ DA in every system; best: H3a + defer, 88.3%.
4. **Watch behaviour, not just accuracy.** Cost rewards drive DAs to skip CT; validation accuracy can't see it.

---

## 32. Limitations & next steps

**Limitations**

- one training run per configuration (runs differ by up to 11 val. pts)
- 240 test patients; 25 diverticulitis
- different backbone from LA-CDM
- one hospital system; small, easier external set

**Next**

- several seeds per configuration
- exploration bonus for expensive, informative tests
- select checkpoints on behaviour + accuracy
- A7: a DA trained with no HA at all (running)

---

# Thank you: Questions?

Code, pre-registrations and every result: [github.com/OmerKahveci03/LA-CDM-FORK](https://github.com/OmerKahveci03/LA-CDM-FORK)

---

## References

- Bani-Harouni, D., Pellegrini, C., Özsoy, E., Navab, N., & Keicher, M. (2026). Language Agents for Hypothesis-driven Clinical Decision Making with Reinforcement Learning. *ICLR 2026*. arXiv:2506.13474v3.
- Grattafiori, A., et al. (2024). The Llama 3 Herd of Models. arXiv:2407.21783.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
- Hager, P., Jungmann, F., Holland, R., Bhagat, K., Hubrecht, I., Knauer, M., Vielhauer, J., Makowski, M., Braren, R., Kaissis, G., & Rueckert, D. (2024). Evaluation and mitigation of the limitations of large language models in clinical decision-making. *Nature Medicine*, 30, 2613–2622.
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
- Johnson, A. E. W., et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10(1).
- Kwok, J., Kang, D., Suresh, A., Saad-Falcon, J., Pavone, M., Ré, C., & Mirhoseini, A. (2026). Contrastive Language Models. https://github.com/Contrastive-LM/CLM
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- van den Oord, A., Li, Y., & Vinyals, O. (2018). Representation Learning with Contrastive Predictive Coding. arXiv:1807.03748.
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300.
- Shen, X., Liu, H., Song, D., & Min, M. R. (2026). Uncertainty-Guided Latent Diagnostic Trajectory Learning for Sequential Clinical Diagnosis. arXiv:2604.05116.
- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *ICLR*.
