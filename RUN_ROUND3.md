# Round 3: steps to run

Checklist for running round 3 on HiPerGator, in order. Background and design: `Handoff.MD`
(Part 5) and `docs/THRESHOLD_PIPELINE.md` ("Round 3", issues 31–35).

All commands run from the repo on HiPerGator:

```bash
cd /blue/cai6734/piyushchaudhari/LA-CDM
export HPG_ACCOUNT=cai6734        # config.sh defaults to uf-odsri; set the group you charge
```

**Data rule:** only aggregate files (`*.psv` tables, `selection.json`, `COLLAPSED.json`, logs
without patient text) leave HiPerGator. Never copy `trajectories.jsonl`, `severity.psv` or `data/`
off it, or paste them into AI tools.

---

## Step 0: Put the new code on HiPerGator

The round 3 changes exist only in the local copy `LA-CDM-PC` (uncommitted). Either:

- **git:** commit locally, push to your fork's `threshold-reward` branch, then on HiPerGator:
  `git status` (should be clean) and `git pull`; or
- **rsync** the code only, never the outputs:
  `rsync -av --exclude data/ --exclude artifacts/ --exclude outputs/ --exclude evaluation/ --exclude logs/ --exclude .venv/ --exclude .git/ LA-CDM-PC/ <user>@hpg.rc.ufl.edu:/blue/cai6734/piyushchaudhari/LA-CDM/`

Check that it arrived, and that nothing is broken (login node, no GPU):

```bash
ls hpg/exp_r3.sh scripts/threshold/s06_stats.py src/trainer/callbacks.py configs/reward_function/defaults_fix.yaml
source .venv/bin/activate
python -m py_compile src/train.py src/evaluate.py src/trainer/*.py src/environment/environment.py scripts/threshold/s06_stats.py && echo OK
bash scripts/threshold/smoke_test.sh        # CPU, synthetic data, ~1 min; should end "smoke test finished"
ls artifacts/threshold_neg/{state_model.joblib,thresholds.psv,severity.psv}   # r3 reuses these
```

---

## Step 1 (quick win, no retraining): evaluate the round-2 step-600 checkpoints

Can run at the same time as step 2.

```bash
ls -d outputs/*_st900_neg/checkpoint-600 outputs/*_st900_orig/checkpoint-600 | wc -l   # expect 24

HPG_EXP=neg  EVAL_CKPT=checkpoint-600 sbatch --account=$HPG_ACCOUNT --partition=hpg-b200 --time=04:00:00 --array=0-15 hpg/30_eval.sbatch
HPG_EXP=orig EVAL_CKPT=checkpoint-600 sbatch --account=$HPG_ACCOUNT --partition=hpg-b200 --time=04:00:00 --array=0-7  hpg/30_eval.sbatch
```

After all 24 finish:

```bash
HPG_EXP=neg ANALYZE_TAGS="neg orig" ANALYZE_LABEL=checkpoint-600 sbatch --account=$HPG_ACCOUNT hpg/40_analyze.sbatch
# -> artifacts/threshold_neg/eval_compare_checkpoint-600/{results,per_run,by_severity,seeds,variants,tests}.psv
```

- Outputs go to `evaluation/<run>/checkpoint-600/`; the step-900 results are not touched.
- These use the round-2 (strict) parser, so they compare like with like against step 900.
- Report as exploratory: step 600 came from the classmate's run, not from our own validation.
- Optional: how much does the parser alone help A at evaluation time?
  `HPG_EXP=neg EVAL_CKPT=checkpoint-600 EVAL_LABEL=ck600_lenient EXTRA_OVERRIDES="environment.lenient_parsing=true" sbatch ... --array=0-3 hpg/30_eval.sbatch`
  (indices 0–3 are A in `neg`).

---

## Step 2: Pilot the round-3 settings (~1–2 h)

Runs A_fix and B for 20 steps each, validating and saving every 10 steps. This exercises the lenient
parser, validation-based checkpoint selection, best-checkpoint loading and the collapse guard before
16 long runs depend on them.

```bash
HPG_EXP=r3 PILOT_VARIANTS="A_fix B" sbatch --account=$HPG_ACCOUNT --partition=hpg-b200 --time=04:00:00 --array=0-1 hpg/10_pilot.sbatch
```

Check `logs/lacdm-thr-pilot_<jobid>_{0,1}.out` and `outputs/pilot_{A_fix,B}_r3/`:

- [ ] The command line shows `environment.lenient_parsing=true ... training.collapse_guard.enabled=true`.
- [ ] Both runs reach `[pilot ...] 20 steps took ... s`, with no Hydra or `KeyError` errors.
- [ ] The eval log lines contain `eval_all/macro_f1`, `eval_none_fraction`, `eval_end_format_error`
      and `eval_lenient_rescued`.
- [ ] `outputs/pilot_*_r3/selection.json` exists, names a `best_model_checkpoint`, and lists two
      `validation_history` entries (steps 10 and 20).
- [ ] The run folder holds the chosen adapter (`adapter_config.json`) plus `checkpoint-10/` and
      `checkpoint-20/`.
- [ ] `eval_lenient_rescued` > 0 is expected with Llama; `eval_end_format_error` should be lower than
      it was in round 2.
- [ ] If `COLLAPSED.json` appears this early (the untrained model leaves >50% undiagnosed twice), note
      it: the guard works, but check `eval_none_fraction` at step 10 vs 20.

Set the training time limit. Round 2 already validated every 100 steps, so its run times still
apply. If unsure: `TRAIN_TIME ≈ (900 × s/step + 9 × one validation pass) × 1.3 + 30 min`, with
s/step and the validation time read from the pilot log.

```bash
export TRAIN_TIME=24:00:00     # or the value from the estimate above
```

---

## Step 3: Train, evaluate and analyze round 3

```bash
bash hpg/submit_all.sh --exp r3 --from train
```

This prints the 16 runs (`[0–3] A`, `[4–7] A_fix`, `[8–11] B`, `[12–15] D`, seeds 269–272), then submits
training → test evaluation → analysis with Slurm dependencies.

- **Optional B_miss** (B with a flat −0.75 miss penalty, tests the C_orig effect): before submitting,
  set `TRAIN_VARIANTS=(A A_fix B D B_miss)` in `hpg/exp_r3.sh` (20 runs). Or run it later as its own
  experiment file, to keep the 16-run indices unchanged.
- `--from prep` is refused for r3 on purpose: it would rebuild the shared `threshold_neg` files.

While it runs:

```bash
bash hpg/watch.sh <jobid>
ls outputs/*_r3/COLLAPSED.json 2>/dev/null          # runs the guard stopped
cat outputs/A_s269_st900_r3/selection.json           # chosen checkpoint + validation curve
```

- **A job hit its time limit:** resubmit that index. It resumes from its last checkpoint:
  `HPG_EXP=r3 sbatch --account=$HPG_ACCOUNT --partition=hpg-b200 --time=$TRAIN_TIME --array=<i> hpg/20_train.sbatch`
  Then evaluate it: `HPG_EXP=r3 sbatch ... --time=04:00:00 --array=<i> hpg/30_eval.sbatch`
- **A run is finished** (stopped by the guard or at step 900): it has `outputs/<run>/DONE` and won't
  retrain. Delete `DONE` (and the folder) to rerun it.
- **Adapters:** `outputs/<run>/` = chosen by validation (what gets evaluated);
  `outputs/<run>/checkpoint-900` = last step. To evaluate the last step as well:
  `HPG_EXP=r3 EVAL_CKPT=checkpoint-900 sbatch ... --array=0-15 hpg/30_eval.sbatch`.

---

## Step 4: Read the results

Tables in `artifacts/threshold_neg/eval_r3/`:

| File | What it holds |
| --- | --- |
| `results.psv` | per variant, seeds pooled: value, bootstrap 95% CI, seed range, difference vs A_fix |
| `per_run.psv`, `by_severity.psv` | per run; by severity level |
| `seeds.psv` | per run: accuracy (Wilson CI), macro-F1, none_fraction, collapsed, end reasons, lenient_rescued |
| `variants.psv` | per variant: mean / SD / range over seeds, collapse count, means over non-collapsed seeds |
| `tests.psv` | McNemar (per seed), permutation tests (accuracy, macro-F1), Fisher (collapse counts), with Holm-adjusted p |

**The deciding rows** in `tests.psv`: `B_r3` vs `A_fix_r3` and `D_r3` vs `A_fix_r3`, families
`perm_macro_f1` and `perm_accuracy`, column `p_holm`.

- Threshold variants better than A_fix → the threshold reward genuinely helps.
- Not better → the honest result is that it mainly protected against a failure mode with a simpler
  fix.
- `A_r3` vs `A_fix_r3` shows how much the cost-on-failure fix alone matters.

Extra comparisons, e.g. collapse counts of the threshold variants together vs A:

```bash
HPG_EXP=r3 COMPARE="B_r3:A_fix_r3 D_r3:A_fix_r3 A_r3:A_fix_r3 B_r3+D_r3:A_r3 B_r3+D_r3:A_fix_r3" \
  sbatch --account=$HPG_ACCOUNT hpg/40_analyze.sbatch
```

Sensitivity analysis without collapsed runs (main analysis keeps them, since collapse is an outcome):

```bash
python scripts/threshold/s06_stats.py --exclude_collapsed --reference A_fix_r3 \
  --out artifacts/threshold_neg/eval_r3_nocollapse \
  --runs $(for d in evaluation/*_st900_r3/; do echo "$(basename $d)=${d}trajectories.jsonl"; done)
```

Only the aggregate `.psv` tables leave HiPerGator.

---

## Troubleshooting

| Symptom | Likely cause / fix |
| --- | --- |
| `KeyError: The metric_for_best_model ... 'eval_all/macro_f1' ... not found` | The updated `src/trainer/cdm_grpo_trainer.py` is not on HiPerGator (step 0) |
| Hydra `Could not override 'environment.lenient_parsing'` (or `collapse_guard`, `evaluation.split`) | Updated `configs/` not synced |
| `load_best_model_at_end requires the save and eval strategy to match` | A command turned evaluation off for an r3 run; use `hpg/10_pilot.sbatch` as updated, or keep `eval_strategy=steps` |
| `no adapter in outputs/<run>/checkpoint-600` | That checkpoint was not kept (`save_total_limit: 5` keeps the last five plus the best) |
| Eval job writes to an unexpected folder | `EVAL_CKPT`, `EVAL_LABEL`, `EVAL_SPLIT` or `EXTRA_OVERRIDES` still exported in your shell; `unset` them |
| `experiment r3 reuses the reward files of experiment neg` | Expected for `--from prep`; use `--from train` |
| Training much slower than round 2 | Check s/step in the log; the validation passes are unchanged from round 2 |
