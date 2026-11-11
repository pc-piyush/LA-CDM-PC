"""Step 4 (CPU): check the new reward before spending GPU time.

Simulates GRPO groups (several rollouts of the same patient) with scripted policies and scores
them with a reward config exactly as the trainer would. Optionally also scores real trajectories
dumped by `src.evaluate evaluation.trajectory_dump_file=...` (e.g. the Llama-8B baseline).

    python scripts/threshold/s04_offline_replay.py --params configs/threshold/params.yaml \
        --reward_config configs/reward_function/threshold_C.yaml --split val \
        [--trajectories evaluation/baseline/trajectories.jsonl]

Checks printed at the end (PASS / WARN):
  1. the threshold reward differs between rollouts of the same patient (else GRPO learns nothing from it)
  2. a threshold-following policy out-scores random ordering and ordering every test
  3. severity weights survive into advantages only when scale_rewards=false
Writes <artifacts_dir>/replay/*.psv.
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.reward_function.threshold_reward import ThresholdTestReward, _Context  # noqa: E402
from src.threshold.common import load_params, load_split, read_table, write_table  # noqa: E402

GROUP = 8


def kwargs_for(rec, tests, diagnosis):
    return {"patient_id": rec.patient_id, "patient_history": rec.history, "condition": rec.label,
            "test_results": rec.test_results, "provided_tests": [t.lower() for t in tests],
            "diagnosis": diagnosis, "invalid": False, "request_count": len(tests)}


def score(reward_funcs, batch):
    cols = {k: [b[k] for b in batch] for k in batch[0]}
    n = len(batch)
    per = {}
    for rf in reward_funcs:
        per[rf.__name__] = np.array(rf(prompts=[""] * n, completions=[""] * n, **cols), dtype=float)
    per["total"] = sum(per.values())
    return per


def policy_rollout(name, rec, ctx, thr_reward, cost, rng):
    avail = [t for t in rec.available_tests()]
    p0 = lambda S: ctx.proba(rec.patient_id, rec.history, rec.test_results, S)  # noqa: E731
    if name == "no_tests":
        tests = []
    elif name == "all_tests":
        tests = sorted(avail, key=lambda t: cost.get(t.lower(), 0))
    elif name == "random":
        tests = rng.sample(avail, rng.randint(0, len(avail)))
    elif name == "threshold_greedy":
        tests, S = [], set()
        while True:
            p = p0(S)
            cand = [t for t in avail if t not in S and thr_reward.table.justified(t, p, thr_reward.rule)]
            if not cand:
                break
            t = min(cand, key=lambda x: cost.get(x.lower(), 0))
            tests.append(t)
            S.add(t)
    else:
        raise ValueError(name)
    p = p0(set(tests))
    dx = ctx.classes[int(np.argmax(p))] if rng.random() < 0.9 else rng.choice(ctx.classes)
    return tests, dx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    ap.add_argument("--reward_config", default="configs/reward_function/threshold_C.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--max_patients", type=int, default=300)
    ap.add_argument("--trajectories", default=None, help="JSONL from src.evaluate (optional)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    params = load_params(args.params)
    art = params["artifacts_dir"]
    out = os.path.join(art, "replay")
    rng = random.Random(args.seed)

    rcfg = OmegaConf.load(args.reward_config)
    for rf in rcfg.reward_functions:
        if "artifacts_dir" in rf:
            rf.artifacts_dir = art
    reward_funcs = [hydra.utils.instantiate(rf) for rf in rcfg.reward_functions]
    thr = next((r for r in reward_funcs if isinstance(r, ThresholdTestReward)), None)
    if thr is None:
        thr = ThresholdTestReward(artifacts_dir=art)
    ctx = _Context.get(art)
    cost = {k: abs(v) for k, v in params["thresholds"]["test_cost"].items()}
    sev_path = os.path.join(art, "severity.psv")
    sev = {str(p): int(s) for p, s in zip(*read_table(sev_path)[["patient_id", "severity"]].T.values)} \
        if os.path.exists(sev_path) else {}

    recs, _ = load_split(params, args.split)
    recs = recs[: args.max_patients]
    print(f"[s04] {len(recs)} {args.split} patients; reward functions: {[r.__name__ for r in reward_funcs]}")

    # ---- 1) scripted policies, one rollout each ----
    pol_rows = []
    for name in ["no_tests", "all_tests", "random", "threshold_greedy"]:
        batch = []
        for rec in recs:
            tests, dx = policy_rollout(name, rec, ctx, thr, cost, rng)
            batch.append(kwargs_for(rec, tests, dx))
        s = score(reward_funcs, batch)
        row = {"policy": name, "tests_per_patient": np.mean([len(b["provided_tests"]) for b in batch]),
               "accuracy": np.mean([b["diagnosis"] == b["condition"] for b in batch])}
        row.update({k: float(v.mean()) for k, v in s.items()})
        pol_rows.append(row)
    pol = pd.DataFrame(pol_rows)
    write_table(pol, os.path.join(out, "policies.psv"))
    print(pol.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- 2) GRPO-style groups of random rollouts ----
    grp_rows = []
    adv = {True: defaultdict(list), False: defaultdict(list)}
    for rec in recs:
        batch = [kwargs_for(rec, *policy_rollout("random", rec, ctx, thr, cost, rng)) for _ in range(GROUP)]
        s = score(reward_funcs, batch)
        row = {"patient_id": rec.patient_id, "severity": sev.get(rec.patient_id, 0)}
        row.update({f"std_{k}": float(v.std()) for k, v in s.items()})
        grp_rows.append(row)
        tot = s["total"]
        lvl = 1 if sev.get(rec.patient_id, 0) > 0 else 0
        for scaled in (True, False):
            a = (tot - tot.mean()) / (tot.std(ddof=1) + 1e-4) if scaled else tot - tot.mean()
            adv[scaled][lvl].append(float(np.abs(a).mean()))
    grp = pd.DataFrame(grp_rows)
    write_table(grp, os.path.join(out, "groups.psv"))

    checks = []
    if "std_ThresholdTestReward" in grp:
        frac = float((grp["std_ThresholdTestReward"] > 1e-9).mean())
        checks.append(("threshold reward varies within a group", frac >= 0.8, f"{frac:.0%} of groups"))
    by = pol.set_index("policy")["total"]
    checks.append(("threshold_greedy beats random", by["threshold_greedy"] > by["random"],
                   f"{by['threshold_greedy']:.3f} vs {by['random']:.3f}"))
    checks.append(("threshold_greedy beats all_tests", by["threshold_greedy"] > by["all_tests"],
                   f"{by['threshold_greedy']:.3f} vs {by['all_tests']:.3f}"))
    has_sev = any(r.__name__ == "SeverityDiagnosisReward" for r in reward_funcs)
    if has_sev and adv[False][1] and adv[False][0]:
        r_unscaled = np.mean(adv[False][1]) / np.mean(adv[False][0])
        r_scaled = np.mean(adv[True][1]) / np.mean(adv[True][0])
        checks.append(("severe patients get larger advantages without std scaling", r_unscaled > r_scaled,
                       f"|A| severe/non-severe: scaled {r_scaled:.2f}, unscaled {r_unscaled:.2f}"))

    # ---- 3) optional real trajectories ----
    if args.trajectories:
        by_id = {r.patient_id: r for r in load_split(params, "test")[0] + load_split(params, "val")[0]}
        rows = []
        with open(args.trajectories) as f:
            for line in f:
                t = json.loads(line)
                rec = by_id.get(str(t["patient_id"]))
                if rec is None:
                    continue
                d = thr.score(rec.patient_id, rec.history, rec.test_results, t["provided_tests"], t["diagnosis"])
                rows.append({"patient_id": rec.patient_id, "n_tests": d["n_tests"], "n_justified": d["n_justified"],
                             "premature_stop": d["premature_stop"], "threshold_reward": d["reward"],
                             "correct": t["diagnosis"] == rec.label})
        real = pd.DataFrame(rows)
        write_table(real, os.path.join(out, "real_trajectories.psv"))
        js = real.n_justified.sum() / max(real.n_tests.sum(), 1)
        print(f"[s04] real trajectories: {len(real)} patients, {real.n_tests.mean():.2f} tests/patient, "
              f"{js:.1%} of tests justified, premature stops {real.premature_stop.mean():.1%}")

    print("\n[s04] checks")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'WARN'}  {name}: {detail}")
    print(f"[s04] wrote {out}/")


if __name__ == "__main__":
    main()
