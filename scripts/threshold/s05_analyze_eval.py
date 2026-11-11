"""Step 5 (CPU): compare evaluated runs on standard and threshold-specific metrics, with bootstrap CIs.

Input: trajectory dumps from
    src.evaluate ... evaluation.trajectory_dump_file=evaluation/<run>/trajectories.jsonl

    python scripts/threshold/s05_analyze_eval.py --params configs/threshold/params.yaml \
        --runs A=evaluation/A_lacdm/trajectories.jsonl B=evaluation/B/trajectories.jsonl ...

With --pool_seeds, runs named <variant>_s<seed>_st<steps> are pooled per variant (bootstrap
resamples patients, keeping every seed's row for a sampled patient). --reference names the
variant for paired differences (default: the first). Writes <artifacts_dir>/eval/results.psv,
per_run.psv and by_severity.psv.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.reward_function.threshold_reward import ThresholdTestReward  # noqa: E402
from src.threshold.common import load_params, load_split, read_table, write_table  # noqa: E402


def macro_f1(y, p, classes):
    f1s = []
    for c in classes:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def metrics(df, classes, idx=None):
    d = df if idx is None else df.iloc[idx]
    y, p = d.condition.values, d.diagnosis.fillna("none").values
    severe = d.severity.values >= 1
    return {
        "macro_f1": macro_f1(y, p, classes),
        "accuracy": float(np.mean(y == p)),
        "cost_usd": float(d.cost_usd.mean()),
        "tests_per_patient": float(d.n_tests.mean()),
        "justified_share": float(d.n_justified.sum() / max(d.n_tests.sum(), 1)),
        "premature_stop_rate": float(d.premature_stop.mean()),
        "missed_severe_rate": float(np.mean(y[severe] != p[severe])) if severe.any() else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=path/to/trajectories.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--rule", default="any")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--pool_seeds", action="store_true", help="pool runs named <variant>_s<seed>_st<steps>")
    ap.add_argument("--reference", default=None, help="variant (or run) used for paired differences")
    ap.add_argument("--out_subdir", default="eval", help="folder under artifacts_dir for the tables")
    ap.add_argument("--usd_costs", default="configs/evaluation/defaults.yaml")
    args = ap.parse_args()
    params = load_params(args.params)
    art = params["artifacts_dir"]
    out = os.path.join(art, args.out_subdir)
    classes = [d.lower() for d in params["data"]["disease_list"]]
    usd = {k.lower(): v for k, v in yaml.safe_load(open(args.usd_costs))["test_costs_usd"].items()}
    thr = ThresholdTestReward(artifacts_dir=art, rule=args.rule)
    sev = read_table(os.path.join(art, "severity.psv"))
    sev = {str(p): int(s) for p, s in zip(sev.patient_id, sev.severity)}
    recs = {r.patient_id: r for r in load_split(params, args.split)[0]}

    runs = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        rows = []
        with open(path) as f:
            for line in f:
                t = json.loads(line)
                rec = recs.get(str(t["patient_id"]))
                if rec is None:
                    continue
                d = thr.score(rec.patient_id, rec.history, rec.test_results, t["provided_tests"], t["diagnosis"])
                rows.append({"patient_id": rec.patient_id, "condition": rec.label,
                             "diagnosis": (t["diagnosis"] or None), "n_tests": d["n_tests"],
                             "n_justified": d["n_justified"], "premature_stop": d["premature_stop"],
                             "cost_usd": sum(usd.get(x.lower(), 0) for x in t["provided_tests"]),
                             "severity": sev.get(rec.patient_id, 0)})
        df = pd.DataFrame(rows).drop_duplicates("patient_id").set_index("patient_id")
        runs[name] = df
        print(f"[s05] {name}: {len(df)} patients from {path}")

    names = list(runs)
    common = sorted(set.intersection(*(set(df.index) for df in runs.values())))
    for n in names:
        runs[n] = runs[n].loc[common].reset_index()
    print(f"[s05] {len(common)} test patients common to all runs")

    # Group seeds of the same variant: "C_s269_st900" -> "C"
    def variant_of(name):
        m = re.match(r"^(.+)_s\d+_st-?\d+(?:_([A-Za-z0-9]+))?$", name)
        if not (args.pool_seeds and m):
            return name
        return m.group(1) + (f"_{m.group(2)}" if m.group(2) else "")
    groups = {}
    for n in names:
        groups.setdefault(variant_of(n), []).append(n)
    ref = args.reference if args.reference in groups else next(iter(groups))

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(common), len(common)) for _ in range(args.n_boot)]

    def pooled(members, idx=None):
        parts = [runs[m] if idx is None else runs[m].iloc[idx] for m in members]
        return pd.concat(parts, ignore_index=True)

    def boot_metrics(members):
        return [metrics(pooled(members, b), classes) for b in boots]

    ref_point = metrics(pooled(groups[ref]), classes)
    ref_boot = boot_metrics(groups[ref])
    rows = []
    for g, members in groups.items():
        point = metrics(pooled(members), classes)
        bs = ref_boot if g == ref else boot_metrics(members)
        per_seed = [metrics(runs[m], classes) for m in members]
        for k, v in point.items():
            vals = np.array([b[k] for b in bs], dtype=float)
            seed_vals = np.array([ps[k] for ps in per_seed], dtype=float)
            row = {"variant": g, "n_seeds": len(members), "metric": k, "value": v,
                   "ci_lo": np.nanpercentile(vals, 2.5), "ci_hi": np.nanpercentile(vals, 97.5),
                   "seed_min": np.nanmin(seed_vals), "seed_max": np.nanmax(seed_vals)}
            if g != ref:
                diff = vals - np.array([b[k] for b in ref_boot], dtype=float)
                row.update({"diff_vs_ref": v - ref_point[k],
                            "diff_ci_lo": np.nanpercentile(diff, 2.5), "diff_ci_hi": np.nanpercentile(diff, 97.5)})
            rows.append(row)
    res = pd.DataFrame(rows)
    write_table(res, os.path.join(out, "results.psv"))
    per_run = pd.DataFrame([{"run": n, **metrics(runs[n], classes)} for n in names])
    write_table(per_run, os.path.join(out, "per_run.psv"))

    sev_rows = []
    for n in names:
        df = runs[n]
        for lvl, g in df.groupby("severity"):
            sev_rows.append({"run": n, "severity": lvl, "n": len(g),
                             "accuracy": float((g.condition == g.diagnosis).mean()),
                             "tests_per_patient": float(g.n_tests.mean()), "cost_usd": float(g.cost_usd.mean())})
    write_table(pd.DataFrame(sev_rows), os.path.join(out, "by_severity.psv"))

    wide = res.pivot(index="metric", columns="variant", values="value")[list(groups)]
    print(wide.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"[s05] reference = {ref}; wrote {out}/results.psv (pooled over seeds, 95% bootstrap CIs over "
          f"patients, paired differences vs {ref}), per_run.psv, by_severity.psv")


if __name__ == "__main__":
    main()
