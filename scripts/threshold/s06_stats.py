"""Step 6 (CPU): hypothesis tests between variants, plus seed-level results.

Input: the same trajectory dumps as s05 (evaluation/<run>/trajectories.jsonl); each line carries the
patient id, the true condition and the diagnosis, so no other files are needed.

    python scripts/threshold/s06_stats.py --runs A_s269_st900_r3=evaluation/.../trajectories.jsonl ... \
        --reference A_fix_r3 --out artifacts/threshold_neg/eval_r3

Runs named <variant>_s<seed>_st<steps>[_<tag>] are grouped into variant "<variant>_<tag>".

For each comparison X vs Y (default: every variant vs --reference; or --compare X:Y ...):
  * exact McNemar test on per-patient correctness, for each seed run by both (seed-matched pairs);
  * paired permutation tests over patients (sign flips / label swaps, --n_perm), pooling matched
    seeds: difference in accuracy and in macro-F1 (seed-averaged);
  * Fisher's exact test on the number of collapsed runs (none_fraction > --collapse_threshold).
    Either side may join variants with "+" (e.g. B_r3+D_r3:A_r3); then only Fisher is computed.
Holm's correction is applied within each test family (McNemar, permutation-accuracy,
permutation-macro-F1, Fisher) across all comparisons. Wilson 95% intervals are given for every
run's accuracy and for each variant's pooled accuracy (the pooled interval treats seeds as
independent samples, so it is narrower than it should be; prefer the seed range).

Writes <out>/seeds.psv (one row per run), variants.psv and tests.psv. Aggregates only.
"""

import argparse
import csv
import json
import math
import os
import re

import numpy as np
import pandas as pd

CLASSES = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]
END_REASONS = ["diagnosis", "format_error", "max_steps", "max_length"]
NAME_RE = re.compile(r"^(.+)_s(\d+)_st-?\d+(?:_([A-Za-z0-9]+))?$")


# ---------------------------------------------------------------- small exact statistics
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for [[a, b], [c, d]] (sum of tables no more likely than observed)."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d

    def prob(x):
        return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)

    p_obs = prob(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-7)))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- metrics on coded predictions
def macro_f1_batch(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Macro-F1 along the last axis. pred: (..., N) int codes (-1 = no diagnosis); y: (N,)."""
    f1s = []
    for c in range(len(CLASSES)):
        p_c, y_c = pred == c, y == c
        tp = (p_c & y_c).sum(-1)
        fp = (p_c & ~y_c).sum(-1)
        fn = (~p_c & y_c).sum(-1)
        den = 2 * tp + fp + fn
        f1s.append(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0))
    return np.mean(f1s, axis=0)


def variant_seed(name: str) -> tuple[str, str | None]:
    m = NAME_RE.match(name)
    if not m:
        return name, None
    return m.group(1) + (f"_{m.group(3)}" if m.group(3) else ""), m.group(2)


def load_run(path: str) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            t = json.loads(line)
            rows.append({"patient_id": str(t["patient_id"]), "condition": str(t["condition"]).lower(),
                         "diagnosis": (t.get("diagnosis") or None),
                         "n_tests": len(t.get("provided_tests") or []),
                         "end_reason": t.get("end_reason"), "n_lenient": t.get("n_lenient")})
    return pd.DataFrame(rows).drop_duplicates("patient_id").set_index("patient_id")


def code(series: pd.Series) -> np.ndarray:
    lut = {c: i for i, c in enumerate(CLASSES)}
    return np.array([lut.get(str(v).lower(), -1) if v is not None else -1 for v in series], dtype=int)


def write_table(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, sep="|", index=False, quoting=csv.QUOTE_ALL)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=path/to/trajectories.jsonl")
    ap.add_argument("--reference", default=None, help="variant compared against (default: first)")
    ap.add_argument("--compare", nargs="*", default=None, help="X:Y pairs; '+' joins variants (Fisher only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--collapse_threshold", type=float, default=0.5)
    ap.add_argument("--exclude_collapsed", action="store_true",
                    help="drop collapsed runs from the paired tests (default: keep them; collapse is an outcome)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs, meta = {}, {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        runs[name] = load_run(path)
        meta[name] = variant_seed(name)
    common = sorted(set.intersection(*(set(df.index) for df in runs.values())))
    if not common:
        raise SystemExit("[s06] no patients common to all runs")
    for n in runs:
        runs[n] = runs[n].loc[common]
    y = code(next(iter(runs.values())).condition)
    if (y < 0).any():
        raise SystemExit("[s06] unknown condition labels in the trajectories")
    print(f"[s06] {len(runs)} runs, {len(common)} common patients")

    # ---- seed-level table
    seed_rows, preds, correct = [], {}, {}
    for n, df in runs.items():
        p = code(df.diagnosis)
        preds[n], correct[n] = p, (p == y)
        k, N = int(correct[n].sum()), len(y)
        lo, hi = wilson(k, N)
        none_frac = float((p < 0).mean())
        row = {"run": n, "variant": meta[n][0], "seed": meta[n][1], "n": N,
               "accuracy": k / N, "acc_wilson_lo": lo, "acc_wilson_hi": hi,
               "macro_f1": float(macro_f1_batch(p, y)), "none_fraction": none_frac,
               "collapsed": none_frac > args.collapse_threshold,
               "accuracy_when_diagnosed": float(correct[n][p >= 0].mean()) if (p >= 0).any() else float("nan"),
               "tests_per_patient": float(df.n_tests.mean())}
        if df.end_reason.notna().any():
            for r in END_REASONS:
                row[f"end_{r}"] = float((df.end_reason == r).mean())
        if df.n_lenient.notna().any():
            row["lenient_rescued"] = float((df.n_lenient.fillna(0) > 0).mean())
        seed_rows.append(row)
    seeds = pd.DataFrame(seed_rows)
    write_table(seeds, os.path.join(args.out, "seeds.psv"))

    # ---- variant table
    groups = {}
    for n in runs:
        groups.setdefault(meta[n][0], []).append(n)
    var_rows = []
    for v, members in groups.items():
        s = seeds[seeds.variant == v]
        ok = s[~s.collapsed]
        k = int(sum(correct[m].sum() for m in members))
        N = len(y) * len(members)
        lo, hi = wilson(k, N)
        var_rows.append({
            "variant": v, "n_runs": len(members), "n_collapsed": int(s.collapsed.sum()),
            "accuracy_mean": s.accuracy.mean(), "accuracy_sd": s.accuracy.std(ddof=1) if len(s) > 1 else float("nan"),
            "accuracy_min": s.accuracy.min(), "accuracy_max": s.accuracy.max(),
            "pooled_acc_wilson_lo": lo, "pooled_acc_wilson_hi": hi,
            "macro_f1_mean": s.macro_f1.mean(), "macro_f1_sd": s.macro_f1.std(ddof=1) if len(s) > 1 else float("nan"),
            "macro_f1_min": s.macro_f1.min(), "macro_f1_max": s.macro_f1.max(),
            "accuracy_mean_valid": ok.accuracy.mean() if len(ok) else float("nan"),
            "macro_f1_mean_valid": ok.macro_f1.mean() if len(ok) else float("nan"),
        })
    variants = pd.DataFrame(var_rows)
    write_table(variants, os.path.join(args.out, "variants.psv"))

    # ---- comparisons
    ref = args.reference if args.reference in groups else next(iter(groups))
    pairs = [tuple(c.split(":", 1)) for c in args.compare] if args.compare else \
        [(v, ref) for v in groups if v != ref]
    rng = np.random.default_rng(args.seed)
    tests = []
    for xs, ys in pairs:
        xv, yv = xs.split("+"), ys.split("+")
        missing = [v for v in xv + yv if v not in groups]
        if missing:
            print(f"[s06] skip {xs} vs {ys}: unknown variant(s) {missing}")
            continue
        xr = [m for v in xv for m in groups[v]]
        yr = [m for v in yv for m in groups[v]]
        cx = int(seeds.set_index("run").loc[xr, "collapsed"].sum())
        cy = int(seeds.set_index("run").loc[yr, "collapsed"].sum())
        tests.append({"family": "fisher_collapse", "x": xs, "y": ys, "seed": "",
                      "stat": f"{cx}/{len(xr)} vs {cy}/{len(yr)}",
                      "estimate": cx / len(xr) - cy / len(yr),
                      "p": fisher_exact(cx, len(xr) - cx, cy, len(yr) - cy)})
        if len(xv) > 1 or len(yv) > 1:
            continue

        def by_seed(members):
            return {meta[m][1]: m for m in members
                    if not (args.exclude_collapsed and seeds.set_index("run").loc[m, "collapsed"])}
        bx, by = by_seed(xr), by_seed(yr)
        matched = sorted(set(bx) & set(by) - {None})
        if not matched and len(bx) == 1 and len(by) == 1:   # unpooled single runs
            matched = [None]
            bx, by = {None: next(iter(bx.values()))}, {None: next(iter(by.values()))}
        if not matched:
            print(f"[s06] {xs} vs {ys}: no seed run by both; paired tests skipped")
            continue

        # exact McNemar per matched seed
        for s in matched:
            a, b = correct[bx[s]], correct[by[s]]
            n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
            tests.append({"family": "mcnemar_exact", "x": xs, "y": ys, "seed": s or "",
                          "stat": f"x_only={n10} y_only={n01}",
                          "estimate": float(a.mean() - b.mean()), "p": mcnemar_exact(n10, n01)})

        # paired permutation over patients, matched seeds pooled
        PX = np.stack([preds[bx[s]] for s in matched])          # (S, N)
        PY = np.stack([preds[by[s]] for s in matched])
        d = (PX == y).mean(0) - (PY == y).mean(0)                # per-patient accuracy difference
        obs = d.mean()
        flips = rng.choice([-1.0, 1.0], size=(args.n_perm, len(y)))
        null = (flips * d).mean(1)
        p_acc = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (args.n_perm + 1)
        tests.append({"family": "perm_accuracy", "x": xs, "y": ys, "seed": f"{len(matched)} matched",
                      "stat": "mean diff", "estimate": float(obs), "p": float(p_acc)})

        obs_f1 = float(macro_f1_batch(PX, y).mean() - macro_f1_batch(PY, y).mean())
        hits = 0
        for start in range(0, args.n_perm, 1000):              # chunks keep memory small
            k = min(1000, args.n_perm - start)
            swap = rng.random((k, 1, len(y))) < 0.5
            QX = np.where(swap, PY[None], PX[None])              # (k, S, N)
            QY = np.where(swap, PX[None], PY[None])
            null_f1 = macro_f1_batch(QX, y).mean(1) - macro_f1_batch(QY, y).mean(1)
            hits += int(np.sum(np.abs(null_f1) >= abs(obs_f1) - 1e-12))
        tests.append({"family": "perm_macro_f1", "x": xs, "y": ys, "seed": f"{len(matched)} matched",
                      "stat": "mean diff", "estimate": obs_f1, "p": (hits + 1) / (args.n_perm + 1)})

    res = pd.DataFrame(tests)
    if len(res):
        res["p_holm"] = np.nan
        for fam, idx in res.groupby("family").groups.items():
            res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"].tolist())
    write_table(res, os.path.join(args.out, "tests.psv"))

    pd.set_option("display.width", 200)
    print(variants[["variant", "n_runs", "n_collapsed", "accuracy_mean", "macro_f1_mean",
                    "macro_f1_min", "macro_f1_max"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if len(res):
        print(res[res.family != "mcnemar_exact"].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"[s06] reference = {ref}; wrote {args.out}/seeds.psv, variants.psv, tests.psv")


if __name__ == "__main__":
    main()
