"""Stage 1 (CPU): what did each ordered test actually tell us? Mined from real agent trajectories.

For every test an agent ordered, compare the calibrated state model's estimate p(diagnosis | revealed)
before and after the result, and label the order:

    unavailable  the test is not in this patient's record (a wasted turn, no result)
    redundant    KL(after || before) < kl_redundant: the result barely moved anything
    informative  log p(true dx) rose by >= dlogp_informative
    misleading   log p(true dx) fell by >= dlogp_informative
    rule_out     otherwise, a wrong diagnosis fell by >= rule_out_drop (a normal result that excludes
                 a competitor: information, not waste)
    minor        everything else (moved the estimate, but not by much in any useful direction)

The true diagnosis is used only here, for analysis. The trajectories should be from the split they were
evaluated on (normally test); the state model never saw those patients.

    python scripts/threshold/s07_mine_info.py --params configs/threshold/params.yaml \
        --trajectories 'evaluation/*_r3/trajectories.jsonl' [--tag r3]

Writes to <artifacts_dir>/info_mining/<tag>/:
    steps.psv              one row per ordered test        (PATIENT-LEVEL: keep on HiPerGator)
    by_run.psv             per run: tests, $ per patient, category shares, $ on redundant tests
    by_test.psv            per run and test (+ run "ALL"): category shares, mean KL, $ per order
    by_context.psv         context (what was already known) x test, pooled over runs, n >= min_n
    redundancy_rules.psv   context x test cells that are redundant in >= redundant_rule_share of orders
    llm_vs_model.psv       (if hypotheses were logged) did the LLM's hypothesis change, by category
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.threshold.common import NOT_AVAILABLE, load_params, load_split, write_table  # noqa: E402
from src.threshold.state_model import StateModel  # noqa: E402
from src.threshold.value_model import entropy, kl  # noqa: E402

CATEGORIES = ["informative", "rule_out", "minor", "redundant", "misleading", "unavailable"]
IMAGING = ["ct", "mri", "radiograph", "ultrasound"]


def context_key(before: list[str], params: dict) -> str:
    """Coarse description of what was already known: earlier imaging, any labs, physical exam."""
    labs = {t.lower() for t in params["data"]["lab_tests"]}
    img = sorted(t for t in before if t in IMAGING)
    parts = ["+".join(img) if img else "no imaging"]
    parts.append("labs" if any(t in labs for t in before) else "no labs")
    if "physical examination" in before:
        parts.append("PE")
    return ", ".join(parts)


def run_name(path: str) -> str:
    d = os.path.dirname(os.path.normpath(path))
    parts = d.split(os.sep)
    if "evaluation" in parts:
        parts = parts[parts.index("evaluation") + 1:]
    return "/".join(parts) or d


def categorize(row: dict, opt: dict) -> str:
    if not row["available"]:
        return "unavailable"
    if row["kl"] < opt["kl_redundant"]:
        return "redundant"
    if row["dlogp_true"] >= opt["dlogp_informative"]:
        return "informative"
    if row["dlogp_true"] <= -opt["dlogp_informative"]:
        return "misleading"
    if row["max_wrong_drop"] >= opt["rule_out_drop"]:
        return "rule_out"
    return "minor"


def episode_steps(t: dict, rec) -> list[dict]:
    """Ordered list of {test, available, hyp/conf before/after} for one dumped episode."""
    lut = {k.lower(): k for k in rec.test_results}
    if t.get("test_log"):
        out = []
        for e in t["test_log"]:
            if e.get("repeat"):
                continue
            out.append(dict(e))
        return out
    seq = t.get("requested_tests") or t.get("provided_tests") or []
    return [{"test": s.lower(), "available": rec.test_results.get(lut.get(s.lower(), s), NOT_AVAILABLE) != NOT_AVAILABLE}
            for s in seq]


def shares(df: pd.DataFrame) -> dict:
    n = len(df)
    return {f"share_{c}": (float((df.category == c).mean()) if n else np.nan) for c in CATEGORIES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    ap.add_argument("--trajectories", nargs="+", required=True, help="trajectories.jsonl files or globs")
    ap.add_argument("--tag", default="default", help="output subfolder name")
    ap.add_argument("--costs", default="configs/evaluation/defaults.yaml", help="test_costs_usd source")
    args = ap.parse_args()
    params = load_params(args.params)
    opt = params["info_mining"]
    art = params["artifacts_dir"]
    out = os.path.join(art, "info_mining", args.tag)
    usd = {k.lower(): float(v) for k, v in yaml.safe_load(open(args.costs))["test_costs_usd"].items()}

    files = sorted({f for g in args.trajectories for f in (glob.glob(g) or [g]) if os.path.exists(f)})
    if not files:
        sys.exit(f"[s07] no trajectory files match {args.trajectories}")
    print(f"[s07] {len(files)} trajectory files")

    model = StateModel.load(os.path.join(art, "state_model.joblib"))
    classes = model.classes
    by_id, split_of = {}, {}
    for split in ("train", "val", "test"):
        recs, _ = load_split(params, split)
        for r in recs:
            by_id[r.patient_id], split_of[r.patient_id] = r, split
    pf_cache = {}

    def proba(rec, revealed_lower):
        if rec.patient_id not in pf_cache:
            pf_cache[rec.patient_id] = model.feat.patient(rec)
        lut = {k.lower(): k for k in rec.test_results}
        return model.proba(pf_cache[rec.patient_id], [lut.get(t, t) for t in revealed_lower])

    rows, episodes = [], []
    for path in files:
        run = run_name(path)
        with open(path) as f:
            for line in f:
                t = json.loads(line)
                rec = by_id.get(str(t["patient_id"]))
                if rec is None:
                    continue
                y = classes.index(rec.label)
                dx = t.get("diagnosis")
                episodes.append({"run": run, "patient_id": rec.patient_id, "split": split_of[rec.patient_id],
                                 "correct": dx == rec.label, "diagnosed": dx is not None,
                                 "end_reason": t.get("end_reason"),
                                 "repeats": max(0, (t.get("request_count") or 0) - len(t.get("requested_tests") or [])),
                                 "has_log": bool(t.get("test_log"))})
                before = []
                for i, e in enumerate(episode_steps(t, rec)):
                    test = e["test"].lower()
                    r = {"run": run, "patient_id": rec.patient_id, "split": split_of[rec.patient_id], "step": i,
                         "test": test, "context": context_key(before, params), "n_before": len(before),
                         "available": bool(e["available"]), "cost_usd": usd.get(test, 0.0) if e["available"] else 0.0,
                         "final_correct": dx == rec.label,
                         "hyp_before": e.get("hyp_before"), "hyp_after": e.get("hyp_after"),
                         "conf_before": e.get("conf_before"), "conf_after": e.get("conf_after")}
                    if e["available"]:
                        p0, p1 = proba(rec, before), proba(rec, before + [test])
                        wrong = [j for j in range(len(classes)) if j != y]
                        r.update({"kl": kl(p1, p0), "d_entropy": entropy(p1) - entropy(p0),
                                  "p_true_before": float(p0[y]), "p_true_after": float(p1[y]),
                                  "dlogp_true": float(np.log(max(p1[y], 1e-9)) - np.log(max(p0[y], 1e-9))),
                                  "max_wrong_drop": float(max(p0[j] - p1[j] for j in wrong)),
                                  "argmax_before": classes[int(np.argmax(p0))],
                                  "argmax_after": classes[int(np.argmax(p1))]})
                        before.append(test)
                    else:
                        r.update({"kl": np.nan, "d_entropy": np.nan, "p_true_before": np.nan, "p_true_after": np.nan,
                                  "dlogp_true": np.nan, "max_wrong_drop": np.nan,
                                  "argmax_before": None, "argmax_after": None})
                    r["category"] = categorize(r, opt)
                    rows.append(r)

    steps = pd.DataFrame(rows)
    eps = pd.DataFrame(episodes)
    if steps.empty:
        sys.exit("[s07] no test orders found (are the patient ids from this data?)")
    if (steps.split == "train").any():
        print(f"[s07] WARNING: {int((steps.split == 'train').sum())} orders are on training patients; the state "
              f"model saw them, so their KL is optimistic")
    write_table(steps, os.path.join(out, "steps.psv"))

    # ---- per run ----
    run_rows = []
    for run, g in eps.groupby("run"):
        s = steps[steps.run == run]
        n = len(g)
        row = {"run": run, "patients": n, "accuracy": g.correct.mean(), "diagnosed": g.diagnosed.mean(),
               "orders_per_patient": len(s) / n,
               "revealed_per_patient": s.available.sum() / n,
               "usd_per_patient": s.cost_usd.sum() / n,
               "usd_redundant_per_patient": s[s.category == "redundant"].cost_usd.sum() / n,
               "usd_informative_or_rule_out_per_patient": s[s.category.isin(["informative", "rule_out"])].cost_usd.sum() / n,
               "unavailable_per_patient": (s.category == "unavailable").sum() / n,
               "repeat_requests_per_patient": g.repeats.sum() / n,
               "has_hypothesis_log": bool(g.has_log.any())}
        row.update(shares(s))
        run_rows.append(row)
    by_run = pd.DataFrame(run_rows)
    write_table(by_run, os.path.join(out, "by_run.psv"))

    # ---- per test ----
    test_rows = []
    for run, s in [("ALL", steps)] + list(steps.groupby("run")):
        for test, g in s.groupby("test"):
            row = {"run": run, "test": test, "orders": len(g), "mean_kl": g.kl.mean(),
                   "mean_dlogp_true": g.dlogp_true.mean(), "usd_per_order": usd.get(test, 0.0)}
            row.update(shares(g))
            test_rows.append(row)
    write_table(pd.DataFrame(test_rows), os.path.join(out, "by_test.psv"))

    # ---- context x test (pooled; available orders only; small cells suppressed) ----
    av = steps[steps.available]
    ctx_rows = []
    for (ctx, test), g in av.groupby(["context", "test"]):
        if len(g) < opt["min_n"]:
            continue
        row = {"context": ctx, "test": test, "orders": len(g), "mean_kl": g.kl.mean(),
               "usd_per_order": usd.get(test, 0.0)}
        row.update(shares(g))
        ctx_rows.append(row)
    by_ctx = pd.DataFrame(ctx_rows)
    write_table(by_ctx, os.path.join(out, "by_context.psv"))
    rules = by_ctx[by_ctx.share_redundant >= opt["redundant_rule_share"]].sort_values(
        ["share_redundant", "orders"], ascending=False) if not by_ctx.empty else by_ctx
    write_table(rules, os.path.join(out, "redundancy_rules.psv"))

    # ---- does the LLM's own hypothesis react to the same tests? ----
    h = steps[steps.available & steps.hyp_before.notna() & steps.hyp_after.notna()].copy()
    if not h.empty:
        h["llm_hyp_changed"] = h.hyp_before != h.hyp_after
        h["llm_conf_change"] = pd.to_numeric(h.conf_after, errors="coerce") - pd.to_numeric(h.conf_before, errors="coerce")
        h["model_argmax_changed"] = h.argmax_before != h.argmax_after
        lvm = h.groupby("category").agg(orders=("test", "size"), llm_hyp_changed=("llm_hyp_changed", "mean"),
                                        llm_mean_conf_change=("llm_conf_change", "mean"),
                                        model_argmax_changed=("model_argmax_changed", "mean")).reset_index()
        write_table(lvm, os.path.join(out, "llm_vs_model.psv"))
        print("\n[s07] LLM hypothesis vs state model, by category\n" + lvm.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    else:
        print("[s07] no hypothesis log in these dumps (older runs, or decision-agent-only): llm_vs_model.psv skipped")

    cols = ["run", "patients", "accuracy", "orders_per_patient", "usd_per_patient", "usd_redundant_per_patient",
            "share_informative", "share_rule_out", "share_redundant", "share_unavailable"]
    print("\n[s07] per run\n" + by_run[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if not rules.empty:
        print(f"\n[s07] redundancy rules (n >= {opt['min_n']}, redundant >= {opt['redundant_rule_share']:.0%})\n"
              + rules[["context", "test", "orders", "share_redundant", "usd_per_order"]].head(15).to_string(index=False))
    print(f"\n[s07] wrote {out}/  (steps.psv is patient-level: do not copy it off HiPerGator)")


if __name__ == "__main__":
    main()
