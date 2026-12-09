"""Final tables for the report and plots: mean +/- std over seeds, gaps to
retrain, and the success rule from the protocol. Never edit these by hand.

    python summarize.py                       # uses results/master_table.csv (+ attack_table.csv)
    python summarize.py --headline-attack lira_online --n-shadow 8

Outputs
  results/summary_by_method.csv   one row per (scenario, stage, method)
  results/gaps_per_seed.csv       one row per unlearned model: its gap to the retrained mean

Success rule (ATTACK_PROTOCOL.md, Section 9)
  random set: headline-attack TPR at 1% FPR, attack AUC and forget accuracy of
              the method's seed mean all lie within 2 std of the retrained mean
  class set : forget accuracy within 2 std of the retrained mean, and test
              accuracy on the eight remaining classes within 2 points of the
              original models' mean
  overshoot : forget accuracy more than 2 std BELOW the retrained mean
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ACC_KEYS = ["forget_accuracy", "retain_accuracy", "validation_accuracy", "test_accuracy",
            "validation_remaining_accuracy", "validation_forgotten_accuracy",
            "test_remaining_accuracy", "test_forgotten_accuracy",
            "loss_tpr_at_1pct_fpr", "loss_auc"]


def num(v):
    return float(v) if v not in ("", None) else np.nan


def mean_sd(values):
    v = np.array([x for x in values if not np.isnan(x)])
    if len(v) == 0:
        return np.nan, np.nan, 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan, len(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--headline-attack", default="lira_online",
                    help="attack used for the success rule; falls back to the loss attack if missing")
    ap.add_argument("--n-shadow", default="8")
    ap.add_argument("--k-sd", type=float, default=2.0)
    ap.add_argument("--remaining-margin", type=float, default=2.0)
    args = ap.parse_args()

    res = Path(args.results)
    rows = list(csv.DictReader((res / "master_table.csv").open()))
    attacks = defaultdict(dict)
    at_path = res / "attack_table.csv"
    if at_path.exists():
        for r in csv.DictReader(at_path.open()):
            if r["n_shadow"] == str(args.n_shadow):
                attacks[(r["run_id"], r["scenario"])][r["attack"]] = r
    for r in rows:
        for name, a in attacks.get((r["run_id"], r["scenario"]), {}).items():
            r[f"{name}_tpr_at_1pct_fpr"] = a["tpr_at_1pct_fpr"]
            r[f"{name}_auc"] = a["auc"]
    attack_names = sorted({n for d in attacks.values() for n in d})
    keys = ACC_KEYS + [f"{n}_{m}" for n in attack_names for m in ("tpr_at_1pct_fpr", "auc")]
    head = args.headline_attack if args.headline_attack in attack_names else "loss"
    if head == "loss":
        print("headline attack: loss-threshold (no shadow-model results found)")

    groups = defaultdict(list)
    for r in rows:
        groups[(r["scenario"], r["stage"], r["method"])].append(r)

    stats = {}
    for g, rs in groups.items():
        stats[g] = {k: mean_sd([num(r.get(k, "")) for r in rs]) for k in keys}

    # Gaps and success
    out_rows, gap_rows = [], []
    for (scen, stage, method), st in sorted(stats.items()):
        row = {"scenario": scen, "stage": stage, "method": method,
               "n_seeds": max(n for _, _, n in st.values())}
        for k, (m, s, _) in st.items():
            row[f"{k}_mean"] = "" if np.isnan(m) else round(m, 4)
            row[f"{k}_sd"] = "" if np.isnan(s) else round(s, 4)
        ret = stats.get((scen, "retrain", "none"))
        orig = stats.get((scen, "orig", "none"))
        if ret and stage in ("unlearn", "orig"):
            checks = {}
            for k in ("forget_accuracy", f"{head}_tpr_at_1pct_fpr", f"{head}_auc"):
                if k not in st:
                    continue
                m, _, _ = st[k]
                rm, rs, _ = ret[k]
                row[f"{k}_gap_to_retrain"] = "" if np.isnan(m) else round(m - rm, 4)
                checks[k] = (not np.isnan(rs)) and abs(m - rm) <= args.k_sd * rs
            fm, _, _ = st["forget_accuracy"]
            rm, rs, _ = ret["forget_accuracy"]
            row["overshoot"] = bool((not np.isnan(rs)) and fm < rm - args.k_sd * rs)
            if scen == "rand":
                row["success"] = all(checks.values())
            else:
                om = orig["test_remaining_accuracy"][0] if orig else np.nan
                um = st["test_remaining_accuracy"][0]
                row["remaining_drop_vs_original"] = "" if np.isnan(om) else round(om - um, 4)
                row["success"] = bool(checks.get("forget_accuracy", False)
                                      and not np.isnan(om) and om - um <= args.remaining_margin)
            row["headline_attack"] = head
        out_rows.append(row)

        if stage == "unlearn" and ret:
            for r in groups[(scen, stage, method)]:
                gap_rows.append({"run_id": r["run_id"], "scenario": scen, "method": method,
                                 "seed": r["seed"],
                                 **{f"{k}_gap_to_retrain": round(num(r.get(k, "")) - ret[k][0], 4)
                                    for k in ("forget_accuracy", f"{head}_tpr_at_1pct_fpr", f"{head}_auc",
                                              "test_accuracy")
                                    if k in ret and r.get(k, "") != ""}})

    fields = sorted({k for r in out_rows for k in r}, key=lambda k: (k not in ("scenario", "stage", "method", "n_seeds"), k))
    with (res / "summary_by_method.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(out_rows)
    if gap_rows:
        gfields = sorted({k for r in gap_rows for k in r}, key=lambda k: (k not in ("run_id", "scenario", "method", "seed"), k))
        with (res / "gaps_per_seed.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=gfields)
            w.writeheader(); w.writerows(gap_rows)
    for r in out_rows:
        print(r["scenario"], r["stage"], r["method"], "n =", r["n_seeds"],
              "success =", r.get("success", "-"), "overshoot =", r.get("overshoot", "-"))


if __name__ == "__main__":
    main()
