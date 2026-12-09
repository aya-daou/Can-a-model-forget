"""Shadow-model attacks: LiRA (main) and RMIA (secondary).

    python reference_attacks.py --n-shadow 8            # after the shadow bank and evaluate.py
    python reference_attacks.py --n-shadow 16           # if the optional 9-16 exist

Inputs
  results/shadow_scores/shadow-all-none-k*.npz   from train_shadow.py
  results/scores/<run_id>.npz                    from evaluate.py (every target model)
  attack_sets/                                   frozen members / non-members
Output
  results/attack_table.csv  one row per (target model, scenario, attack)

LiRA, online, fixed variance (Carlini et al., 2022)
  score s = logit-scaled confidence of the true class.
  For each image: mean of s over shadows that trained on it (mu_in) and over
  shadows that did not (mu_out). One variance for "in" and one for "out",
  pooled over all images (the paper finds this better below 64 shadows).
  Attack score = log N(s; mu_in, var_in) - log N(s; mu_out, var_out).
LiRA, offline (diagnostic): only the "out" side, one-sided:
  attack score = Phi((s - mu_out) / sd_out).
RMIA, online, gamma = 1 (Zarifzadeh et al., 2024)
  Pr(x) = mean true-class probability over all shadows (half in, half out).
  ratio(x) = p_target(x) / Pr(x). Attack score = share of reference images z
  with ratio(z) <= ratio(x). z = pool images in no attack set.

Higher attack score = "more likely a member" for every attack.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import norm

from mia_core import attack_metrics, reference_population
from split_io import load_split_arrays

COLUMNS = ["run_id", "scenario", "attack", "n_shadow", "tpr_at_1pct_fpr",
           "tpr_at_1pct_fpr_ci_low", "tpr_at_1pct_fpr_ci_high", "tpr_at_0.1pct_fpr",
           "auc", "auc_ci_low", "auc_ci_high", "balanced_accuracy",
           "n_members", "n_non_members"]


def load_shadow_bank(score_dir: Path, n_shadow: int) -> dict:
    """Return logit_conf, prob and inside matrices of shape [n_images, n_shadow]."""
    files = [score_dir / f"shadow-all-none-k{k}.npz" for k in range(1, n_shadow + 1)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing shadow scores: {missing}")
    parts = [np.load(f) for f in files]
    bank = {key: np.stack([p[key] for p in parts], axis=1) for key in ("logit_conf", "prob", "inside")}
    bank["inside"] = bank["inside"].astype(bool)
    n_in = bank["inside"].sum(1)
    if not (n_in == n_shadow // 2).all():
        raise SystemExit("every image must be inside exactly half of the shadows used; "
                         "use n_shadow = 8 or 16 with the frozen membership table")
    return bank


def fit_lira(bank: dict) -> dict:
    """Per-image means; one pooled variance for 'in' and one for 'out'."""
    s, inside = bank["logit_conf"], bank["inside"]
    k_in = inside.sum(1, keepdims=True)
    k_out = (~inside).sum(1, keepdims=True)
    mu_in = (s * inside).sum(1) / k_in[:, 0]
    mu_out = (s * ~inside).sum(1) / k_out[:, 0]
    r_in = (s - mu_in[:, None])[inside]
    r_out = (s - mu_out[:, None])[~inside]
    # unbiased pooled variance: subtract one degree of freedom per fitted mean
    var_in = (r_in ** 2).sum() / (r_in.size - len(mu_in))
    var_out = (r_out ** 2).sum() / (r_out.size - len(mu_out))
    return {"mu_in": mu_in, "mu_out": mu_out, "sd_in": float(np.sqrt(var_in)),
            "sd_out": float(np.sqrt(var_out))}


def lira_online(s, ids, fit):
    return (norm.logpdf(s, fit["mu_in"][ids], fit["sd_in"])
            - norm.logpdf(s, fit["mu_out"][ids], fit["sd_out"]))


def lira_offline(s, ids, fit):
    return norm.cdf((s - fit["mu_out"][ids]) / fit["sd_out"])


def rmia_online(p_target_x, ids_x, p_target_z, ids_z, pr_all, gamma=1.0):
    """Share of reference images z whose likelihood ratio x beats by at least gamma."""
    ratio_x = p_target_x / np.maximum(pr_all[ids_x], 1e-300)
    ratio_z = np.sort(p_target_z / np.maximum(pr_all[ids_z], 1e-300))
    # LR(x, z) = ratio_x / ratio_z >= gamma  <=>  ratio_z <= ratio_x / gamma
    return np.searchsorted(ratio_z, ratio_x / gamma, side="right") / len(ratio_z)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shadow", type=int, default=8, choices=(8, 16))
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--attack-sets", default="attack_sets")
    ap.add_argument("--results", default="results")
    ap.add_argument("--targets", nargs="*", default=None,
                    help="run IDs; default = every model in results/scores")
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()

    res = Path(args.results)
    bank = load_shadow_bank(res / "shadow_scores", args.n_shadow)
    fit = fit_lira(bank)
    pr_all = bank["prob"].mean(1)                     # RMIA's Pr(x), online
    print(f"LiRA fit with {args.n_shadow} shadows: sd_in {fit['sd_in']:.3f}  sd_out {fit['sd_out']:.3f}  "
          f"mean(mu_in - mu_out) {np.mean(fit['mu_in'] - fit['mu_out']):.3f}")

    attack = {s: dict(np.load(Path(args.attack_sets) / f"attack_{s}.npz")) for s in ("rand", "class")}
    z_ids = reference_population(load_split_arrays(args.splits, "rand"), attack)
    print(f"RMIA reference images z: {len(z_ids)}")

    table = res / "attack_table.csv"
    done = {(r["run_id"], r["scenario"], r["attack"], r["n_shadow"])
            for r in csv.DictReader(table.open())} if table.exists() else set()
    targets = args.targets or sorted(p.stem for p in (res / "scores").glob("*.npz"))

    for run_id in targets:
        sc = np.load(res / "scores" / f"{run_id}.npz")
        where = {int(i): k for k, i in enumerate(sc["train_ids"])}

        def take(ids, key):
            return sc[f"train_{key}"][np.fromiter((where[int(i)] for i in ids), np.int64, len(ids))]

        forget_set = run_id.split("-")[1]
        scenarios = ["rand", "class"] if forget_set == "all" else [forget_set]
        p_z = take(z_ids, "prob")
        for scen in scenarios:
            mem, non = attack[scen]["members"], attack[scen]["non_members"]
            scores = {
                "lira_online": (lira_online(take(mem, "logit_conf"), mem, fit),
                                lira_online(take(non, "logit_conf"), non, fit)),
                "lira_offline": (lira_offline(take(mem, "logit_conf"), mem, fit),
                                 lira_offline(take(non, "logit_conf"), non, fit)),
                "rmia_online": (rmia_online(take(mem, "prob"), mem, p_z, z_ids, pr_all),
                                rmia_online(take(non, "prob"), non, p_z, z_ids, pr_all)),
            }
            for name, (m_s, n_s) in scores.items():
                if (run_id, scen, name, str(args.n_shadow)) in done:
                    continue
                met = attack_metrics(m_s, n_s, n_boot=args.n_boot)
                row = {"run_id": run_id, "scenario": scen, "attack": name, "n_shadow": args.n_shadow,
                       "tpr_at_1pct_fpr": round(met["tpr_at_1pct_fpr"], 5),
                       "tpr_at_1pct_fpr_ci_low": round(met["tpr_at_1pct_fpr_ci95"][0], 5),
                       "tpr_at_1pct_fpr_ci_high": round(met["tpr_at_1pct_fpr_ci95"][1], 5),
                       "tpr_at_0.1pct_fpr": round(met["tpr_at_0.1pct_fpr"], 5),
                       "auc": round(met["auc"], 5), "auc_ci_low": round(met["auc_ci95"][0], 5),
                       "auc_ci_high": round(met["auc_ci95"][1], 5),
                       "balanced_accuracy": round(met["best_balanced_accuracy"], 5),
                       "n_members": met["n_members"], "n_non_members": met["n_non_members"]}
                new = not table.exists()
                with table.open("a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=COLUMNS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(f"{run_id:24s} {scen:5s} {name:12s} TPR@1%FPR {100*met['tpr_at_1pct_fpr']:.2f}%  "
                      f"AUC {met['auc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
