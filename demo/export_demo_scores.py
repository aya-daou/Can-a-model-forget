"""Export per-image online LiRA scores for the demo's "Can an attacker tell?" tab.

Random forget set, seed 1, six models. Run once on the machine that has the
frozen evaluation results (the unzipped C_results_dec4 folder):

    python demo/export_demo_scores.py --results path/to/C_results_dec4/results

Needs only numpy, scipy and scikit-learn (no PyTorch).

Inputs
  <results>/scores/<run_id>.npz              per-image scores of each target model
  <results>/shadow_scores/shadow-all-none-k1..k8.npz
  <results>/attack_table.csv                 frozen attack table, used as a check
  attack_sets/attack_rand.npz                frozen members / non-members

Outputs (in --out, default: demo_attack_data/)
  demo_lira_scores_seed1.csv   image_id, is_member, model, lira_score, caught
  demo_thresholds_seed1.csv    per model: threshold, caught count, TPR, false alarms
  demo_pick_images_seed1.csv   the deleted images the attack catches on the original
                               model, with each model's score and verdict (for part 3)

The LiRA maths is copied line for line from reference_attacks.py and the TPR from
mia_core.py, so the numbers reproduce the frozen attack table. The script stops
with an error if any model's TPR does not match it.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_curve

MODELS = [  # (demo name, run_id)
    ("Original", "orig-all-none-s1"),
    ("FT", "unlearn-rand-ft-s1"),
    ("GA", "unlearn-rand-ga-s1"),
    ("RL", "unlearn-rand-rl-s1"),
    ("SalUn", "unlearn-rand-salun-s1"),
    ("Retrained", "retrain-rand-none-s1"),
]
N_SHADOW = 8


# ---- same as reference_attacks.py -------------------------------------------
def load_shadow_bank(score_dir: Path) -> dict:
    files = [score_dir / f"shadow-all-none-k{k}.npz" for k in range(1, N_SHADOW + 1)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing shadow scores in {score_dir}: {missing}")
    parts = [np.load(f) for f in files]
    bank = {key: np.stack([p[key] for p in parts], axis=1) for key in ("logit_conf", "inside")}
    bank["inside"] = bank["inside"].astype(bool)
    if not (bank["inside"].sum(1) == N_SHADOW // 2).all():
        raise SystemExit("every image must be inside exactly 4 of the 8 shadows")
    return bank


def fit_lira(bank: dict) -> dict:
    s, inside = bank["logit_conf"], bank["inside"]
    k_in = inside.sum(1, keepdims=True)
    k_out = (~inside).sum(1, keepdims=True)
    mu_in = (s * inside).sum(1) / k_in[:, 0]
    mu_out = (s * ~inside).sum(1) / k_out[:, 0]
    r_in = (s - mu_in[:, None])[inside]
    r_out = (s - mu_out[:, None])[~inside]
    var_in = (r_in ** 2).sum() / (r_in.size - len(mu_in))
    var_out = (r_out ** 2).sum() / (r_out.size - len(mu_out))
    return {"mu_in": mu_in, "mu_out": mu_out,
            "sd_in": float(np.sqrt(var_in)), "sd_out": float(np.sqrt(var_out))}


def lira_online(s, ids, fit):
    return (norm.logpdf(s, fit["mu_in"][ids], fit["sd_in"])
            - norm.logpdf(s, fit["mu_out"][ids], fit["sd_out"]))


# ---- threshold at 1% FPR, same ROC as mia_core._summary ---------------------
def threshold_at_1pct_fpr(member_scores, non_member_scores):
    """Lowest score cut-off whose false-positive rate is at most 1%.

    mia_core reports TPR@1%FPR = max(tpr[fpr <= 0.01]) from sklearn's roc_curve.
    The matching cut-off is the threshold at that ROC point; an image counts as
    'caught' when its score is >= the cut-off.
    """
    y = np.r_[np.ones(len(member_scores)), np.zeros(len(non_member_scores))]
    s = np.r_[member_scores, non_member_scores]
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    ok = np.flatnonzero(fpr <= 0.01)
    best = ok[np.argmax(tpr[ok])]
    # several ROC points can share the best TPR; take the lowest threshold among them
    same = ok[tpr[ok] == tpr[best]]
    i = same[np.argmin(thr[same])]
    return float(thr[i]), float(tpr[i]), float(fpr[i])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="the 'results' folder of C_results_dec4")
    ap.add_argument("--attack-set", default=str(Path(__file__).resolve().parent.parent / "attack_sets" / "attack_rand.npz"))
    ap.add_argument("--out", default="demo_attack_data")
    args = ap.parse_args()

    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    attack = np.load(args.attack_set)
    mem, non = attack["members"].astype(np.int64), attack["non_members"].astype(np.int64)
    print(f"attack set: {len(mem)} members (deleted images), {len(non)} non-members")

    fit = fit_lira(load_shadow_bank(res / "shadow_scores"))
    print(f"LiRA fit: sd_in {fit['sd_in']:.4f}  sd_out {fit['sd_out']:.4f}")

    frozen = {}
    table = res / "attack_table.csv"
    if table.exists():
        for r in csv.DictReader(table.open()):
            if r["scenario"] == "rand" and r["attack"] == "lira_online" and r["n_shadow"] == str(N_SHADOW):
                frozen[r["run_id"]] = float(r["tpr_at_1pct_fpr"])
    else:
        print("WARNING: attack_table.csv not found, cannot check against the frozen numbers")

    long_rows, thr_rows, per_model = [], [], {}
    for name, run_id in MODELS:
        path = res / "scores" / f"{run_id}.npz"
        if not path.exists():
            raise SystemExit(f"missing target scores: {path}")
        sc = np.load(path)
        where = {int(i): k for k, i in enumerate(sc["train_ids"])}

        def take(ids):
            return sc["train_logit_conf"][np.fromiter((where[int(i)] for i in ids), np.int64, len(ids))]

        m_s, n_s = lira_online(take(mem), mem, fit), lira_online(take(non), non, fit)
        thr, tpr, fpr = threshold_at_1pct_fpr(m_s, n_s)
        m_caught, n_caught = m_s >= thr, n_s >= thr
        if not np.isclose(m_caught.mean(), tpr):
            raise SystemExit(f"{name}: caught share {m_caught.mean():.5f} != ROC TPR {tpr:.5f}")
        check = ""
        if run_id in frozen:
            if abs(round(tpr, 5) - frozen[run_id]) > 1e-5:
                raise SystemExit(f"{name}: TPR {tpr:.5f} does not match frozen table {frozen[run_id]:.5f}")
            check = "matches frozen table"
        print(f"{name:10s} TPR@1%FPR {100*tpr:5.2f}%  caught {m_caught.sum():4d}/{len(mem)}  "
              f"false alarms {n_caught.sum():3d}/{len(non)}  threshold {thr:.4f}  {check}")
        thr_rows.append({"model": name, "run_id": run_id, "threshold": f"{thr:.6f}",
                         "caught_members": int(m_caught.sum()), "n_members": len(mem),
                         "tpr_at_1pct_fpr_pct": f"{100*tpr:.2f}",
                         "false_alarms": int(n_caught.sum()), "n_non_members": len(non),
                         "fpr_pct": f"{100*fpr:.2f}", "check": check or "not checked"})
        for ids, scores, caught, is_m in ((mem, m_s, m_caught, 1), (non, n_s, n_caught, 0)):
            for i, s, c in zip(ids, scores, caught):
                long_rows.append({"image_id": int(i), "is_member": is_m, "model": name,
                                  "lira_score": f"{s:.6f}", "caught": int(c)})
        per_model[name] = (m_s, m_caught)

    with (out / "demo_lira_scores_seed1.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "is_member", "model", "lira_score", "caught"])
        w.writeheader()
        w.writerows(long_rows)
    with (out / "demo_thresholds_seed1.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(thr_rows[0]))
        w.writeheader()
        w.writerows(thr_rows)

    # part 3: deleted images the attack catches on the original model
    picks = np.flatnonzero(per_model["Original"][1])
    names = [n for n, _ in MODELS]
    with (out / "demo_pick_images_seed1.csv").open("w", newline="") as fh:
        cols = ["image_id"] + [f"{n}_score" for n in names] + [f"{n}_caught" for n in names]
        w = csv.writer(fh)
        w.writerow(cols)
        for k in picks:
            w.writerow([int(mem[k])] + [f"{per_model[n][0][k]:.6f}" for n in names]
                       + [int(per_model[n][1][k]) for n in names])
    print(f"\n{len(picks)} deleted images are caught on the original model (pick list for part 3)")
    for n in names[1:]:
        still = int(per_model[n][1][picks].sum())
        print(f"  of those, {n:9s} still gives away {still:3d}")
    print(f"\nwrote {out}/demo_lira_scores_seed1.csv ({len(long_rows)} rows), "
          f"demo_thresholds_seed1.csv, demo_pick_images_seed1.csv")


if __name__ == "__main__":
    main()
