"""Gate check: does the loss-threshold attack clearly beat chance on the original model?

    python gate.py --checkpoints checkpoints/orig-all-none-s1.pt [more .pt ...]
    python gate.py --npz pathmnist.npz --checkpoints checkpoints/orig-all-none-s*.pt

Members = forget samples (the original model trained on them).
Non-members = the pool, balanced per class. Score = -loss (lower loss -> member).

PASS rule (fixed in ATTACK_PROTOCOL.md, decided before looking at results),
checked on the RANDOM forget set for seed 1:
  * AUC >= 0.55, and the lower end of its 95% interval is above 0.50
  * TPR at 1% FPR: lower end of its 95% interval is above 1% (chance level)
The class forget set is reported for information only.

Writes results/gate.json and the frozen attack samples to attack_sets/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from checkpoint_manager import load_checkpoint
from mia_core import (attack_metrics, load_pathmnist, make_attack_sets,
                      save_attack_sets, score_examples)
from models import make_model
from split_io import load_manifest, load_split_arrays


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--attack-sets", default="attack_sets")
    ap.add_argument("--out", default="results/gate.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()

    manifest = load_manifest(args.splits)
    c = manifest["forgotten_class"]["id"]
    data = load_pathmnist(args.data_dir, args.npz)
    imgs, y = data["train"]
    assert len(y) == manifest["counts"]["official"]["train"], "wrong train split"

    sets = {s: make_attack_sets(load_split_arrays(args.splits, s), y, s, c)
            for s in ("rand", "class")}
    save_attack_sets(sets, args.attack_sets)

    results = {"forgotten_class": c, "attack": "loss-threshold (score = -loss)",
               "attack_sets": {s: v["fingerprints"] for s, v in sets.items()}, "models": {}}
    for ckpt in args.checkpoints:
        run_id = Path(ckpt).stem
        model = load_checkpoint(make_model(), ckpt, device=args.device)
        res = {}
        for scen, s in sets.items():
            m = score_examples(model, imgs[s["members"]], y[s["members"]], args.device)
            n = score_examples(model, imgs[s["non_members"]], y[s["non_members"]], args.device)
            met = attack_metrics(-m["loss"], -n["loss"], n_boot=args.n_boot)
            met.update({
                "member_accuracy": 100 * m["correct"].mean(),
                "non_member_accuracy": 100 * n["correct"].mean(),
                "member_mean_loss": float(m["loss"].mean()),
                "non_member_mean_loss": float(n["loss"].mean()),
                "member_median_loss": float(np.median(m["loss"])),
                "non_member_median_loss": float(np.median(n["loss"])),
            })
            res[scen] = met
            print(f"{run_id:18s} {scen:5s}  AUC {met['auc']:.3f} "
                  f"[{met['auc_ci95'][0]:.3f}, {met['auc_ci95'][1]:.3f}]  "
                  f"TPR@1%FPR {100*met['tpr_at_1pct_fpr']:.2f}% "
                  f"[{100*met['tpr_at_1pct_fpr_ci95'][0]:.2f}, {100*met['tpr_at_1pct_fpr_ci95'][1]:.2f}]  "
                  f"TPR@0.1%FPR {100*met['tpr_at_0.1pct_fpr']:.2f}%  "
                  f"acc mem/non {met['member_accuracy']:.2f}/{met['non_member_accuracy']:.2f}", flush=True)
        results["models"][run_id] = res

    gate_model = "orig-all-none-s1" if "orig-all-none-s1" in results["models"] else next(iter(results["models"]))
    r = results["models"][gate_model]["rand"]
    checks = {
        "auc_at_least_0.55": r["auc"] >= 0.55,
        "auc_ci_above_0.5": r["auc_ci95"][0] > 0.5,
        "tpr1_ci_above_chance": r["tpr_at_1pct_fpr_ci95"][0] > 0.01,
    }
    results["gate"] = {"model": gate_model, "scenario": "rand", "checks": checks,
                       "passed": all(checks.values())}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("\nGATE", "PASSED" if all(checks.values()) else "FAILED", "on", gate_model, checks)


if __name__ == "__main__":
    main()
