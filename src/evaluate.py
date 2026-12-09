"""Evaluation script: produces every reported number.

    python evaluate.py --checkpoints checkpoints/*.pt
    python evaluate.py --npz pathmnist.npz --checkpoints checkpoints/unlearn-rand-rl-s1.pt

For each checkpoint it appends one row per forget-set scenario to
results/master_table.csv. Original models get a row for BOTH scenarios,
because both forget sets were inside their training data.

  accuracies  forget, retain (full set), validation, test; for the class
              scenario also the eight remaining classes and the forgotten class
  attack      loss-threshold attack on the frozen attack samples
  class mix   class scenario only: what the model predicts for forgotten images

Per-example scores are cached in results/scores/<run_id>.npz, so lira.py and
summarize.py never need the model again. Gaps to retrain and success flags come
from summarize.py, never by hand.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from checkpoint_manager import load_checkpoint
from experiment_log import validate_run_id
from mia_core import NUM_CLASSES, attack_metrics, load_pathmnist, score_examples
from models import make_model
from split_io import load_manifest, load_split_arrays

COLUMNS = [
    "run_id", "stage", "forget_set_trained", "scenario", "method", "seed",
    "forget_accuracy", "retain_accuracy", "validation_accuracy", "test_accuracy",
    "validation_remaining_accuracy", "validation_forgotten_accuracy",
    "test_remaining_accuracy", "test_forgotten_accuracy",
    "loss_tpr_at_1pct_fpr", "loss_tpr_at_1pct_fpr_ci_low", "loss_tpr_at_1pct_fpr_ci_high",
    "loss_auc", "loss_auc_ci_low", "loss_auc_ci_high", "loss_balanced_accuracy",
    "forgotten_prediction_mix", "splits_fingerprint", "attack_members_fingerprint",
]


def parse_run_id(run_id: str) -> dict:
    validate_run_id(run_id)
    stage, forget_set, method, seed = run_id.split("-")
    if stage == "shadow":
        raise ValueError("shadow models are scored by train_shadow.py, not evaluated here")
    return {"stage": stage, "forget_set": forget_set, "method": method, "seed": int(seed[1:])}


def pct(correct: np.ndarray, mask: np.ndarray | None = None):
    if mask is not None:
        correct = correct[mask]
    return round(100 * float(correct.mean()), 4) if len(correct) else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--attack-sets", default="attack_sets")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()

    manifest = load_manifest(args.splits)
    c = manifest["forgotten_class"]["id"]
    data = load_pathmnist(args.data_dir, args.npz)
    imgs, y = data["train"]
    vimgs, vy = data["val"]
    timgs, ty = data["test"]
    splits = {s: load_split_arrays(args.splits, s) for s in ("rand", "class")}
    attack = {s: dict(np.load(Path(args.attack_sets) / f"attack_{s}.npz")) for s in ("rand", "class")}
    att_fp = json.loads((Path(args.attack_sets) / "attack_sets_manifest.json").read_text())

    out = Path(args.results)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    table = out / "master_table.csv"
    done = {(r["run_id"], r["scenario"]) for r in csv.DictReader(table.open())} if table.exists() else set()

    for ckpt in args.checkpoints:
        run_id = Path(ckpt).stem
        info = parse_run_id(run_id)
        scenarios = ["rand", "class"] if info["forget_set"] == "all" else [info["forget_set"]]
        if all((run_id, s) in done for s in scenarios):
            print(f"skip {run_id}: already in {table}")
            continue
        model = load_checkpoint(make_model(), ckpt, device=args.device)

        # Score every train image the tables need (forget, retain and the whole
        # pool, which lira.py also needs), plus validation and test, once.
        needed = np.unique(np.concatenate(
            [splits[s]["forget"] for s in scenarios] + [splits[s]["retain"] for s in scenarios]
            + [splits["rand"]["non_member"]]))
        tr = score_examples(model, imgs[needed], y[needed], args.device)
        va = score_examples(model, vimgs, vy, args.device)
        te = score_examples(model, timgs, ty, args.device)
        np.savez_compressed(out / "scores" / f"{run_id}.npz", train_ids=needed,
                            **{f"train_{k}": v for k, v in tr.items()},
                            **{f"val_{k}": v for k, v in va.items()},
                            **{f"test_{k}": v for k, v in te.items()})
        where = {int(i): k for k, i in enumerate(needed)}

        def sub(ids, key):
            return tr[key][np.fromiter((where[int(i)] for i in ids), dtype=np.int64, count=len(ids))]

        for scen in scenarios:
            if (run_id, scen) in done:
                continue
            f_ids, r_ids = splits[scen]["forget"], splits[scen]["retain"]
            row = {k: "" for k in COLUMNS}
            row.update({"run_id": run_id, "stage": info["stage"],
                        "forget_set_trained": info["forget_set"], "scenario": scen,
                        "method": info["method"], "seed": info["seed"],
                        "forget_accuracy": pct(sub(f_ids, "correct")),
                        "retain_accuracy": pct(sub(r_ids, "correct")),
                        "validation_accuracy": pct(va["correct"]),
                        "test_accuracy": pct(te["correct"]),
                        "splits_fingerprint": manifest["fingerprints"]["members"],
                        "attack_members_fingerprint": att_fp[scen]["members"]})
            if scen == "class":
                mix = np.bincount(sub(f_ids, "pred"), minlength=NUM_CLASSES)
                row.update({
                    "validation_remaining_accuracy": pct(va["correct"], vy != c),
                    "validation_forgotten_accuracy": pct(va["correct"], vy == c),
                    "test_remaining_accuracy": pct(te["correct"], ty != c),
                    "test_forgotten_accuracy": pct(te["correct"], ty == c),
                    "forgotten_prediction_mix": json.dumps(
                        [round(100 * v / mix.sum(), 2) for v in mix.tolist()]),
                })
            m = attack_metrics(-sub(attack[scen]["members"], "loss"),
                               -sub(attack[scen]["non_members"], "loss"), n_boot=args.n_boot)
            row.update({
                "loss_tpr_at_1pct_fpr": round(m["tpr_at_1pct_fpr"], 5),
                "loss_tpr_at_1pct_fpr_ci_low": round(m["tpr_at_1pct_fpr_ci95"][0], 5),
                "loss_tpr_at_1pct_fpr_ci_high": round(m["tpr_at_1pct_fpr_ci95"][1], 5),
                "loss_auc": round(m["auc"], 5),
                "loss_auc_ci_low": round(m["auc_ci95"][0], 5),
                "loss_auc_ci_high": round(m["auc_ci95"][1], 5),
                "loss_balanced_accuracy": round(m["best_balanced_accuracy"], 5),
            })
            new = not table.exists()
            with table.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"{run_id:24s} {scen:5s} forget {row['forget_accuracy']}  retain {row['retain_accuracy']}  "
                  f"val {row['validation_accuracy']}  test {row['test_accuracy']}  "
                  f"loss TPR@1%FPR {row['loss_tpr_at_1pct_fpr']}  AUC {row['loss_auc']}", flush=True)


if __name__ == "__main__":
    main()
