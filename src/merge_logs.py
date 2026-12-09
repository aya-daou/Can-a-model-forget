"""Merge per-run logs into one runs.csv / epochs.csv (and the baseline table).

    python merge_logs.py --runs runs --out logs
"""
import argparse
import csv
import json
from pathlib import Path

from experiment_log import EPOCH_COLUMNS, RUN_COLUMNS, append_csv

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="logs")
args = ap.parse_args()
out = Path(args.out)
for name, cols in (("runs.csv", RUN_COLUMNS), ("epochs.csv", EPOCH_COLUMNS)):
    target = out / name
    if target.exists():
        raise SystemExit(f"{target} exists; merge into an empty folder")
    seen = set()
    for f in sorted(Path(args.runs).glob(f"*/{name}")):
        for row in csv.DictReader(f.open()):
            key = (row["run_id"], row.get("epoch"))
            if key in seen:
                raise SystemExit(f"duplicate {key} in {f}")
            seen.add(key)
            append_csv(target, row, cols)

rows = [json.loads(p.read_text()) for p in sorted(Path(args.runs).glob("*/baseline_summary.json"))]
if rows:
    keys = ["run_id", "train_accuracy", "validation_accuracy", "test_accuracy",
            "generalization_gap_train_minus_val", "forget_accuracy",
            "validation_remaining_accuracy", "validation_forgotten_accuracy",
            "forward_examples", "backward_examples", "wall_seconds"]
    with (out / "baseline_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
print("merged into", out)
