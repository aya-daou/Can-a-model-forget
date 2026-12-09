"""Shadow models for the LiRA-style and RMIA attacks.

    # 1. choose the epoch count (trial runs, kept out of the shadow bank)
    python train_shadow.py --k 1 --epochs 30 --trial
    python train_shadow.py --k 1 --epochs 54 --trial     # 54 = same number of steps as the originals
    #    -> pick the one whose train-minus-validation gap is closest to the
    #       original models' gap (printed at the end of each run)
    # 2. train the bank with the chosen count
    for k in 1 2 3 4 5 6 7 8; do python train_shadow.py --k $k --epochs <chosen>; done
    # optional extra (Plan v5): k = 9 ... 16, same command

Recipe = the baseline recipe exactly (train_baseline.py): same model, optimizer,
learning-rate schedule, batch size, no augmentation, no normalization, mixed
precision. Only the training set and the epoch count differ: shadow k trains on
the images marked inside[:, k-1] in attack_sets/shadow_membership.npz, which
draws from ALL 89,996 train images (members and the pool alike).

After training, the model scores every train image (float64, eval mode) and
saves results/shadow_scores/shadow-all-none-k<k>.npz. LiRA and RMIA only need
those scores; the checkpoint is kept for reproducibility.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from checkpoint_manager import save_checkpoint
from data_loaders import to_tensors
from experiment_log import (EPOCH_COLUMNS, RUN_COLUMNS, PassCounter, append_csv,
                            make_run_id, write_templates)
from mia_core import score_examples
from models import make_model
from split_io import load_manifest
from train_baseline import accuracy, batches, load_pathmnist

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True, help="shadow index, 1..16")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--trial", action="store_true", help="epoch-choice trial; not part of the bank")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--attack-sets", default="attack_sets")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--baseline-table", default="logs/baseline_table.csv",
                    help="the baseline run table, used to print the original models' gap")
    ap.add_argument("--platform", default="kaggle")
    args = ap.parse_args()

    run_id = make_run_id("shadow", "all", "none", args.k)
    inside = np.load(Path(args.attack_sets) / "shadow_membership.npz")["inside"]
    if not 1 <= args.k <= inside.shape[1]:
        raise SystemExit(f"--k must be 1..{inside.shape[1]}")
    train_ids = np.flatnonzero(inside[:, args.k - 1])

    seed = 1000 + args.k                      # shadow seeds never clash with model seeds 1-3
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no GPU. Fine for a smoke test, never for the shadow bank.")

    manifest = load_manifest(args.splits)
    data = load_pathmnist(args.data_dir, args.npz)
    imgs, labels = data["train"]
    labels = labels.reshape(-1)
    assert len(labels) == inside.shape[0], "membership table does not match the train split"
    x_tr, y_tr = to_tensors(imgs[train_ids], labels[train_ids], device)
    x_va, y_va = to_tensors(*data["val"], device)

    model = make_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    gen = torch.Generator().manual_seed(seed)
    counter = PassCounter()

    tag = f"trial-e{args.epochs}" if args.trial else "bank"
    run_dir = Path(args.out) / tag / run_id
    write_templates(run_dir)
    if any(r["run_id"] == run_id for r in csv.DictReader((run_dir / "runs.csv").open())):
        raise FileExistsError(f"{run_id} already finished in {run_dir}")

    t0 = time.perf_counter()
    model.train()
    for epoch in range(1, args.epochs + 1):
        for xb, yb in batches(x_tr, y_tr, args.batch_size, gen, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = criterion(model(xb), yb)
            counter.forward(len(yb))
            scaler.scale(loss).backward()
            counter.backward(len(yb))
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not scaler.is_enabled() or scaler.get_scale() >= before:
                counter.step()
        scheduler.step()
        tr_acc, va_acc = accuracy(model, x_tr, y_tr)[0], accuracy(model, x_va, y_va)[0]
        append_csv(run_dir / "epochs.csv", {
            "run_id": run_id, "epoch": epoch, "forget_accuracy": "",
            "retain_accuracy": round(tr_acc, 4), "validation_accuracy": round(va_acc, 4),
            "validation_remaining_accuracy": "", "validation_forgotten_accuracy": "",
            "steps_cumulative": counter.steps,
            "forward_examples_cumulative": counter.forward_examples,
            "backward_examples_cumulative": counter.backward_examples,
            "wall_seconds_cumulative": round(time.perf_counter() - t0, 2),
        }, EPOCH_COLUMNS)
        print(f"[{run_id} {tag}] epoch {epoch}/{args.epochs}  train {tr_acc:.2f}  val {va_acc:.2f}", flush=True)

    wall = time.perf_counter() - t0
    tr_acc, va_acc = accuracy(model, x_tr, y_tr)[0], accuracy(model, x_va, y_va)[0]
    gap = tr_acc - va_acc
    del x_tr, y_tr, x_va, y_va

    ckpt = save_checkpoint(model, run_id, run_dir / "checkpoints")
    append_csv(run_dir / "runs.csv", {
        "run_id": run_id, "stage": "shadow", "forget_set": "all", "method": "none",
        "seed": seed, "configuration_id": tag, "epochs": args.epochs, "optimizer": "SGD",
        "learning_rate": args.lr, "mask_fraction": "", "mask_selected": "", "mask_total": "",
        "steps": counter.steps, "forward_examples": counter.forward_examples,
        "backward_examples": counter.backward_examples, "wall_seconds": round(wall, 2),
        "gpu_type": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "platform": args.platform, "checkpoint_path": str(ckpt),
        "notes": (f"shadow train size={len(train_ids)}; membership="
                  f"{json.loads((Path(args.attack_sets) / 'shadow_membership.json').read_text())['fingerprint']}; "
                  f"splits members={manifest['fingerprints']['members']}; recipe=A baseline; "
                  f"train-val gap={gap:.3f}"),
    }, RUN_COLUMNS)

    if not args.trial:
        scores = score_examples(model, imgs, labels, device)
        sdir = Path(args.results) / "shadow_scores"
        sdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sdir / f"{run_id}.npz", k=args.k,
                            logit_conf=scores["logit_conf"], prob=scores["prob"],
                            loss=scores["loss"], inside=inside[:, args.k - 1])

    ref = ""
    bt = Path(args.baseline_table)
    if bt.exists():
        gaps = [float(r["generalization_gap_train_minus_val"]) for r in csv.DictReader(bt.open())
                if r["run_id"].startswith("orig-")]
        if gaps:
            ref = f" | original models' gap: {np.mean(gaps):.3f}"
    print(f"DONE {run_id} ({tag}): train {tr_acc:.3f}  val {va_acc:.3f}  gap {gap:.3f}{ref}")


if __name__ == "__main__":
    main()
