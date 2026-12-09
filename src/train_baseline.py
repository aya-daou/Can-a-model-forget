"""Original and retrained-from-scratch baselines (Person A, H4 / H6).

    # seed-1 original (H4)
    python train_baseline.py --stage orig --seed 1 --platform kaggle
    # retrained models (H6): same recipe, trained on the retain set only
    python train_baseline.py --stage retrain --forget-set rand  --seed 1 --platform kaggle
    python train_baseline.py --stage retrain --forget-set class --seed 1 --platform kaggle

Recipe (identical for orig, retrain and - later - shadow models):
  ResNet-18 (models.make_model), SGD momentum 0.9, weight decay 5e-4,
  lr 0.1 with cosine decay to 0 over a FIXED number of epochs, batch 128,
  no augmentation, no early stopping, inputs in [0,1] with no normalization,
  mixed precision on GPU.

Outputs, one directory per run (no two processes ever write the same CSV):
  runs/<run_id>/runs.csv, epochs.csv     H2 schema (experiment_log.py)
  runs/<run_id>/checkpoints/<run_id>.pt   plain state_dict (checkpoint_manager)
  runs/<run_id>/baseline_summary.json     numbers for A's baseline table
  runs/<run_id>/resume.pt                 crash recovery (delete when done)
Merge all runs/*/ CSVs with merge_logs.py.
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
from models import make_model
from split_io import load_manifest, load_members, load_split_arrays


# ---------------------------------------------------------------- data
def load_pathmnist(data_dir: str, npz: str | None):
    """Return (imgs, labels) per split as numpy, the same arrays Marco's loader uses."""
    if npz:
        d = np.load(npz)
        return {s: (d[f"{s}_images"], d[f"{s}_labels"]) for s in ("train", "val", "test")}
    from medmnist import PathMNIST
    Path(data_dir).mkdir(parents=True, exist_ok=True)   # medmnist needs the folder to exist
    out = {}
    for s in ("train", "val", "test"):
        ds = PathMNIST(split=s, root=data_dir, download=True, size=28)
        out[s] = (ds.imgs, ds.labels)
    return out


def batches(x, y, batch_size, generator=None, shuffle=False):
    """Fast batching for tensors that already live on the GPU."""
    n = len(y)
    order = (torch.randperm(n, generator=generator, device="cpu").to(x.device)
             if shuffle else torch.arange(n, device=x.device))
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        yield x[idx], y[idx]


@torch.no_grad()
def accuracy(model, x, y, forgotten_class=None, batch_size=1024):
    """Percent accuracy: (all, eight remaining classes, forgotten class). Not counted as cost."""
    model.eval()
    correct = torch.zeros(3, device=y.device)
    total = torch.zeros(3, device=y.device)
    for xb, yb in batches(x, y, batch_size):
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            hit = model(xb).argmax(1).eq(yb)
        groups = [torch.ones_like(yb, dtype=torch.bool)]
        if forgotten_class is not None:
            groups += [yb.ne(forgotten_class), yb.eq(forgotten_class)]
        for i, g in enumerate(groups):
            correct[i] += (hit & g).sum()
            total[i] += g.sum()
    model.train()
    return tuple(float(100 * c / t) if t > 0 else None for c, t in zip(correct, total))


def fmt(v):
    return "" if v is None else round(v, 4)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["orig", "retrain"], required=True)
    ap.add_argument("--forget-set", choices=["rand", "class"], default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--platform", default="kaggle")
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    if args.stage == "orig":
        if args.forget_set:
            raise SystemExit("orig models train on all members: do not pass --forget-set")
        forget_set = "all"
    else:
        if not args.forget_set:
            raise SystemExit("retrain needs --forget-set rand|class")
        forget_set = args.forget_set
    run_id = make_run_id(args.stage, forget_set, "none", args.seed)

    # Seeds: the model seed changes initialisation and batch order only.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True   # faster; GPU runs are not bit-exact anyway

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no GPU. Fine for a smoke test, never for a reported run.")

    manifest = load_manifest(args.splits)
    forgotten_class = manifest["forgotten_class"]["id"]

    # Which training IDs?
    if args.stage == "orig":
        train_ids = load_members(args.splits)
        forget_ids = None
    else:
        s = load_split_arrays(args.splits, forget_set)
        train_ids, forget_ids = s["retain"], s["forget"]

    data = load_pathmnist(args.data_dir, args.npz)
    tr_imgs, tr_labels = data["train"]
    x_train, y_train = to_tensors(tr_imgs[train_ids], tr_labels[train_ids], device)
    x_val, y_val = to_tensors(*data["val"], device)
    x_test, y_test = to_tensors(*data["test"], device)
    x_forget = y_forget = None
    if forget_ids is not None:
        x_forget, y_forget = to_tensors(tr_imgs[forget_ids], tr_labels[forget_ids], device)
    if args.stage == "retrain" and forget_set == "class":
        assert int((y_train == forgotten_class).sum()) == 0, "forgotten class in retain set!"

    # Model / optimiser / schedule
    model = make_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    shuffle_gen = torch.Generator().manual_seed(args.seed)
    counter = PassCounter()

    run_dir = Path(args.out) / run_id
    write_templates(run_dir)
    resume_path = run_dir / "resume.pt"
    start_epoch, elapsed_before = 1, 0.0

    if args.resume and resume_path.exists():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
        shuffle_gen.set_state(st["shuffle_gen"])
        counter.steps, counter.forward_examples, counter.backward_examples = st["counter"]
        start_epoch, elapsed_before = st["epoch"] + 1, st["elapsed"]
        # drop epoch rows written after the resume point
        ep_path = run_dir / "epochs.csv"
        rows = list(csv.DictReader(ep_path.open()))
        keep = [r for r in rows if not (r["run_id"] == run_id and int(r["epoch"]) > st["epoch"])]
        with ep_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=EPOCH_COLUMNS); w.writeheader(); w.writerows(keep)
        print(f"Resumed {run_id} after epoch {st['epoch']}")
    else:
        for name in ("runs.csv", "epochs.csv"):
            if any(r["run_id"] == run_id for r in csv.DictReader((run_dir / name).open())):
                raise FileExistsError(f"{run_id} already logged in {run_dir}. Use --resume or a new --out.")

    def elapsed():
        if device.type == "cuda":
            torch.cuda.synchronize()
        return elapsed_before + time.perf_counter() - t0

    t0 = time.perf_counter()
    model.train()
    for epoch in range(start_epoch, args.epochs + 1):
        for xb, yb in batches(x_train, y_train, args.batch_size, shuffle_gen, shuffle=True):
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
                counter.step()      # a skipped (inf/nan) AMP step is not an update
        scheduler.step()

        # ---- per-epoch accuracy (excluded from cost)
        train_acc = accuracy(model, x_train, y_train)[0]
        cls = forgotten_class if forget_set == "class" else None
        val_all, val_rem, val_forg = accuracy(model, x_val, y_val, cls)
        forget_acc = accuracy(model, x_forget, y_forget)[0] if x_forget is not None else None
        append_csv(run_dir / "epochs.csv", {
            "run_id": run_id, "epoch": epoch,
            "forget_accuracy": fmt(forget_acc),
            "retain_accuracy": fmt(train_acc),          # = accuracy on this model's own training set
            "validation_accuracy": fmt(val_all),
            "validation_remaining_accuracy": fmt(val_rem),
            "validation_forgotten_accuracy": fmt(val_forg),
            "steps_cumulative": counter.steps,
            "forward_examples_cumulative": counter.forward_examples,
            "backward_examples_cumulative": counter.backward_examples,
            "wall_seconds_cumulative": round(elapsed(), 2),
        }, EPOCH_COLUMNS)
        print(f"[{run_id}] epoch {epoch}/{args.epochs}  train {train_acc:.2f}  val {val_all:.2f}"
              + (f"  forget {forget_acc:.2f}" if forget_acc is not None else ""), flush=True)

        if epoch % args.ckpt_every == 0 and epoch < args.epochs:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "shuffle_gen": shuffle_gen.get_state(),
                        "counter": (counter.steps, counter.forward_examples, counter.backward_examples),
                        "epoch": epoch, "elapsed": elapsed()}, resume_path)

    wall = elapsed()

    # ---- final numbers for the baseline table (C's script stays authoritative)
    cls = forgotten_class if forget_set == "class" else None
    train_acc = accuracy(model, x_train, y_train)[0]
    val_all, val_rem, val_forg = accuracy(model, x_val, y_val, cls)
    test_all, test_rem, test_forg = accuracy(model, x_test, y_test, cls)
    summary = {
        "run_id": run_id, "train_accuracy": train_acc, "validation_accuracy": val_all,
        "test_accuracy": test_all, "generalization_gap_train_minus_val": train_acc - val_all,
        "forget_accuracy": accuracy(model, x_forget, y_forget)[0] if x_forget is not None else None,
        "validation_remaining_accuracy": val_rem, "validation_forgotten_accuracy": val_forg,
        "test_remaining_accuracy": test_rem, "test_forgotten_accuracy": test_forg,
        "train_size": len(y_train), "forward_examples": counter.forward_examples,
        "backward_examples": counter.backward_examples, "steps": counter.steps,
        "wall_seconds": wall, "forgotten_class": forgotten_class,
    }
    (run_dir / "baseline_summary.json").write_text(json.dumps(summary, indent=2))

    ckpt = save_checkpoint(model, run_id, run_dir / "checkpoints")
    notes = "; ".join(filter(None, [
        f"splits members={manifest['fingerprints']['members']}",
        f"rand_forget={manifest['fingerprints']['rand_forget']}",
        f"class_forget={manifest['fingerprints']['class_forget']}",
        f"amp={device.type == 'cuda'}", f"torch={torch.__version__}",
        "recipe=SGD m0.9 wd%g cosine bs%d noaug" % (args.weight_decay, args.batch_size),
        args.notes]))
    append_csv(run_dir / "runs.csv", {
        "run_id": run_id, "stage": args.stage, "forget_set": forget_set, "method": "none",
        "seed": args.seed, "configuration_id": "baseline", "epochs": args.epochs,
        "optimizer": "SGD", "learning_rate": args.lr,
        "mask_fraction": "", "mask_selected": "", "mask_total": "",
        "steps": counter.steps, "forward_examples": counter.forward_examples,
        "backward_examples": counter.backward_examples, "wall_seconds": round(wall, 2),
        "gpu_type": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "platform": args.platform, "checkpoint_path": str(ckpt), "notes": notes,
    }, RUN_COLUMNS)
    if resume_path.exists():
        resume_path.unlink()
    print(f"DONE {run_id}: train {train_acc:.2f}  val {val_all:.2f}  test {test_all:.2f}  -> {ckpt}")


if __name__ == "__main__":
    main()
