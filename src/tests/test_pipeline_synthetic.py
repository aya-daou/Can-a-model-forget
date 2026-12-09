"""End-to-end smoke test of C's whole pipeline on a tiny synthetic dataset (CPU).

Runs, in order: gate.py -> evaluate.py -> make_shadow_membership.py ->
train_shadow.py (8 x 1 epoch) -> reference_attacks.py -> summarize.py,
and checks every output file exists and is well formed. Numbers are meaningless.

    python -m pytest -q tests/test_pipeline_synthetic.py
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(cwd, *args):
    r = subprocess.run([sys.executable, str(ROOT / args[0]), *args[1:]], cwd=cwd,
                       capture_output=True, text=True)
    assert r.returncode == 0, f"{args[0]} failed:\n{r.stdout}\n{r.stderr}"
    return r.stdout


def make_world(tmp: Path, n_per_class=120):
    rng = np.random.default_rng(0)

    def fake(n_per):
        y = np.repeat(np.arange(9), n_per)
        x = (rng.normal(0, 25, (len(y), 28, 28, 3)) + 20 * y[:, None, None, None] + 40).clip(0, 255)
        return x.astype(np.uint8), y[:, None]

    tr, va, te = fake(n_per_class), fake(30), fake(30)
    np.savez(tmp / "fake.npz", train_images=tr[0], train_labels=tr[1], val_images=va[0],
             val_labels=va[1], test_images=te[0], test_labels=te[1])
    y = tr[1].reshape(-1)
    n = len(y)
    pool = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), n_per_class // 4, replace=False)
                                   for c in range(9)]))
    members = np.setdiff1d(np.arange(n), pool)
    rand_f = np.sort(rng.choice(members, len(members) // 10, replace=False))
    class_f = members[y[members] == 4]
    sp = tmp / "splits"
    sp.mkdir()
    for name, f in (("rand", rand_f), ("class", class_f)):
        retain = np.setdiff1d(members, f)
        np.savez(sp / f"split_{name}.npz", forget=f, retain=retain, non_member=pool,
                 retain_tuning=np.sort(rng.choice(retain, min(5000, len(retain)), replace=False)))
    np.save(sp / "members.npy", members)
    (sp / "manifest.json").write_text(json.dumps({
        "forgotten_class": {"id": 4, "name": "mucus"},
        "counts": {"official": {"train": n}},
        "fingerprints": {"members": "test"}}))

    from checkpoint_manager import save_checkpoint
    from models import make_model
    ck = tmp / "checkpoints"
    ids = (["orig-all-none-s%d" % s for s in (1, 2, 3)]
           + ["retrain-%s-none-s%d" % (f, s) for f in ("rand", "class") for s in (1, 2, 3)]
           + ["unlearn-%s-rl-s%d" % (f, s) for f in ("rand", "class") for s in (1, 2)])
    for i, rid in enumerate(ids):
        torch.manual_seed(i)
        save_checkpoint(make_model(), rid, ck)
    return ids


def test_whole_pipeline(tmp_path):
    ids = make_world(tmp_path)
    common = ["--npz", "fake.npz", "--device", "cpu"]
    run(tmp_path, "gate.py", "--checkpoints", "checkpoints/orig-all-none-s1.pt", *common, "--n-boot", "10")
    gate = json.loads((tmp_path / "results" / "gate.json").read_text())
    assert set(gate["gate"]["checks"]) == {"auc_at_least_0.55", "auc_ci_above_0.5", "tpr1_ci_above_chance"}

    run(tmp_path, "evaluate.py", "--checkpoints", *[f"checkpoints/{r}.pt" for r in ids], *common,
        "--n-boot", "10")
    table = list(csv.DictReader((tmp_path / "results" / "master_table.csv").open()))
    assert len(table) == 3 * 2 + 6 + 4                  # originals get both scenarios
    cls = [r for r in table if r["scenario"] == "class"]
    assert all(r["test_remaining_accuracy"] != "" and len(json.loads(r["forgotten_prediction_mix"])) == 9
               for r in cls)
    # re-running must not duplicate rows
    run(tmp_path, "evaluate.py", "--checkpoints", "checkpoints/orig-all-none-s1.pt", *common)
    assert len(list(csv.DictReader((tmp_path / "results" / "master_table.csv").open()))) == len(table)

    run(tmp_path, "make_shadow_membership.py")
    for k in range(1, 9):
        run(tmp_path, "train_shadow.py", "--k", str(k), "--epochs", "1", "--npz", "fake.npz",
            "--platform", "test")
    run(tmp_path, "reference_attacks.py", "--n-shadow", "8", "--n-boot", "10")
    at = list(csv.DictReader((tmp_path / "results" / "attack_table.csv").open()))
    assert {r["attack"] for r in at} == {"lira_online", "lira_offline", "rmia_online"}
    assert len(at) == 3 * len(table)

    run(tmp_path, "summarize.py")
    summ = list(csv.DictReader((tmp_path / "results" / "summary_by_method.csv").open()))
    unl = [r for r in summ if r["stage"] == "unlearn"]
    assert len(unl) == 2 and all(r["success"] in ("True", "False") for r in unl)
    assert all(r["headline_attack"] == "lira_online" for r in unl)
    assert (tmp_path / "results" / "gaps_per_seed.csv").exists()
