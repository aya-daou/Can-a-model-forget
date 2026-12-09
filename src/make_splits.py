"""H1 - Frozen splits for Project 8 (Person A).

Creates, from the official PathMNIST TRAIN split only:
  * non-member pool   : stratified ~10% of train, never trained on by any model
  * members           : train minus pool  (what every ORIGINAL model trains on)
  * rand forget set   : 5% of members, uniformly at random
  * class forget set  : every member image of one class
  * retain sets       : members minus each forget set
  * retain_tuning     : fixed 5,000-image subsample of each retain set

All IDs are row positions in the official train split (0 .. 89,995),
which is exactly what Marco's data_loaders.SplitIDs expects.

Run once, check the printed report, then commit the `splits/` folder to the
shared Drive. After the freeze nobody re-runs this.

Usage (Colab / Kaggle):
    pip install medmnist
    python make_splits.py --forget-class 4 --out splits
or, if you already have the file:
    python make_splits.py --npz /path/to/pathmnist.npz --forget-class 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

CLASS_NAMES = {
    0: "adipose", 1: "background", 2: "debris", 3: "lymphocytes",
    4: "mucus", 5: "smooth muscle", 6: "normal colon mucosa",
    7: "cancer-associated stroma", 8: "colorectal adenocarcinoma epithelium",
}
NUM_CLASSES = 9

# Separate, fixed seeds for each random choice. A split seed is NOT a model seed:
# model seeds 1-3 vary training; these never change.
SEED_POOL = 20261124
SEED_RAND_FORGET = 20261125
SEED_TUNING = 20261126

POOL_FRACTION = 0.10
RAND_FORGET_FRACTION = 0.05
TUNING_SIZE = 5000


def load_labels(npz: str | None, data_dir: str) -> dict[str, np.ndarray]:
    """Return flat int64 label arrays for train / val / test."""
    if npz:
        d = np.load(npz)
        return {s: d[f"{s}_labels"].reshape(-1).astype(np.int64)
                for s in ("train", "val", "test")}
    from medmnist import PathMNIST  # same loader Marco uses
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    return {s: PathMNIST(split=s, root=data_dir, download=True, size=28)
            .labels.reshape(-1).astype(np.int64)
            for s in ("train", "val", "test")}


def stratified_pool(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Take round(fraction * n_c) images from every class c (proportional)."""
    rng = np.random.default_rng(seed)
    picks = []
    for c in range(NUM_CLASSES):
        ids_c = np.flatnonzero(labels == c)
        k = int(round(fraction * len(ids_c)))
        picks.append(rng.choice(ids_c, size=k, replace=False))
    return np.sort(np.concatenate(picks)).astype(np.int64)


def sha(ids: np.ndarray) -> str:
    """Short fingerprint so teammates can verify they hold the frozen files."""
    return hashlib.sha256(np.sort(ids).astype(np.int64).tobytes()).hexdigest()[:16]


def per_class(labels: np.ndarray, ids: np.ndarray) -> list[int]:
    return np.bincount(labels[ids], minlength=NUM_CLASSES).tolist()


def check_split(name: str, s: dict, n_train: int, labels: np.ndarray) -> None:
    """Same rules as SplitIDs.validate + coverage check in build_loaders, plus a few more."""
    for k in ("forget", "retain", "non_member", "retain_tuning"):
        a = s[k]
        assert a.ndim == 1 and np.issubdtype(a.dtype, np.integer), f"{name}.{k} not 1D int"
        assert len(a) > 0, f"{name}.{k} empty"
        assert len(np.unique(a)) == len(a), f"{name}.{k} has duplicates"
        assert a.min() >= 0 and a.max() < n_train, f"{name}.{k} out of range"
    f, r, p, t = (set(s[k].tolist()) for k in ("forget", "retain", "non_member", "retain_tuning"))
    assert not (f & r), f"{name}: forget/retain overlap"
    assert not (f & p), f"{name}: forget/pool overlap  <- would be leakage"
    assert not (r & p), f"{name}: retain/pool overlap  <- would be leakage"
    assert t <= r, f"{name}: tuning subset not inside retain"
    assert len(t) == min(TUNING_SIZE, len(r)), f"{name}: tuning size wrong"
    assert f | r | p == set(range(n_train)), f"{name}: does not cover all train IDs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None, help="path to pathmnist.npz (optional)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--forget-class", type=int, required=True, choices=range(NUM_CLASSES))
    ap.add_argument("--out", default="splits")
    args = ap.parse_args()

    labels_all = load_labels(args.npz, args.data_dir)
    y = labels_all["train"]
    n_train = len(y)
    all_ids = np.arange(n_train, dtype=np.int64)

    # 1. Non-member pool (shared by both forget-set scenarios and by the attack).
    pool = stratified_pool(y, POOL_FRACTION, SEED_POOL)
    members = np.setdiff1d(all_ids, pool)          # sorted; original models train on these

    # 2. Random forget set: 5% of members, uniform.
    rng = np.random.default_rng(SEED_RAND_FORGET)
    k_rand = int(round(RAND_FORGET_FRACTION * len(members)))
    rand_forget = np.sort(rng.choice(members, size=k_rand, replace=False))

    # 3. Class forget set: every MEMBER of the chosen class (pool images of that
    #    class stay in the pool, as same-class non-members for the attack).
    c = args.forget_class
    class_forget = members[y[members] == c]

    # 4. Retain sets and the fixed 5k tuning subsample of each.
    rng_t = np.random.default_rng(SEED_TUNING)
    splits = {}
    for name, forget in (("rand", rand_forget), ("class", class_forget)):
        retain = np.setdiff1d(members, forget)
        tuning = np.sort(rng_t.choice(retain, size=min(TUNING_SIZE, len(retain)), replace=False))
        splits[name] = {"forget": forget, "retain": retain,
                        "non_member": pool, "retain_tuning": tuning}
        check_split(name, splits[name], n_train, y)

    # Extra checks the plan asks for.
    assert np.array_equal(np.union1d(rand_forget, splits["rand"]["retain"]), members)
    assert np.array_equal(np.union1d(class_forget, splits["class"]["retain"]), members)
    assert (y[splits["class"]["retain"]] != c).all(), "forgotten class leaked into retain"
    pool_c = int((y[pool] == c).sum())
    assert pool_c >= 500, f"only {pool_c} pool images of class {c}: too few for the attack"

    # 5. Save.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, s in splits.items():
        target = out / f"split_{name}.npz"
        if target.exists():
            raise FileExistsError(f"{target} exists: splits are frozen, do not overwrite")
        np.savez(target, **s)
    np.save(out / "members.npy", members)

    try:
        import medmnist
        mm_version = medmnist.__version__
    except Exception:
        mm_version = "unknown"

    manifest = {
        "created": str(date.today()),
        "dataset": "PathMNIST (MedMNIST v2), 28x28, 9 classes",
        "license": "CC BY 4.0",
        "medmnist_package_version": mm_version,
        "source_note": ("train/val from NCT-CRC-HE-100K; test from CRC-VAL-HE-7K "
                        "(different clinical center) -> test is NEVER used as non-members"),
        "id_meaning": "row index in the official PathMNIST train split",
        "class_names": CLASS_NAMES,
        "preprocessing": ("uint8 HWC -> float CHW / 255 (range [0,1]); no mean/std "
                          "normalization; no augmentation. Pass mean=None, std=None to build_loaders."),
        "seeds": {"pool": SEED_POOL, "rand_forget": SEED_RAND_FORGET, "tuning": SEED_TUNING},
        "forgotten_class": {"id": c, "name": CLASS_NAMES[c]},
        "counts": {
            "official": {s: int(len(v)) for s, v in labels_all.items()},
            "official_per_class": {s: per_class(v, np.arange(len(v))) for s, v in labels_all.items()},
            "pool": len(pool), "pool_per_class": per_class(y, pool),
            "members": len(members), "members_per_class": per_class(y, members),
            "rand_forget": len(rand_forget), "rand_forget_per_class": per_class(y, rand_forget),
            "class_forget": len(class_forget),
            "rand_retain": len(splits["rand"]["retain"]),
            "class_retain": len(splits["class"]["retain"]),
            "retain_tuning": TUNING_SIZE,
        },
        "fingerprints": {"pool": sha(pool), "members": sha(members),
                         "rand_forget": sha(rand_forget), "class_forget": sha(class_forget),
                         "rand_tuning": sha(splits["rand"]["retain_tuning"]),
                         "class_tuning": sha(splits["class"]["retain_tuning"])},
        "files": {"split_rand.npz": "forget, retain, non_member, retain_tuning",
                  "split_class.npz": "forget, retain, non_member, retain_tuning",
                  "members.npy": "train minus pool (original-model training set)"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 6. Human-readable report.
    print(f"Train {n_train} | pool {len(pool)} | members {len(members)}")
    print(f"rand forget {len(rand_forget)} | class {c} ({CLASS_NAMES[c]}) forget {len(class_forget)}")
    print(f"pool images of forgotten class: {pool_c}")
    print("pool per class   :", per_class(y, pool))
    print("members per class:", per_class(y, members))
    print("All checks passed. Fingerprints:", manifest["fingerprints"])


if __name__ == "__main__":
    main()
