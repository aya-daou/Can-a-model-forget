"""Load the frozen H1 splits. Use this instead of opening the .npz files by hand.

    from split_io import load_split_ids, load_manifest
    ids = load_split_ids("splits", "rand")          # -> data_loaders.SplitIDs
    loaders, ids = build_loaders(split_ids=ids, ...) # mean=None, std=None

    forgotten_class = load_manifest("splits")["forgotten_class"]["id"]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KEYS = ("forget", "retain", "non_member", "retain_tuning")


def load_split_arrays(split_dir: str | Path, forget_set: str) -> dict[str, np.ndarray]:
    if forget_set not in ("rand", "class"):
        raise ValueError("forget_set must be 'rand' or 'class'")
    with np.load(Path(split_dir) / f"split_{forget_set}.npz") as d:
        return {k: d[k].astype(np.int64) for k in KEYS}


def load_split_ids(split_dir: str | Path, forget_set: str):
    """Return Marco's SplitIDs object, already validated."""
    from data_loaders import SplitIDs
    arrays = load_split_arrays(split_dir, forget_set)
    ids = SplitIDs(**arrays)
    ids.validate(len(arrays["forget"]) + len(arrays["retain"]) + len(arrays["non_member"]))
    return ids


def load_members(split_dir: str | Path) -> np.ndarray:
    return np.load(Path(split_dir) / "members.npy").astype(np.int64)


def load_manifest(split_dir: str | Path) -> dict:
    return json.loads((Path(split_dir) / "manifest.json").read_text())
