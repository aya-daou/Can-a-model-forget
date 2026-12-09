"""Draw the shadow-model membership table ONCE, for all 16 shadow models.

    python make_shadow_membership.py --splits splits --out attack_sets

Every one of the 89,996 official train images (members AND the pool) is
in the training set of exactly 8 of the 16 shadow models, and of exactly 4 of
shadow models 1-8. So the first 8 are a complete, balanced design on their own,
and training 9-16 later needs no new code.

Output: attack_sets/shadow_membership.npz with
  inside  bool array [89996, 16]   inside[i, k-1] is True if image i trains shadow k
plus a fingerprint in attack_sets/shadow_membership.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SHADOW_SEED = 20261127
N_SHADOW = 16
BLOCK = 8          # shadows 1-8 and 9-16 are each balanced on their own


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="attack_sets")
    args = ap.parse_args()

    manifest = json.loads((Path(args.splits) / "manifest.json").read_text())
    n = manifest["counts"]["official"]["train"]
    rng = np.random.default_rng(SHADOW_SEED)

    inside = np.zeros((n, N_SHADOW), dtype=bool)
    for start in range(0, N_SHADOW, BLOCK):
        # each image picks BLOCK/2 of the BLOCK shadows in this block
        keys = rng.random((n, BLOCK))
        chosen = np.argsort(keys, axis=1)[:, : BLOCK // 2]
        rows = np.repeat(np.arange(n), BLOCK // 2)
        inside[rows, start + chosen.ravel()] = True

    assert (inside.sum(1) == N_SHADOW // 2).all()
    assert (inside[:, :BLOCK].sum(1) == BLOCK // 2).all()
    sizes = inside.sum(0)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "shadow_membership.npz"
    fp = hashlib.sha256(np.packbits(inside).tobytes()).hexdigest()[:16]
    if target.exists():
        old = np.load(target)["inside"]
        if hashlib.sha256(np.packbits(old).tobytes()).hexdigest()[:16] != fp:
            raise FileExistsError(f"{target} exists with a DIFFERENT table; it is frozen")
    else:
        np.savez_compressed(target, inside=inside)
    (out / "shadow_membership.json").write_text(json.dumps({
        "seed": SHADOW_SEED, "n_images": int(n), "n_shadow": N_SHADOW,
        "fingerprint": fp, "train_size_per_shadow": sizes.tolist(),
        "rule": "each image trains exactly 8 of 16 shadows, and exactly 4 of shadows 1-8",
        "run_ids": [f"shadow-all-none-k{k}" for k in range(1, N_SHADOW + 1)],
    }, indent=2))
    print("shadow training-set sizes:", sizes.tolist())
    print("fingerprint:", fp)


if __name__ == "__main__":
    main()
