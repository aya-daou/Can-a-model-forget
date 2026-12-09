"""Shared membership-inference tools.

Everything the attacks need, in one place:
  * load_pathmnist      the official arrays (same as the training code)
  * score_examples      per-example loss and LiRA's logit-scaled confidence
  * make_attack_sets    the FROZEN member / non-member samples for each scenario
  * attack_metrics      AUC, TPR at low FPR, best balanced accuracy, bootstrap CIs

Rules this file enforces (see ATTACK_PROTOCOL.md):
  * Non-members come ONLY from the non-member pool (official TRAIN split).
    The official test split comes from a different clinical center and is never
    used as non-members.
  * Members and non-members are balanced in number and per class.
  * Scoring is done in evaluation mode and in float64, never under autocast.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ATTACK_SEED = 20261126          # fixed: the attack samples never change
NUM_CLASSES = 9


# ------------------------------------------------------------------ data
def load_pathmnist(data_dir: str = "data", npz: str | None = None) -> dict:
    """Return {'train'|'val'|'test': (uint8 images NHWC, int64 labels)}."""
    if npz:
        d = np.load(npz)
        return {s: (d[f"{s}_images"], d[f"{s}_labels"].reshape(-1).astype(np.int64))
                for s in ("train", "val", "test")}
    from medmnist import PathMNIST
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    out = {}
    for s in ("train", "val", "test"):
        ds = PathMNIST(split=s, root=data_dir, download=True, size=28)
        out[s] = (ds.imgs, ds.labels.reshape(-1).astype(np.int64))
    return out


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    """Same preprocessing as A and B: uint8 HWC -> float CHW in [0, 1], no normalization."""
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div_(255.0)


# ------------------------------------------------------------------ scoring
@torch.no_grad()
def score_examples(model, imgs: np.ndarray, labels: np.ndarray, device="cpu",
                   batch_size: int = 1024) -> dict[str, np.ndarray]:
    """Per-example scores from one model.

    Returns float64 arrays:
      loss       cross-entropy of the true class
      logit_conf log(p_y / (1 - p_y)), computed stably as
                 z_y - logsumexp(z_j, j != y)   (the LiRA paper's stable form)
      prob       softmax probability of the true class (used by RMIA)
      pred       predicted class
      correct    1.0 if the prediction is right
    """
    was_training = model.training
    model.eval()
    model.to(device)
    losses, logit_confs, correct, probs, preds = [], [], [], [], []
    y_all = torch.from_numpy(np.asarray(labels).reshape(-1).astype(np.int64))
    try:
        for i in range(0, len(y_all), batch_size):
            x = to_tensor(imgs[i:i + batch_size]).to(device)
            y = y_all[i:i + batch_size].to(device)
            z = model(x).double()                        # float64, no autocast
            losses.append(F.cross_entropy(z, y, reduction="none").cpu())
            z_y = z.gather(1, y[:, None]).squeeze(1)
            others = z.scatter(1, y[:, None], float("-inf"))
            logit_confs.append((z_y - torch.logsumexp(others, dim=1)).cpu())
            pred = z.argmax(1)
            correct.append(pred.eq(y).double().cpu())
            preds.append(pred.cpu())
            probs.append(torch.softmax(z, dim=1).gather(1, y[:, None]).squeeze(1).cpu())
    finally:
        model.train(was_training)
    return {"loss": torch.cat(losses).numpy(),
            "logit_conf": torch.cat(logit_confs).numpy(),
            "prob": torch.cat(probs).numpy(),
            "pred": torch.cat(preds).numpy().astype(np.int64),
            "correct": torch.cat(correct).numpy()}


# ------------------------------------------------------------------ attack samples
def fingerprint(ids: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(ids, dtype=np.int64)).tobytes()).hexdigest()[:16]


def make_attack_sets(split: dict, train_labels: np.ndarray, scenario: str,
                     forgotten_class: int, seed: int = ATTACK_SEED) -> dict:
    """Frozen member / non-member train-split IDs for one scenario.

    rand : members = the whole random forget set; non-members = pool images
           sampled class by class to the same per-class counts.
    class: non-members = every pool image of the forgotten class; members =
           the same number of forget images, sampled at random.
    """
    rng = np.random.default_rng(seed)
    forget = np.sort(split["forget"])
    pool = np.sort(split["non_member"])
    y = train_labels

    if scenario == "rand":
        members = forget
        picks = []
        for c in range(NUM_CLASSES):
            need = int((y[members] == c).sum())
            pool_c = pool[y[pool] == c]
            if need > len(pool_c):
                raise ValueError(f"class {c}: need {need} non-members, pool has {len(pool_c)}")
            picks.append(rng.choice(pool_c, size=need, replace=False))
        non_members = np.sort(np.concatenate(picks))
    elif scenario == "class":
        non_members = pool[y[pool] == forgotten_class]
        if not (y[forget] == forgotten_class).all():
            raise ValueError("class forget set contains other classes")
        members = np.sort(rng.choice(forget, size=len(non_members), replace=False))
    else:
        raise ValueError("scenario must be 'rand' or 'class'")

    # Leakage and balance checks.
    assert len(np.intersect1d(members, non_members)) == 0, "member/non-member overlap"
    assert np.isin(non_members, pool).all(), "non-member outside the pool"
    assert np.isin(members, forget).all(), "member outside the forget set"
    assert len(members) == len(non_members), "unbalanced sets"
    assert (np.bincount(y[members], minlength=NUM_CLASSES)
            == np.bincount(y[non_members], minlength=NUM_CLASSES)).all(), "class mix differs"
    return {"members": members, "non_members": non_members,
            "fingerprints": {"members": fingerprint(members),
                             "non_members": fingerprint(non_members)}}


def reference_population(split_rand: dict, attack_sets: dict) -> np.ndarray:
    """Pool images used in NO attack set: RMIA's reference samples z.

    Keeping z disjoint from every member and non-member being scored means no
    image is ever compared against itself.
    """
    pool = np.sort(split_rand["non_member"])
    used = np.concatenate([s["non_members"] for s in attack_sets.values()]
                          + [s["members"] for s in attack_sets.values()])
    return np.setdiff1d(pool, used)


def save_attack_sets(sets_by_scenario: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for scen, s in sets_by_scenario.items():
        target = out / f"attack_{scen}.npz"
        if target.exists():
            old = np.load(target)
            if fingerprint(old["members"]) != s["fingerprints"]["members"] or \
               fingerprint(old["non_members"]) != s["fingerprints"]["non_members"]:
                raise FileExistsError(f"{target} exists with DIFFERENT samples; they are frozen")
            continue
        np.savez(target, members=s["members"], non_members=s["non_members"])
    (out / "attack_sets_manifest.json").write_text(json.dumps(
        {scen: {"n_members": int(len(s["members"])), "n_non_members": int(len(s["non_members"])),
                **s["fingerprints"]} for scen, s in sets_by_scenario.items()}, indent=2))


# ------------------------------------------------------------------ metrics
def _roc(member_scores: np.ndarray, non_member_scores: np.ndarray):
    """ROC where a HIGHER score means 'more likely a member'."""
    from sklearn.metrics import roc_curve
    y = np.r_[np.ones(len(member_scores)), np.zeros(len(non_member_scores))]
    s = np.r_[member_scores, non_member_scores]
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return fpr, tpr


def _summary(member_scores, non_member_scores) -> dict:
    fpr, tpr = _roc(member_scores, non_member_scores)
    auc = float(np.trapezoid(tpr, fpr))
    return {
        "auc": auc,
        "tpr_at_1pct_fpr": float(tpr[fpr <= 0.01].max()),
        "tpr_at_0.1pct_fpr": float(tpr[fpr <= 0.001].max()),
        "best_balanced_accuracy": float(((tpr + 1 - fpr) / 2).max()),
    }


def attack_metrics(member_scores: np.ndarray, non_member_scores: np.ndarray,
                   n_boot: int = 200, seed: int = 0) -> dict:
    """Headline numbers plus 95% bootstrap intervals (resampling examples)."""
    point = _summary(member_scores, non_member_scores)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        m = rng.choice(member_scores, len(member_scores), replace=True)
        n = rng.choice(non_member_scores, len(non_member_scores), replace=True)
        for k, v in _summary(m, n).items():
            boots[k].append(v)
    for k in list(point):
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        point[f"{k}_ci95"] = [float(lo), float(hi)]
    point["n_members"] = int(len(member_scores))
    point["n_non_members"] = int(len(non_member_scores))
    return point
