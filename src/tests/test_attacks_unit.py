"""Unit tests for C's attack code. No dataset needed.

    python -m pytest -q tests/
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mia_core import (attack_metrics, make_attack_sets, reference_population,  # noqa: E402
                      score_examples)
from models import make_model  # noqa: E402
from reference_attacks import fit_lira, lira_offline, lira_online, rmia_online  # noqa: E402

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- metrics
def test_metrics_at_chance():
    a, b = RNG.normal(size=20000), RNG.normal(size=20000)
    m = attack_metrics(a, b, n_boot=20)
    assert abs(m["auc"] - 0.5) < 0.02
    assert m["tpr_at_1pct_fpr"] < 0.02            # chance is 1%
    assert m["auc_ci95"][0] < 0.5 < m["auc_ci95"][1] + 0.01


def test_metrics_known_separation():
    # Two unit Gaussians 1 apart: AUC = Phi(1/sqrt(2)) = 0.7602
    a, b = RNG.normal(1, 1, 50000), RNG.normal(0, 1, 50000)
    m = attack_metrics(a, b, n_boot=10)
    assert abs(m["auc"] - 0.7602) < 0.01
    # TPR at 1% FPR = 1 - Phi(z_0.99 - 1) = 1 - Phi(1.326) = 0.0924
    assert abs(m["tpr_at_1pct_fpr"] - 0.0924) < 0.01


def test_metrics_direction():
    a, b = RNG.normal(3, 1, 1000), RNG.normal(0, 1, 1000)
    assert attack_metrics(a, b, n_boot=5)["auc"] > 0.95
    assert attack_metrics(b, a, n_boot=5)["auc"] < 0.05


# ---------------------------------------------------------------- scores
def test_scores_match_definitions():
    torch.manual_seed(0)
    model = make_model()
    x = RNG.integers(0, 255, (16, 28, 28, 3), dtype=np.uint8)
    y = np.arange(16) % 9
    s = score_examples(model, x, y)
    with torch.no_grad():
        z = model.eval()(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255).double()
    p = torch.softmax(z, 1)[torch.arange(16), torch.from_numpy(y)].numpy()
    assert np.allclose(s["prob"], p)
    assert np.allclose(s["loss"], -np.log(p))
    assert np.allclose(s["logit_conf"], np.log(p / (1 - p)), atol=1e-6)
    assert (s["pred"] == z.argmax(1).numpy()).all()


def test_scoring_restores_train_mode():
    model = make_model().train()
    score_examples(model, RNG.integers(0, 255, (4, 28, 28, 3), dtype=np.uint8), np.zeros(4, int))
    assert model.training


# ---------------------------------------------------------------- attack sets
def _toy_splits(n=9000, forgotten=4):
    y = RNG.integers(0, 9, n)
    ids = RNG.permutation(n)
    pool = np.sort(ids[: n // 10])
    members = np.sort(ids[n // 10:])
    rand_forget = np.sort(RNG.choice(members, len(members) // 20, replace=False))
    class_forget = members[y[members] == forgotten]
    mk = lambda f: {"forget": f, "retain": np.setdiff1d(members, f), "non_member": pool}
    return y, {"rand": mk(rand_forget), "class": mk(class_forget)}


def test_attack_sets_balanced_and_disjoint():
    y, sp = _toy_splits()
    sets = {s: make_attack_sets(sp[s], y, s, 4) for s in ("rand", "class")}
    r, c = sets["rand"], sets["class"]
    assert len(r["members"]) == len(sp["rand"]["forget"])
    assert (np.bincount(y[r["members"]], minlength=9) == np.bincount(y[r["non_members"]], minlength=9)).all()
    assert (y[c["members"]] == 4).all() and (y[c["non_members"]] == 4).all()
    assert len(c["non_members"]) == int((y[sp["rand"]["non_member"]] == 4).sum())
    for s in sets.values():
        assert not np.intersect1d(s["members"], s["non_members"]).size
        assert np.isin(s["non_members"], sp["rand"]["non_member"]).all()
    z = reference_population(sp["rand"], sets)
    used = np.concatenate([s[k] for s in sets.values() for k in ("members", "non_members")])
    assert not np.intersect1d(z, used).size and np.isin(z, sp["rand"]["non_member"]).all()


def test_attack_sets_are_reproducible():
    y, sp = _toy_splits()
    a = make_attack_sets(sp["rand"], y, "rand", 4)
    b = make_attack_sets(sp["rand"], y, "rand", 4)
    assert a["fingerprints"] == b["fingerprints"]


# ---------------------------------------------------------------- LiRA and RMIA
def _toy_bank(n=6000, k=8, gap=2.0, sd=0.5):
    """Each image has an 'out' mean; training on it raises its score by `gap`."""
    mu_out = RNG.normal(0, 2, n)
    inside = np.zeros((n, k), bool)
    for i in range(n):
        inside[i, RNG.permutation(k)[: k // 2]] = True
    s = mu_out[:, None] + gap * inside + RNG.normal(0, sd, (n, k))
    prob = 1 / (1 + np.exp(-s))
    return {"logit_conf": s, "prob": prob, "inside": inside}, mu_out


def test_lira_fit_recovers_truth():
    bank, mu_out = _toy_bank()
    fit = fit_lira(bank)
    assert abs(fit["sd_in"] - 0.5) < 0.02 and abs(fit["sd_out"] - 0.5) < 0.02
    assert abs(np.mean(fit["mu_in"] - fit["mu_out"]) - 2.0) < 0.03


def test_attacks_detect_members_and_stay_at_chance_otherwise():
    bank, mu_out = _toy_bank(gap=1.0)
    fit = fit_lira(bank)
    pr_all = bank["prob"].mean(1)
    n = len(mu_out)
    mem, non, z = np.arange(0, 2000), np.arange(2000, 4000), np.arange(4000, n)
    noise = lambda m: RNG.normal(0, 0.5, len(m))
    # target model that trained on `mem` only
    s_mem, s_non, s_z = mu_out[mem] + 1.0 + noise(mem), mu_out[non] + noise(non), mu_out[z] + noise(z)
    # a 'retrained' target that never saw `mem`: members look like non-members
    s_mem0 = mu_out[mem] + noise(mem)
    sig = lambda s: 1 / (1 + np.exp(-s))
    for f in (lira_online, lira_offline):
        assert attack_metrics(f(s_mem, mem, fit), f(s_non, non, fit), n_boot=5)["auc"] > 0.85
        assert abs(attack_metrics(f(s_mem0, mem, fit), f(s_non, non, fit), n_boot=5)["auc"] - 0.5) < 0.04
    r = lambda s, ids: rmia_online(sig(s), ids, sig(s_z), z, pr_all)
    assert attack_metrics(r(s_mem, mem), r(s_non, non), n_boot=5)["auc"] > 0.85
    assert abs(attack_metrics(r(s_mem0, mem), r(s_non, non), n_boot=5)["auc"] - 0.5) < 0.04
    # LiRA should clearly beat a single global threshold on the raw score
    assert (attack_metrics(lira_online(s_mem, mem, fit), lira_online(s_non, non, fit), n_boot=5)["auc"]
            > attack_metrics(s_mem, s_non, n_boot=5)["auc"] + 0.1)


def test_rmia_score_is_quantile():
    pr = np.ones(10)
    x = rmia_online(np.array([0.5]), np.array([0]), np.linspace(0.05, 0.95, 9), np.arange(1, 10), pr)
    assert x[0] == pytest.approx(5 / 9)


# ---------------------------------------------------------------- shadow membership
def test_shadow_membership_design(tmp_path):
    import json
    import subprocess
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "manifest.json").write_text(json.dumps({"counts": {"official": {"train": 5000}}}))
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "make_shadow_membership.py"), "--splits",
                    str(tmp_path / "splits"), "--out", str(tmp_path / "as")], check=True,
                   capture_output=True)
    inside = np.load(tmp_path / "as" / "shadow_membership.npz")["inside"]
    assert inside.shape == (5000, 16)
    assert (inside.sum(1) == 8).all() and (inside[:, :8].sum(1) == 4).all() and (inside[:, 8:].sum(1) == 4).all()
    assert abs(inside.mean() - 0.5) < 1e-9
