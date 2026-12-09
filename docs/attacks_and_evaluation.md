# Attacks and evaluation

The code that turns a checkpoint into a reported number. `attack_protocol.md` explains what is measured and why; this file explains how to run it.

## Files

| File | What it does |
|---|---|
| `src/mia_core.py` | Shared tools: data loading, per-image scores, frozen attack samples, metrics with 95% intervals |
| `src/gate.py` | Loss-threshold attack on the original models (pass or fail) |
| `src/evaluate.py` | Evaluation of every checkpoint: accuracies, loss attack, forgotten-class prediction mix, score cache |
| `src/make_shadow_membership.py` | Draws the frozen table of which images train which shadow model |
| `src/train_shadow.py` | Trains a shadow model with the baseline recipe and saves its scores |
| `src/reference_attacks.py` | LiRA (online and offline) and RMIA on every evaluated model |
| `src/summarize.py` | Mean ± SD over seeds, gaps to retraining, success and overshoot flags |
| `src/tests/` | Unit tests and a full synthetic run |
| `notebooks/01–03` | The Kaggle runs that produced the frozen results (Nov 26, Dec 3, Dec 4) |

These scripts also use `models.py`, `split_io.py`, `train_baseline.py` (Aya), `data_loaders.py`, `checkpoint_manager.py` (Marco) and `experiment_log.py` (Mateo), all in `src/`.

Frozen inputs: `splits/` and `attack_sets/`. Both carry fingerprints and are never regenerated.

**Shadow models:** the membership table is drawn for 16 shadow models so that every image is in exactly 8 of them. Only the first 8 were trained and used; among those, every image is in exactly 4.

## How to run (from the repository root)

```bash
pip install -r requirements.txt

# 1. Gate on the original models
python src/gate.py --checkpoints checkpoints/orig-all-none-s1.pt checkpoints/orig-all-none-s2.pt checkpoints/orig-all-none-s3.pt

# 2. Evaluate every checkpoint (safe to re-run; finished rows are skipped)
python src/evaluate.py --checkpoints checkpoints/*.pt

# 3. Train the 8 shadow models (30 epochs)
for k in 1 2 3 4 5 6 7 8; do python src/train_shadow.py --k $k --epochs 30; done

# 4. LiRA and RMIA on everything evaluated so far
python src/reference_attacks.py --n-shadow 8

# 5. Summary tables
python src/summarize.py --headline-attack lira_online --n-shadow 8
```

Outputs go to `results/`: `gate.json`, `master_table.csv`, `attack_table.csv`, `summary_by_method.csv`, `gaps_per_seed.csv`, plus the `scores/` and `shadow_scores/` caches. Checkpoints and score caches are too large for the repository and are kept in the team Drive.

On a T4 GPU: gate 1–2 minutes, evaluation about 1 minute per checkpoint, each shadow model about 8–9 minutes, attacks and summary under a minute. `medmnist` downloads PathMNIST automatically; if that fails, pass `--npz path/to/pathmnist.npz`.

## Tests

```bash
python -m pytest -q src/tests/test_attacks_unit.py         # about 1 minute, no dataset needed
python -m pytest -q src/tests/test_pipeline_synthetic.py   # about 5 minutes on CPU, fake data
```

The unit tests check the metrics against known answers (two unit Gaussians one apart give AUC 0.760 and TPR 9.2% at 1% FPR), that scores match their definitions, that attack samples are balanced and disjoint, and that LiRA and RMIA detect members of a model trained on them while staying at chance on one that was not.

## Rules that keep the numbers trustworthy

- The official test split is never used as non-members (it comes from a different clinical center).
- `splits/` and `attack_sets/` are never changed; the scripts refuse to overwrite them.
- Every reported number comes from these scripts, not from training logs.
- Attack results are never used to choose hyperparameters; tuning uses validation accuracy only.
- Scores are computed in evaluation mode and float64, with no mixed precision.
