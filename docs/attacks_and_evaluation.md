# Attacks and evaluation: how to reproduce

The code that turns a checkpoint into a reported number. [`attack_protocol.md`](attack_protocol.md) explains what is
measured and why (fixed on 26 Nov, before any unlearning results existed); this file explains how to reproduce it.

## Files

| File                            | What it does                                                                                         |
| ------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `src/mia_core.py`               | Shared tools: data loading, per-image scores, frozen attack samples, metrics with 95% intervals      |
| `src/gate.py`                   | Loss-threshold attack on the original models (pass or fail)                                          |
| `src/evaluate.py`               | Evaluation of every checkpoint: accuracies, loss attack, forgotten-class prediction mix, score cache |
| `src/make_shadow_membership.py` | Draws the frozen table of which images train which shadow model (already done; see below)            |
| `src/train_shadow.py`           | Trains a shadow model with the baseline recipe and saves its scores                                  |
| `src/reference_attacks.py`      | LiRA (online and offline) and RMIA on every evaluated model                                          |
| `src/summarize.py`              | Mean ± SD over seeds, gaps to retraining, success and overshoot flags                                |
| `src/tests/`                    | Unit tests and a full synthetic run                                                                  |
| `notebooks/01–03`               | The Kaggle runs that produced the frozen results (Nov 26, Dec 3, Dec 4)                              |

These scripts also use `models.py`, `split_io.py`, `train_baseline.py` (Aya), `data_loaders.py`,
`checkpoint_manager.py` (Marco) and `experiment_log.py` (Mateo), all in `src/`.

Frozen inputs: `splits/` and `attack_sets/`. Both carry fingerprints and are never regenerated. The shadow-model
membership table is drawn for 16 shadow models so that every image is in exactly 8 of them; only the first 8 were
trained and used, and among those every image is in exactly 4.

All commands below are run from inside `src/`, like the rest of the main README.

## Option A: quick check, no GPU (about 1 minute)

Recomputes the attack and summary tables from the saved per-image scores, without any checkpoints.

1. Download the results folder of our final evaluation run (`C_results_dec4/results`) from the team Google Drive (see
   "Trained models" in the main README) and copy it to `results_check/` at the repo root. It contains
   `master_table.csv`, `scores/` (one file per model) and `shadow_scores/` (one file per shadow model).
2. Delete the two tables you are about to recompute, then rerun the attacks and the summary:

```bash
cd src
rm ../results_check/attack_table.csv ../results_check/summary_by_method.csv
python reference_attacks.py --n-shadow 8 --splits ../splits --attack-sets ../attack_sets --results ../results_check
python summarize.py --results ../results_check --headline-attack lira_online --n-shadow 8
```

The first line printed should be
`LiRA fit with 8 shadows: sd_in 1.470  sd_out 1.808  mean(mu_in - mu_out) 0.830`. Then check the result against the
frozen tables (see "Checking your numbers" below).

## Option B: full pipeline from checkpoints (T4 GPU)

Put the checkpoints from Google Drive in `checkpoints/` at the repo root. `medmnist` downloads PathMNIST into `data/`
the first time.

```bash
cd src
COMMON="--splits ../splits --attack-sets ../attack_sets --data-dir ../data"
R=../results_check

# 1. Loss-threshold gate on the original models (about 2 minutes)
python gate.py --checkpoints ../checkpoints/orig-all-none-s*.pt $COMMON --out $R/gate.json

# 2. Accuracies, loss attack and score cache for every checkpoint (about 1 minute each; finished ones are skipped)
python evaluate.py --checkpoints ../checkpoints/*.pt $COMMON --results $R

# 3. The 8 shadow models (about 9 minutes each); skip this by copying shadow_scores/ from Drive into $R
for k in 1 2 3 4 5 6 7 8; do
  python train_shadow.py --k $k --epochs 30 $COMMON --out ../runs --results $R --baseline-table ../logs/baseline_table.csv
done

# 4. LiRA (online and offline) and RMIA on every evaluated model (under a minute)
python reference_attacks.py --n-shadow 8 --splits ../splits --attack-sets ../attack_sets --results $R

# 5. Mean ± SD over seeds, gaps to retrained, success and overshoot flags
python summarize.py --results $R --headline-attack lira_online --n-shadow 8
```

`make_shadow_membership.py` does not need to be run: its output is frozen in `attack_sets/`. Retraining shadow
models on a different GPU or library version will give slightly different scores, so with Option B expect small
differences in the third decimal rather than identical files.

## Checking your numbers

From the repo root:

```bash
python - <<'EOF'
import pandas as pd
new = pd.read_csv("results_check/attack_table.csv")
old = pd.read_csv("results/attack_table_FROZEN_Dec9.csv")
key = ["run_id", "scenario", "attack"]
m = old.merge(new, on=key, suffixes=("_frozen", "_new"))
for col in ["tpr_at_1pct_fpr", "auc"]:
    d = (m[f"{col}_frozen"] - m[f"{col}_new"]).abs().max()
    print(f"{col}: {len(m)} rows compared, largest difference {d:.2e}")
EOF
```

Headline values to look for (random set, online LiRA, TPR at 1% FPR, mean of 3 seeds): original 5.18%,
retrained 1.02%, FT 4.91%, GA 5.00%, RL 1.97%, SalUn 1.68%. `summary_by_method.csv` should show no method passing the
success rule. The frozen files and their SHA-256 hashes are listed in
[`results/RESULTS_FREEZE_NOTE_Dec9.md`](../results/RESULTS_FREEZE_NOTE_Dec9.md).

## Tests

```bash
cd src
python -m pytest -q tests/test_attacks_unit.py         # about 1 minute, no dataset needed
python -m pytest -q tests/test_pipeline_synthetic.py   # about 5 minutes on CPU, fake data
```

The unit tests check the metrics against known answers (two unit Gaussians one apart give AUC 0.760 and TPR 9.2% at
1% FPR), that scores match their definitions, that attack samples are balanced and disjoint, and that LiRA and RMIA
detect members of a model trained on them while staying at chance on one that was not.

## Rules that keep the numbers trustworthy

- The official test split is never used as non-members (it comes from a different clinical center).
- `splits/` and `attack_sets/` are never changed; the scripts refuse to overwrite them.
- Every reported number comes from these scripts, not from training logs.
- Attack results are never used to choose hyperparameters; tuning uses validation accuracy only.
- Scores are computed in evaluation mode and float64, with no mixed precision.
