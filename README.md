# Can a Model Forget? Machine Unlearning and the Right to Be Forgotten

This is the code for our CMPS 364 final project (Project 8) at AUB, Fall 2026.

The idea behind the project: if someone asks for their data to be deleted, removing it from the dataset is not
enough, because a model trained on it can still "remember" it. Retraining the model from scratch without that data
fixes this, but it costs almost a full training run. So we tested whether cheaper unlearning methods can get close to
retraining.

We trained a ResNet-18 on PathMNIST (small colorectal tissue images, 9 classes) and then asked it to forget either:

- a random 5% of its training images, or
- all the training images of one class (mucus).

We compared four unlearning methods (fine-tuning, gradient ascent, random labels and SalUn) with retraining from
scratch. To check whether a model really forgot, we looked at its accuracy, at three membership inference attacks
(loss threshold, LiRA and RMIA) and at how much training each method needs.

## Team

| Name               | What they did                                                    |
| ------------------ | ---------------------------------------------------------------- |
| Aya Daou (A)       | Data splits, original and retrained models, live demo, this repo |
| Marco Bitar (B)    | Shared training loop, FT / GA / RL unlearning                    |
| Lin Noureddine (C) | Shadow models, membership inference attacks, evaluation          |
| Mateo Bitar (D)    | Logging and cost definitions, SalUn, trade-off analysis          |

## Our results

These are averages over 3 seeds. "LiRA" is the online LiRA true-positive rate at a 1% false-positive rate. Lower
means the attack finds fewer of the deleted images, and the retrained model is the target to reach.

| Model              | Random 5%: forget acc. (%) | Random 5%: LiRA (%) | Mucus: forget acc. (%)                 | Mucus: test acc. on other 8 classes (%) |
| ------------------ | -------------------------- | ------------------- | -------------------------------------- | --------------------------------------- |
| Original           | 100.00                     | 5.18                | 100.00                                 | 87.59                                   |
| Retrained (target) | 98.90                      | 1.02                | 0.00                                   | 90.01                                   |
| FT                 | 100.00                     | 4.91                | 91.62                                  | 87.02                                   |
| GA                 | 99.99                      | 5.00                | 0.54 (failed utility, diagnostic only) | 42.48                                   |
| RL                 | 99.42                      | 1.97                | 0.00                                   | 81.75                                   |
| SalUn              | 99.89                      | 1.68                | 0.00                                   | 85.07                                   |

None of the methods passed our success rule. On the random set, a method had to land within 2 standard deviations of
the retrained models on forget accuracy, LiRA and LiRA AUC. On the mucus set, it had to forget like the retrained
models while losing at most 2 points of accuracy on the other classes compared with the original. SalUn got closest on
the random set, and RL and SalUn forgot mucus completely but lost too much accuracy on the other classes. The full
tables are in our report.

## What's in this repo

```
Can-a-model-forget/
├── README.md
├── requirements.txt
├── splits/       the exact image IDs every experiment used (A)
├── attack_sets/  the frozen attack samples and shadow-model membership table (C)
├── src/          Python code: splits, model, training, unlearning (A, B, D), attacks and evaluation (C)
├── notebooks/    the Kaggle / Colab notebooks we actually ran (A, B, C, D)
├── analysis/     scripts that summarize the results and make the figures (D)
├── results/      our final result tables, frozen on 9 Dec 2026 (C)
├── docs/         the attack protocol and how-to notes for the evaluation (C)
└── demo/         the Streamlit app we showed at the poster session (A, C)
```

## Setup

We trained on one NVIDIA T4 GPU. The original and retrained models were trained on Kaggle (Python 3.13, PyTorch 2.11.0) and the unlearning runs on Google Colab (PyTorch 2.14.1, see Appendix C of our report). The demo uses Python 3.12 on a normal laptop without a GPU.

```bash
pip install -r requirements.txt
```

## Data

We don't upload the dataset here. The `medmnist` package downloads PathMNIST (about 200 MB) into `data/` by itself
the first time you run a script. PathMNIST comes from MedMNIST v2 (Yang et al., 2023) and is under a CC BY 4.0 license.

## Trained models

All our checkpoints together are about 2 GB, which is too big for GitHub, so they are on Google Drive:

>**[02_checkpoints on Google Drive](https://drive.google.com/drive/folders/1FUNg2f8aeR63Bbn73vN5AY037IUMNfFB)** (anyone with the link can view)

The file name tells you which model it is: `<stage>-<scenario>-<method>-s<seed>.pt`. For example,
`orig-all-none-s1.pt` is the original model with seed 1, and `unlearn-class-salun-s3.pt` is SalUn on the mucus set
with seed 3.

## How to reproduce our results

Run the Python scripts from inside `src/`.

### 1. Data splits

The exact splits we used are already in `splits/`. They only contain image IDs (positions in the official PathMNIST
train split), not the images themselves. Every experiment loads these same files.

If you want to check that our code gives the same splits (the seeds are fixed), run:

```bash
cd src
python make_splits.py --forget-class 4 --out ../splits_check
```

Then compare the `fingerprints` in `../splits_check/manifest.json` with the ones in `../splits/manifest.json`.
They should be:

| Set                  | Fingerprint        |
| -------------------- | ------------------ |
| Non-member pool      | `bfc44ad3afb9ea72` |
| Members              | `d99bd145cb26d149` |
| Random forget set    | `d6e24239765f3dc7` |
| Mucus forget set     | `445c53a5bbe4ef18` |
| Random tuning subset | `f51b1059aa8c6e70` |
| Mucus tuning subset  | `1dee351daad2b160` |

### 2. Original and retrained models

All original and retrained models use the same recipe: ResNet-18 with a 3×3 first convolution and no max-pooling,
SGD with momentum 0.9 and weight decay 5e-4, learning rate 0.1 with cosine decay, batch size 128, 30 epochs, mixed
precision and no augmentation. One model took us about 16 minutes on a T4.

```bash
cd src
# original models, trained on all 80,996 member images
python train_baseline.py --stage orig --seed 1 --splits ../splits --data-dir ../data --out ../runs
# retrained models, trained without the forget set (random and mucus)
python train_baseline.py --stage retrain --forget-set rand  --seed 1 --splits ../splits --data-dir ../data --out ../runs
python train_baseline.py --stage retrain --forget-set class --seed 1 --splits ../splits --data-dir ../data --out ../runs
# put all the training logs in one table
python merge_logs.py --runs ../runs --out ../logs
```

We ran seeds 1, 2 and 3 (change `--seed`). If a run gets interrupted (Kaggle sessions can time out), run the same
command again with `--resume` and it continues from the last saved checkpoint.

### 3. Unlearning with FT, GA and RL

Use [`notebooks/B_unlearning_ft_ga_rl.ipynb`](notebooks/B_unlearning_ft_ga_rl.ipynb)
on a Google Colab T4 GPU runtime. The notebook contains the training
implementation, correctness tests, hyperparameter tuning and final
multi-seed experiments.

The final configurations are:

| Scenario | Method | Learning rate | Max. epochs |
| -------- | ------ | ------------: | ----------: |
| Random   | FT     | 0.003         | 5           |
| Random   | GA     | 0.001         | 5           |
| Random   | RL     | 0.003         | 5           |
| Class    | FT     | 0.010         | 5           |
| Class    | GA     | 0.000025      | 10          |
| Class    | RL     | 0.013         | 10          |

All runs use SGD with momentum 0.9, zero weight decay,
batch size 128, and mixed precision.

Class GA is retained as a failed-utility diagnostic because
none of its four tuning configurations met the utility constraint.

The notebook loads the frozen splits from GitHub and the
original checkpoints from Google Drive, verifying their
SHA-256 hashes before training.

- Set `RUN_TUNING=True` to reproduce the 24 tuning configurations.
- Set `RUN_FINAL=True` to reproduce the 18 final runs across seeds 1–3
  using the locked historical selection.

The consolidated notebook preserves the original implementation
and naming conventions. Historical executed notebooks, checkpoints
and logs remain in the shared project archive. The consolidated
workflow has not been rerun end to end.

Final accuracy and membership inference results are obtained
through the common evaluation pipeline in Section 5.

### 4. Unlearning with SalUn

The SalUn implementation and correctness tests are available in
`src/salun/`. The executed seed-1 exploratory and tuning
notebooks are available in `notebooks/`.

Use the frozen dataset splits and the corresponding original
model checkpoint for each seed. The tuning notebook expects
the integrated archive named `PartD_H1_H3_Integrated_Nov25.zip`
and the original checkpoint archive `orig_s1.zip`.
For the seed-1 exploratory and tuning notebooks, download
`src/salun/D_SalUn_H1_H3_Integrated_Nov25.zip` and rename
the local copy to `PartD_H1_H3_Integrated_Nov25.zip`.
Keep the original archive name in this repository.

The final configurations are:

| Scenario          | Learning rate | Epochs | Mask ratio |
| ----------------- | ------------: | -----: | ---------: |
| Random forgetting |         0.001 |     10 |        50% |
| Class forgetting  |         0.013 |     10 |        50% |

Both configurations use SGD with momentum 0.9, batch size 128,
zero weight decay, and mixed precision. Each epoch consists
of an incorrect-label forget pass followed by a true-label
retain pass.

The final run manifest for seeds 1–3 is available in
`analysis/tradeoff_inputs/D_SalUn_H8_Run_Manifest.csv`.

The executed final multi-seed workflow is available in
`notebooks/D_SalUn_Final_MultiSeed_H8_SharedDrive.ipynb`.
It records the four seed-2/3 experiments and publication
of the six-run manifest. Reproducing the training requires
access to the frozen splits and corresponding original
checkpoints in the project archive.

Reported performance metrics are obtained using the common
evaluation pipeline rather than the tuning notebooks.

The supplementary reference-style SalUn evaluation results
and provenance are available in `results/supplementary/`.
These are separate from the frozen primary results.

The supplementary reference-style implementation package
is available at
`src/salun/SalUn_Original_Reference_Comparison.zip`.

For reproduction, use
`notebooks/SalUn_Original_Reference_Comparison_Colab_FIXED.ipynb`
rather than the earlier notebook inside the ZIP.

The corrected notebook includes the best-configuration
comparison and subsequent matched-learning-rate experiments.
Neither replaces the frozen primary results. The package
must be available in Colab's MyDrive as
`SalUn_Original_Reference_Comparison.zip`, and the original
checkpoints require authorized access.

### 5. Shadow models, attacks and evaluation

Every number in our tables comes from one evaluation pipeline, run on the same frozen attack samples in
`attack_sets/`. The members are the deleted (forget-set) images, and the non-members come from the 9,000-image pool
that no model was trained on. We never use the official test split as non-members, because it comes from a different
hospital. Members and non-members are balanced in number and class mix.

Put the checkpoints from Google Drive in `checkpoints/` (repo root). Then, from inside `src/`:

```bash
cd src
COMMON="--splits ../splits --attack-sets ../attack_sets --data-dir ../data"
R=../results_check

# 1. Loss-threshold gate on the original models
python gate.py --checkpoints ../checkpoints/orig-all-none-s*.pt $COMMON --out $R/gate.json

# 2. Accuracies, loss attack and score cache for every checkpoint (finished ones are skipped)
python evaluate.py --checkpoints ../checkpoints/*.pt $COMMON --results $R

# 3. The 8 shadow models (same recipe as the originals, each on a fixed half of the data)
for k in 1 2 3 4 5 6 7 8; do
  python train_shadow.py --k $k --epochs 30 $COMMON --out ../runs --results $R --baseline-table ../logs/baseline_table.csv
done

# 4. LiRA (online and offline) and RMIA on every evaluated model
python reference_attacks.py --n-shadow 8 --splits ../splits --attack-sets ../attack_sets --results $R

# 5. Mean ± SD over seeds, gaps to retrained, success and overshoot flags
python summarize.py --results $R --headline-attack lira_online --n-shadow 8
```

Then compare `results_check/summary_by_method.csv` with `results/summary_by_method_FROZEN_Dec9.csv`.

On a T4: about 1 minute per checkpoint for step 2, about 9 minutes per shadow model, and under a minute for steps 4
and 5. The shadow-model score files are also on Google Drive, so you can skip step 3 by copying them into
`results_check/shadow_scores/`. Which images train which shadow model is fixed in `attack_sets/` (every image is in
exactly 4 of the 8), so `make_shadow_membership.py` does not need to be run again.

- Tests: `python -m pytest -q tests` (from `src/`; the unit tests take about a minute and need no data).
- The notebooks that produced our numbers: `notebooks/01–03` (Kaggle, T4).
- The protocol, fixed on 26 Nov before any unlearning results existed: [`docs/attack_protocol.md`](docs/attack_protocol.md).
  More detail on each script: [`docs/attacks_and_evaluation.md`](docs/attacks_and_evaluation.md).

No attack code was taken from other repositories (see Credits).

### 6. Trade-off figures

From the repository root, install the analysis dependencies:

```bash
pip install pandas numpy matplotlib
```

Run the trade-off analysis:

```bash
python analysis/D_Tradeoff_Analysis.py \
    --master-table results/master_table_FROZEN_Dec9.csv \
    --cost-logs analysis/tradeoff_inputs \
    --output-dir D_analysis
```

The script joins 36 scenario evaluation rows with 33 unique
computational-cost records, producing 24 complete unlearning
trade-off records.

The archived reference outputs are available in
`analysis/reference_outputs/`.

Reproduction was verified on December 11, 2026, using the
frozen December 9 master table and original computational-cost
inputs. All four generated CSV files and both PNG figures
matched the archived outputs byte for byte.


Wall-clock timing is documented separately in
[`D_Week2_Same_GPU_Timing_Check.ipynb`](notebooks/D_Week2_Same_GPU_Timing_Check.ipynb)
and its corresponding
[CSV](analysis/tradeoff_inputs/D_Week2_Same_GPU_Timing_Check.csv).


## Final results

`results/` has the final tables we used in the report and on the poster. We froze them on 9 December 2026, so they
don't change after that. The freeze note (`results/RESULTS_FREEZE_NOTE_Dec9.md`) gives a SHA-256 checksum for each
file so you can check you have the right version. For example, `master_table_FROZEN_Dec9.csv` should give
`1a4375bb91e3f0bae835b27a1723023b563f2b1bc209f76362ea4c4b4087c74d`.

## Live demo

For the poster session we made a small Streamlit app. You pick a tissue image and see what the original, retrained,
FT, GA, RL and SalUn models (seed 1) predict, side by side. See [`demo/README.md`](demo/README.md) to run it.

## Credits

- PathMNIST from MedMNIST v2 (Yang et al., 2023), built from the NCT-CRC-HE-100K and CRC-VAL-HE-7K datasets
  (Kather et al., 2019).
- Our SalUn code is adapted from the official implementation,
  [OPTML-Group/Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency)
  (commit `a6e89fd17ff737c24c6aa16c9574469a234ffd91`).
- The loss-threshold, LiRA and RMIA attacks are our own implementation of the published methods (Yeom et al., 2018;
  Carlini et al., 2022; Zarifzadeh et al., 2024); no attack code was copied from other repositories.


## AI use

Generative AI tools were used in parts of this project, as
described in Appendix B of our report.

- Person D (Mateo): ChatGPT (OpenAI) was used to assist with
  the SalUn implementation and trade-off analysis code, technical troubleshooting,
  experimental result verification.
- Person C (Lin): Claude was used for code review,
  troubleshooting and drafting.
