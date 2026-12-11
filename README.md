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

| Name | What they did |
|---|---|
| Aya Daou (A) | Data splits, original and retrained models, live demo, this repo |
| Marco Bitar (B) | Shared training loop, FT / GA / RL unlearning |
| Lin Nourredine (C) | Shadow models, membership inference attacks, evaluation |
| Mateo Bitar (D) | Logging and cost definitions, SalUn, trade-off analysis |

## Our results

These are averages over 3 seeds. "LiRA" is the online LiRA true-positive rate at a 1% false-positive rate. Lower
means the attack finds fewer of the deleted images, and the retrained model is the target to reach.

| Model | Random 5%: forget acc. (%) | Random 5%: LiRA (%) | Mucus: forget acc. (%) | Mucus: test acc. on other 8 classes (%) |
|---|---|---|---|---|
| Original | 100.00 | 5.18 | 100.00 | 87.59 |
| Retrained (target) | 98.90 | 1.02 | 0.00 | 90.01 |
| FT | 100.00 | 4.91 | 91.62 | 87.02 |
| GA | 99.99 | 5.00 | 0.54 (failed utility, diagnostic only) | 42.48 |
| RL | 99.42 | 1.97 | 0.00 | 81.75 |
| SalUn | 99.89 | 1.68 | 0.00 | 85.07 |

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
├── src/          Python code: splits, model, training, unlearning (A, B, D)
├── notebooks/    the Kaggle / Colab notebooks we actually ran (A, B, C, D)
├── analysis/     scripts that summarize the results and make the figures (C, D)
├── results/      our final result tables, frozen on 9 Dec 2026 (C)
└── demo/         the Streamlit app we showed at the poster session (A)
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

> **TODO:** Google Drive link to `02_checkpoints` ("Anyone with the link can view").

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

| Set | Fingerprint |
|---|---|
| Non-member pool | `bfc44ad3afb9ea72` |
| Members | `d99bd145cb26d149` |
| Random forget set | `d6e24239765f3dc7` |
| Mucus forget set | `445c53a5bbe4ef18` |
| Random tuning subset | `f51b1059aa8c6e70` |
| Mucus tuning subset | `1dee351daad2b160` |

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

> **TODO (Marco):** the commands or the notebook to run, and the final learning rates and epochs (report Table C1).

### 4. Unlearning with SalUn

The SalUn implementation and correctness tests are available in
`person_d/salun/`. The executed seed-1 exploratory and tuning
notebooks are available in `notebooks/`.

Use the frozen dataset splits and the corresponding original
model checkpoint for each seed. The tuning notebook expects
the integrated archive named `PartD_H1_H3_Integrated_Nov25.zip`
and the original checkpoint archive `orig_s1.zip`.

The final configurations are:

| Scenario | Learning rate | Epochs | Mask ratio |
|---|---:|---:|---:|
| Random forgetting | 0.001 | 10 | 50% |
| Class forgetting | 0.013 | 10 | 50% |

Both configurations use SGD with momentum 0.9, batch size 128,
zero weight decay, and mixed precision. Each epoch consists
of an incorrect-label forget pass followed by a true-label
retain pass.

The final run manifest for seeds 1–3 is available in
`person_d/logs/D_SalUn_H8_Run_Manifest.csv`.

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
`person_d/salun/SalUn_Original_Reference_Comparison.zip`.

For reproduction, use
`notebooks/SalUn_Original_Reference_Comparison_Colab_FIXED.ipynb`
rather than the earlier notebook inside the ZIP.

The corrected notebook includes the best-configuration
comparison and subsequent matched-learning-rate experiments.
Neither replaces the frozen primary results. The package
must be available in Colab's MyDrive as
`SalUn_Original_Reference_Comparison.zip`, and the original
checkpoints require authorized access.

### 5. Shadow models and attacks

> **TODO (Lin):** how to train the 8 shadow models and run the evaluation that makes the tables in `results/`, and
> whether any attack code came from somewhere else (then it needs a line in Credits).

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

Wall-clock timing is documented separately in the executed
same-GPU timing notebook and its corresponding CSV.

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
- The attacks follow LiRA (Carlini et al., 2022) and RMIA (Zarifzadeh et al., 2024).
