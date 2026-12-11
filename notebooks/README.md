# Notebooks

These are the notebooks we actually ran on Kaggle and Colab. We kept their outputs so you can see the training logs
and results of each run. The real code is in `src/` and `analysis/`, and most notebooks just call it.

| Notebook                             | Who       | What it does                                                                                                                |
| ------------------------------------ | --------- | --------------------------------------------------------------------------------------------------------------------------- |
| `A_baselines.ipynb`                  | Aya (A)   | Runs `train_baseline.py` for the 3 original and 6 retrained models                                                          |
| `B_unlearning_ft_ga_rl.ipynb`        | Marco (B) | FT / GA / RL implementation, validation-only tuning and final multi-seed experiments                                        |
| TODO                                 | Mateo (D) | SalUn tuning and final runs, and original vs. adapted SalUn                                                                 |
| `01_gate_and_shadow_models.ipynb`    | Lin (C)   | Loss-threshold gate on the original models, LiRA check, and training of the 8 shadow models (Nov 26)                        |
| `02_evaluate_unlearned_models.ipynb` | Lin (C)   | Evaluation of the 24 unlearned models: accuracies, loss attack, LiRA, RMIA and per-method summary (Dec 3)                   |
| `03_evaluate_retrained_models.ipynb` | Lin (C)   | Evaluation of the 6 retrained models, LiRA validation (original vs retrained), and final summary with success flags (Dec 4) |
