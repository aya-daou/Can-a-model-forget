# Notebooks

These are the notebooks we actually ran on Kaggle and Colab. We kept their outputs so you can see the training logs
and results of each run. The real code is in `src/` and `analysis/`, and most notebooks just call it.

| Notebook                             | Who       | What it does                                                                                                                |
| ------------------------------------ | --------- | --------------------------------------------------------------------------------------------------------------------------- |
| `A_baselines.ipynb`                  | Aya (A)   | Runs `train_baseline.py` for the 3 original and 6 retrained models                                                          |
| `B_unlearning_ft_ga_rl.ipynb`        | Marco (B) | FT / GA / RL implementation, validation-only tuning and final multi-seed experiments                                        |
| `D_SalUn_Seed1_Exploratory_Executed.ipynb` | Mateo (D) | Preliminary SalUn experiments |
| `D_SalUn_Seed1_Tuning_Executed.ipynb` | Mateo (D) | SalUn hyperparameter tuning |
| `D_SalUn_Final_MultiSeed_H8_SharedDrive.ipynb` | Mateo (D) | Final SalUn multi-seed experiments |
| `D_Week2_Same_GPU_Timing_Check.ipynb` | Mateo (D) | Same-GPU timing comparison |
| `SalUn_Original_Reference_Comparison_Colab_FIXED.ipynb` | Mateo (D) | Original versus adapted SalUn comparison |
| `01_gate_and_shadow_models.ipynb`    | Lin (C)   | Loss-threshold gate on the original models, LiRA check, and training of the 8 shadow models (Nov 26)                        |
| `02_evaluate_unlearned_models.ipynb` | Lin (C)   | Evaluation of the 24 unlearned models: accuracies, loss attack, LiRA, RMIA and per-method summary (Dec 3)                   |
| `03_evaluate_retrained_models.ipynb` | Lin (C)   | Evaluation of the 6 retrained models, LiRA validation (original vs retrained), and final summary with success flags (Dec 4) |
