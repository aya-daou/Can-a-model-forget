# Demo export: "Can an attacker tell?" tab

`demo/export_demo_scores.py` writes the per-image online LiRA scores the demo uses (random forget set, seed 1, six models: Original, FT, GA, RL, SalUn, Retrained).

## Run it

```bash
pip install numpy scipy scikit-learn        # no PyTorch needed
python demo/export_demo_scores.py --results path/to/C_results_dec4/results
```

`--results` is the folder that contains `scores/`, `shadow_scores/` and `attack_table.csv`. The script prints one line per model and stops with an error if any TPR differs from the frozen attack table. Expected seed-1 TPRs: Original 5.41%, FT 4.91%, GA 4.96%, RL 2.07%, SalUn 1.73%, Retrained 1.19%.

## Output (`demo_attack_data/`)

| File | Contents |
|---|---|
| `demo_lira_scores_seed1.csv` | `image_id, is_member, model, lira_score, caught` (48,600 rows) |
| `demo_thresholds_seed1.csv` | each model's 1%-false-alarm cut-off and counts |
| `demo_pick_images_seed1.csv` | deleted images caught on the original model, with every model's score and verdict |

`image_id` is the index in the PathMNIST train split, so the image is `train_images[image_id]`.

## Reading the results

- "Caught" means the model's LiRA score is at or above that model's cut-off, chosen so that at most 1% of never-seen images are flagged.
- Even the retrained model "catches" about 1% of deleted images. That is chance, since it never saw them.
- One image is noisy evidence; the per-model percentages are the result.
