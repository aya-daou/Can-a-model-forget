# Analysis

Scripts that turn the raw evaluation into the tables and figures in our report.

| Script                                             | Who       | What it does                                                                           |
| -------------------------------------------------- | --------- | -------------------------------------------------------------------------------------- |
| [`summarize.py`](../src/summarize.py) (in `src/`)  | Lin (C)   | Mean ± SD over the 3 seeds, gaps to retrained, and which methods pass the success rule |
| [`D_Tradeoff_Analysis.py`](D_Tradeoff_Analysis.py) | Mateo (D) | Trade-off figures: forgetting vs. accuracy and vs. cost                                |

Detailed reproduction instructions are available in
[D_Tradeoff_Analysis_README.md](D_Tradeoff_Analysis_README.md).
