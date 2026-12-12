# Person D Trade-off Analysis

This package contains the reproducible analysis for the final machine-unlearning evaluation. It joins C's evaluation master table with the H2-compatible run-level cost records and reports seed-level metrics, mean ± sample standard deviation, scenario-specific rankings, and two scenario-split trade-off figures.

## Files

- `D_Tradeoff_Analysis.py`: analysis script.
- `results/master_table_FROZEN_Dec9.csv`: C's frozen final evaluation table (36 model/scenario rows: 6 original, 6 retrained, 24 unlearned).
- `tradeoff_inputs/`: run-level cost inputs from A, B, and D (33 cost records after deduplication).
- `tradeoff_forgetting_vs_accuracy_loss.png`: two-panel figure, Random and Class.
- `tradeoff_forgetting_vs_cost.png`: two-panel figure, Random and Class.
- `tradeoff_summary_by_method.csv`: method-level mean ± sample-SD summary.
- `run_level_tradeoffs.csv`: seed-level matched evaluation/cost results.
- `forgetting_ranking_by_scenario.csv`: scenario-specific forgetting rankings.
- `salun_cost_summary.csv`: SalUn cost summary.
- `readiness_report.txt`: input validation and metric-definition record.

## Reproduce

Install dependencies:

```bash
pip install pandas numpy matplotlib
```

Run from the repository root:

```bash
python analysis/D_Tradeoff_Analysis.py \
  --master-table results/master_table_FROZEN_Dec9.csv \
  --cost-logs analysis/tradeoff_inputs \
  --output-dir D_analysis
```

The archived reference outputs are available in
`analysis/reference_outputs/`.

`--cost-logs` accepts one H2-compatible run-level CSV or a directory containing run-level CSVs and ZIP archives. For ZIP archives, only run-level `runs.csv` members are read. Epoch-level logs, tuning/preliminary files, baseline summary tables, and the separate same-GPU timing check are excluded to avoid duplicate or incompatible cost records.

## Scenario-specific plot definitions

### Random-forget panel

- X-axis: online LiRA TPR at 1% FPR, shown as a percentage.
- Vertical reference lines: mean original-model TPR and mean retrained-model TPR, calculated from the three corresponding seeds. For this evaluation they are approximately 5.18% and 1.02%, respectively.
- Accuracy figure Y-axis: overall test-accuracy drop relative to the original model (percentage points).
- Cost figure Y-axis: unlearning forward-plus-backward example count divided by the corresponding retraining count.
- Random forgetting ranking: mean absolute per-seed online-LiRA TPR gap to the matched retrained model. Lower is better.

The random-set `forget_accuracy` gap is not used as the ranking axis because it is approximately one percentage point for every method and therefore does not distinguish the observed membership leakage of FT/GA from RL/SalUn.

### Class-forget panel

- X-axis: absolute difference between unlearned and retrained `forget_accuracy` on the exact forgotten training images (percentage points).
- Accuracy figure Y-axis: `remaining_class_gap_to_retrained_pp`, defined as retrained `test_remaining_accuracy` minus unlearned `test_remaining_accuracy` (percentage points). Positive values indicate lower accuracy on the eight retained classes than retraining.
- Cost figure Y-axis: unlearning forward-plus-backward example count divided by the corresponding retraining count.
- Class forgetting ranking: mean absolute `forget_accuracy` gap to retraining. Lower is better.
- `test_forgotten_accuracy` on new class-4 test images remains a secondary descriptive metric; it does not replace the exact forgotten-training-image metric.

Class GA is displayed as a failed-utility diagnostic and excluded from eligible-method rankings. SCRUB is excluded because the team dropped it at the project decision point.

## Attack reporting

Online LiRA is the headline membership-inference attack. Offline LiRA and RMIA are reported alongside it.

The supplementary all-three-attacks-near-chance check is evaluated separately for each attack using:

```text
threshold = max(retrained mean + 2 × sample SD, 1% TPR)
```

The 1% floor prevents a noisy retrained estimate below chance from creating a threshold stricter than chance. This supplementary check does not replace or modify the pre-registered primary success rule. The team should confirm the exact supplementary reporting language before final publication.

## Cost and aggregation

- Computational-cost ratio: `(unlearning forward examples + unlearning backward examples) / (retraining forward examples + retraining backward examples)`.
- Speedup: reciprocal of the computational-cost ratio.
- Means and sample standard deviations (`ddof=1`) are calculated across seeds.
- Missing values are not imputed or replaced with zero.
- All performance values originate from C's evaluation master table; cost values originate from the H2-compatible run-level logs.

## Validation for this run

- Evaluation rows: 36.
- Original evaluation rows: 6.
- Retraining evaluation rows: 6.
- Unlearning evaluation rows: 24.
- Cost-log rows after duplicate handling: 33.
- Complete matched unlearning rows: 24.
- Missing baseline/evaluation pairs: none.

## Interpretation cautions

- PathMNIST does not provide patient IDs. The random-sample and class-level forget sets are experimental deletion units, not verified patient-level deletion requests.
- Membership-inference results are empirical diagnostics, not formal proof of deletion.
- SalUn is integrated into the team's shared training loop; it is not an unmodified execution of the official repository.
- Wall-clock times depend on the recorded GPU/platform and timing scope. Forward/backward example counts are the primary cross-method cost measure; the same-GPU timing check is supplementary.
