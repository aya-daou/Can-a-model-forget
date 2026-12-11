# Results freeze: 9 December 2026

Prepared by Lin Noureddine. These files are the final results for the report, plots and poster. From now on, numbers change only to fix a flagged error, and any fix gets a new dated file and a line in this note.

## Frozen files

| File                              | Contents                                                                                                                                                  | SHA-256                                                          |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| master_table_FROZEN_Dec9.csv      | 36 rows (33 checkpoints; the 3 originals appear once per scenario): accuracies, loss attack, LiRA online/offline and RMIA (8 shadows), eligibility status | 1a4375bb91e3f0bae835b27a1723023b563f2b1bc209f76362ea4c4b4087c74d |
| attack_table_FROZEN_Dec9.csv      | 108 rows: every checkpoint × scenario × attack, with bootstrap 95% CIs                                                                                    | b943d165bcaebdbab48b93d322346fc4eb99134fb20629b35ad7b88650464ae7 |
| summary_by_method_FROZEN_Dec9.csv | Mean ± SD over 3 seeds, gaps to retrained, success and overshoot flags (`src/summarize.py`)                                                               | c2983b7061f9194e2bd662acad65efb2f5aaa2ff22ec24b6bddf77d96ed16ebf |

These are byte-identical to the tables produced on 4 December, when the last models were evaluated. No value has changed since then.

To check a file, run `sha256sum results/<file>` (Linux/Mac) or `Get-FileHash results\<file>` (Windows) and compare with the table above.

## What is included

- 3 original models, 6 retrained models, 24 unlearned models (FT, GA, RL, SalUn × random and class forget sets × seeds 1–3).
- Class GA is labelled `failed_utility_diagnostic` and is excluded from eligible-method rankings.
- All evaluated with the same script on the same frozen attack samples (seed 20261126) and the same 8 shadow models.

## Headline values (for checking the report and poster)

- LiRA validation, random set: original 5.18%, retrained 1.02% (TPR at 1% FPR).
- Random set, LiRA online: FT 4.91%, GA 5.00%, RL 1.97%, SalUn 1.68%.
- Class set: RL and SalUn 0.00% forget accuracy; remaining-class test accuracy SalUn 85.07%, RL 81.75%, original 87.59%, retrained 90.01%.
- Primary success rule: no method passes; no method overshoots.

## Not part of the frozen primary results

- **Original vs. adapted SalUn comparison (Mateo, 8 Dec):** supplementary. Reported in a separate table (report Appendix D), not merged into the success-rule calculation. The raw evaluation rows for the 6 official-SalUn runs are in `results/supplementary/`; they use the same frozen attack samples and shadow models.
- **Three-attack robustness check:** supplementary and descriptive. It does not replace the primary success rule.
