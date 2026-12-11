### 4. Unlearning with SalUn

The original integration snapshot and implementation/test handoff are in `person_d/salun/`. The executed seed-1 exploratory and tuning notebooks are in `notebooks/`. They use the original frozen splits and matching original model checkpoint; do not regenerate the splits or substitute a different checkpoint. The tuning notebook expects the integrated archive under the name `PartD_H1_H3_Integrated_Nov25.zip` and `orig_s1.zip` in its Colab input directory. Copy or rename the supplied integration archive for that notebook. The final run manifest is `person_d/logs/D_SalUn_H8_Run_Manifest.csv`.

Final settings (both scenarios): 10 epochs, batch size 128, SGD momentum 0.9, zero weight decay, mixed precision, 50% gradient-saliency mask. Learning rate: 0.001 (random), 0.013 (class). Each epoch consists of the incorrect-label forget pass followed by the true-label retain pass. The six runs use the matching original checkpoints for seeds 1–3. The seed-1 tuning notebook writes the epoch-resumable runner. The archived thin runner is an earlier integration snapshot, not a claim that the final six-run workflow has been re-executed here. Obtain original checkpoints from the project checkpoint archive. The final seed-2/3 execution notebook is not included in this handoff; the run manifest records the completed runs. Use C's common evaluation for reported accuracy and membership inference, not tuning-subset training metrics. The supplementary official-reference evaluation rows and provenance are stored separately in `results/supplementary/` and are not part of the primary freeze.

### 6. Trade-off figures

From the repository root, install the analysis dependencies (`pandas`, `numpy`, `matplotlib`) and run:

```bash
python analysis/D_Tradeoff_Analysis.py --master-table results/master_table_FROZEN_Dec9.csv --cost-logs analysis/tradeoff_inputs --output-dir D_analysis
```

The inputs comprise the original and retraining logs and B/D final-run manifests. The script joins 36 scenario evaluation rows to 33 unique cost records, producing 24 complete unlearning trade-off rows. Archived outputs are in `analysis/reference_outputs/`. On December 11, the same script was executed against the frozen December 9 master table and original cost inputs; all four output CSVs and both PNGs matched the archived outputs byte for byte. The master-table SHA-256 was `1a4375bb91e3f0bae835b27a1723023b563f2b1bc209f76362ea4c4b4087c74d`. The timing notebook and its CSV are provided separately; wall-clock timing is not the example-pass cost ratio.
