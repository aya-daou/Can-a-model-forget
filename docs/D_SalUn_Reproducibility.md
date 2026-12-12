
# SalUn Reproducibility

## Final multi-seed experiments

The executed final multi-seed workflow is available in
[D_SalUn_Final_MultiSeed_H8_SharedDrive.ipynb](../notebooks/D_SalUn_Final_MultiSeed_H8_SharedDrive.ipynb).

Its saved outputs document the four seed-2/3 experiments and
publication of the six-run manifest. Reproducing the training
requires authorized access to the frozen project inputs and
corresponding original checkpoints on Google Drive.

The final run manifest is available in
[analysis/tradeoff_inputs](../analysis/tradeoff_inputs/).

## Original versus adapted SalUn

Use the corrected executed notebook:
[SalUn_Original_Reference_Comparison_Colab_FIXED.ipynb](../notebooks/SalUn_Original_Reference_Comparison_Colab_FIXED.ipynb).

The corresponding implementation package is available at
[SalUn_Original_Reference_Comparison.zip](../src/salun/SalUn_Original_Reference_Comparison.zip).

SHA-256 checksum:

`d2b9a39ab9dd76c6fe227831e89bdb454aca23c824c46889e973a30817facc4d`

This package contains the reference-style implementation,
supporting code, tests, frozen splits and shadow scores.

The older notebook inside the ZIP predates the corrected
executed notebook. Use the corrected notebook instead.

For execution, place the package in Colab's MyDrive as
`SalUn_Original_Reference_Comparison.zip`. Access to the
original checkpoints is also required.

## Results provenance

The corrected notebook includes the best-configuration
comparison and subsequent matched-learning-rate experiments.
The additional matched-learning-rate experiments are exploratory.

The primary results remain frozen as of December 9, 2026.
Supplementary evaluation evidence is available in
[results/supplementary](../results/supplementary/).

## Additional documentation

- [SalUn final configurations and run IDs](D_SalUn_H8_README.md)
- [SalUn implementation and tests](../src/salun/)
- [Trade-off analysis reproduction](../analysis/D_Tradeoff_Analysis_README.md)
- [Main repository README](../README.md)
