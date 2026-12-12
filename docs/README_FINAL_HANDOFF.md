# Final Person D reproducibility handoff

Merge the two directories in this handoff into the repository root; do not replace the existing folders.

- `notebooks/D_SalUn_Final_MultiSeed_H8_SharedDrive.ipynb`: executed final multi-seed notebook retrieved from Colab Notebooks in Drive. Saved outputs verify all four seed-2/3 runs and publication of the six-run manifest. The notebook uses the original project Drive inputs and writes outputs to shared Drive; it requires authorized Drive access. Do not rerun just to verify the saved outputs.
- `notebooks/SalUn_Original_Reference_Comparison_Colab_FIXED.ipynb`: corrected executed comparison notebook, including subsequent matched-learning-rate class experiments. The additional matched-LR outputs are exploratory and are not part of the frozen primary results.
- `person_d/salun/SalUn_Original_Reference_Comparison.zip`: original comparison package, byte-identical to the archive in MyDrive used by the corrected notebook (SHA-256 d2b9a39ab9dd76c6fe227831e89bdb454aca23c824c46889e973a30817facc4d). This includes the reference-style implementation, supporting code, tests, splits and shadow scores. Its internal pre-run status and older notebook predate the corrected executed notebook. Use the corrected notebook in `notebooks/` instead of the older notebook inside the ZIP.

The primary results remain frozen. Supplementary evaluation evidence already lives in `results/supplementary/`. No new training was performed for this handoff.

## Main README Section 4 amendment

Replace the sentence "The final seed-2/3 execution notebook is not included in the current archive." with:

The executed final multi-seed workflow is available in `notebooks/D_SalUn_Final_MultiSeed_H8_SharedDrive.ipynb`. It records the four seed-2/3 experiments and publication of the six-run manifest; reproducing the training requires access to the frozen splits and corresponding original checkpoints in the project archive.

After the existing supplementary-results paragraph add:

The supplementary reference-style implementation package is available at `person_d/salun/SalUn_Original_Reference_Comparison.zip`. For reproduction use `notebooks/SalUn_Original_Reference_Comparison_Colab_FIXED.ipynb`, rather than the earlier notebook inside the ZIP. The corrected notebook includes the best-configuration comparison and subsequent matched-learning-rate experiments; neither replaces the frozen primary results. The package must be available in Colab's MyDrive as `SalUn_Original_Reference_Comparison.zip`, and the original checkpoints require authorized access.
