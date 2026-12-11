# Person D — SalUn H8 handoff

This handoff contains the selected SalUn runs for both frozen forgetting scenarios.

## Selected settings (chosen on seed 1 using validation data only)
- Random 5% forget: learning rate 0.001, 10 epochs, 50% mask.
- Class 4 (mucus) forget: learning rate 0.013, 10 epochs, 50% mask.
- Batch size 128; SGD momentum 0.9; weight decay 0.0; mixed precision enabled.
- Each epoch: wrong-label forget pass, then true-label retain pass.

## Run IDs
- unlearn-rand-salun-s1, s2, s3
- unlearn-class-salun-s1, s2, s3

## Shared Drive locations
- Checkpoints: 02_checkpoints/unlearn/
- H2-compatible run and epoch logs plus metadata: 03_logs/
- Run manifest: 03_logs/D_SalUn_H8_Run_Manifest.csv

The seed-2 and seed-3 runs start from their matching original checkpoints. Frozen H1 split IDs are loaded from the integrated source archive and fingerprint-verified; no split was regenerated.

Important: the training logger's retain_accuracy is based on the fixed 5,000-image retain_tuning subset. These logs document training and computational cost. Lynn must run the final checkpoints through the shared evaluate.py script for all reportable evaluation metrics and attacks. Do not use training-logger accuracies as substitutes for C's final evaluation.
