# SQ5.4 epsilon grid (training-label noise sweep)

These are the exact noise-MAE levels used in `run_sq54_training_noise_sweep.py`.
The grid is also encoded as a Python constant in the script for direct reuse.

## Grid (mm)

```
SIZING_MAES_MM = [
    0.0,  0.5,  1.0,  1.5,  2.0,  2.5,  3.0,
    4.0,  5.0,  6.0,  7.0,  8.6,  9.0,
   10.0, 11.0, 12.4, 13.0, 14.0, 15.0, 16.0,
]
```

20 levels total. Dense sampling (0.5 mm steps) below 3 mm where the response
changes most; 1 mm steps above. Includes 8.6 mm and 12.4 mm for cross-reference
with the ORCNN and Mask R-CNN sizing operating points reported in Blok 2021,
although the SQ5.4 paper text no longer claims those operating points are
meaningful here (the noise is *added* on top of Mateijsen's existing labels,
not measured against ground truth).

## Bootstrap and CV settings

| Constant | Value | Notes |
|---|---:|---|
| `B`            | 200    | independent noise realisations per ε |
| `K_BASELINES`  | 10     | ensemble baseline of unperturbed MLPs for the init-noise floor |
| `K_FOLDS`      | 10     | stratified plant-level cross-validation, matches Mateijsen |
| `BOOTSTRAP_N`  | 10,000 | cluster bootstrap iterations for the SQ5.2 IoU/MAE CIs |
| `BOOTSTRAP_N`  | 5,000  | cluster bootstrap iterations for the SQ5.3 perturbation summary |
| `SEED`         | 0      | base seed for cluster bootstrap; per-realisation seeds are `seed = b` |

## MLP hyperparameters (replicated from Mateijsen 2025)

```
HIDDEN_SIZES = (128, 256, 128)
DROPOUT      = 0.0
BATCH_SIZE   = 256
NUM_EPOCHS   = 20
LR           = 1e-3
LOSS         = L1
SCALER       = MinMaxScaler   # on both features and target
FEATURE_COLS = 15 weather features (Cumulative_Temperature dropped)
```
