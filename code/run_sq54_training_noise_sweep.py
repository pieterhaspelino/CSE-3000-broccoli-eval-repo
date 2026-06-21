"""
run_sq54_training_noise_sweep.py - SQ5.4 training-label noise sensitivity.

This is the SQ5.4 Design-A' experiment: how much does training-label noise
on broccoli diameters propagate to Mateijsen's MLP predictions?

Answers the question Mateijsen's §8.1 raises but does not quantify:
"if the segmentation pipeline that supplies training-label diameters were
more accurate (lower diameter MAE), how much would the MLP's downstream
predictions improve?"

Procedure (the four reliability-improving features this version adds):

(1) K-fold cross-validation. Combines train + test data, splits 10 ways.
    Each fold trains its own ensemble baseline + B perturbed models.
    Aggregating across folds eliminates the single-train/test-split
    concern and matches Mateijsen's evaluation methodology directly.

(2) Ensemble baseline. For each fold, train K=K_BASELINES MLPs on the
    fold's clean training data with different init seeds, average their
    predictions. This is the reference against which perturbed models'
    drift is measured. Cancels per-seed init noise so the reference is
    closer to "the MLP's expected prediction" rather than one arbitrary
    training run.

(3) Wider ε grid. 20 noise levels from 0 to 16 mm (was 11), hitting both
    Blok operating points (ORCNN 8.6, MRCNN 12.4) with finer spacing
    around the operational range, producing a smoother sensitivity curve.

(4) Cluster bootstrap CIs at plant level (per Varoquaux 2023). For each
    fold, the per-(realisation, plant) deviation values are resampled at
    the plant level to produce CIs that properly account for plant-level
    clustering (each plant contributes multiple observations).

(5) Stratified test MAE by plant size. The test MAE is split into three
    diameter bins (small <5 cm, medium 5-10 cm, large >10 cm) so the
    SQ5.4 finding can be reported per growth stage rather than just
    averaged over all plants.

Hyperparameters are inherited from Mateijsen's MLP.ipynb Cell 14 (the
[128, 256, 128] CV experiment), matching the saved weights file
`mlp_128_256_128_dropout_0.0.pth`.

Outputs
-------
    results/sq54_training_noise_per_fold.csv      one row per (fold, eps)
    results/sq54_training_noise_summary.csv       aggregated per eps across folds

Run (Mac with broccoli conda env):
    conda activate broccoli
    python 04_Experiments/scripts/run_sq54_training_noise_sweep.py

Estimated runtime: ~2-3 hours on Mac CPU for K_FOLDS=10 × K_BASELINES=10
× 20 ε × B=200 = 40,100 retrainings.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ---- configuration --------------------------------------------------------
# Noise sweep grid (mm) - wider than the original 11 levels, hitting both
# Blok operating points (ORCNN 8.6, MRCNN 12.4) with finer spacing in the
# operational range.
SIZING_MAES_MM = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0,
                  7.0, 8.6, 9.0, 10.0, 11.0, 12.4, 13.0, 14.0, 15.0, 16.0]
B              = 200    # realisations per ε (per fold)
K_BASELINES    = 10     # ensemble baseline size (per fold)
K_FOLDS        = 10     # K-fold cross-validation, matches Mateijsen's setup
N_BOOTSTRAP    = 10000  # bootstrap iterations for cluster bootstrap CIs
RANDOM_SEED    = 42

# Plant-size stratification bins (in label units - cm for Mateijsen).
SIZE_BIN_EDGES = [0.0, 5.0, 10.0, 1e9]
SIZE_BIN_LABELS = ["small (<5cm)", "medium (5-10cm)", "large (>10cm)"]

# Mateijsen MLP recipe from MLP.ipynb Cell 14 (the [128, 256, 128] CV run).
HIDDEN_SIZES   = (128, 256, 128)
DROPOUT        = 0.0
BATCH_SIZE     = 256
NUM_EPOCHS     = 20
LEARNING_RATE  = 0.001

# 15 features in Mateijsen's regular (non-cum_temp) variant.
FEATURE_COLS = [
    "mean_temperature", "min_temperature", "max_temperature",
    "mean_humidity", "sum_precipitation", "mean_wind_speed",
    "mean_shortwave_radiation",
    "mean_electric_conductivity_15", "mean_electric_conductivity_30",
    "mean_soil_temperature_15", "mean_soil_temperature_30",
    "mean_volumetric_water_content_15", "mean_volumetric_water_content_30",
    "VPD", "Thermal_Time",
]
TARGET_COL = "diameter"
PLANT_ID_COL = "ID"

# ---- paths ----------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists("/content/drive/MyDrive/Broccoli"):
    M_DIR   = "/content/drive/MyDrive/Broccoli/mateijsen_2025"
    OUT_DIR = "/content/drive/MyDrive/Broccoli/results"
else:
    _PROJECT = os.path.normpath(os.path.join(_HERE, "..", ".."))
    M_DIR    = os.path.join(_PROJECT, "09_Models_and_Data", "mateijsen_2025")
    OUT_DIR  = os.path.join(_PROJECT, "04_Experiments", "results")

TRAIN_CSV = os.path.join(M_DIR, "0_data", "processed", "verdonk", "train_data.csv")
TEST_CSV  = os.path.join(M_DIR, "0_data", "processed", "verdonk", "test_data.csv")


# ---- MLP architecture (Mateijsen's MLP.py, verbatim) ---------------------
class MLPRegressor(nn.Module):
    def __init__(self, input_size, hidden_sizes=(128, 256, 128), dropout=0.0):
        super().__init__()
        layers = []
        last = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last = h
        layers.append(nn.Linear(last, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# ---- pure-numpy MinMaxScaler (NumPy-version-agnostic) --------------------
class NumpyMinMax:
    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.data_min = X.min(axis=0)
        self.data_max = X.max(axis=0)
        rng = self.data_max - self.data_min
        rng[rng == 0] = 1.0
        self.scale = 1.0 / rng
        self.min   = -self.data_min * self.scale
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        return X * self.scale + self.min

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Y):
        Y = np.asarray(Y, dtype=np.float32)
        return (Y - self.min) / self.scale


# ---- training + inference -------------------------------------------------
def train_one(X_train_scaled, y_train_scaled, input_size, seed: int):
    torch.manual_seed(seed)
    model = MLPRegressor(input_size=input_size, hidden_sizes=HIDDEN_SIZES,
                         dropout=DROPOUT)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.L1Loss()
    Xtr = torch.tensor(X_train_scaled, dtype=torch.float32)
    ytr = torch.tensor(y_train_scaled, dtype=torch.float32)
    dataset = TensorDataset(Xtr, ytr)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    model.train()
    for _ in range(NUM_EPOCHS):
        for xb, yb in loader:
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def predict(model, X_scaled):
    Xt = torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        return model(Xt).numpy().reshape(-1)


# ---- k-fold splitter (no sklearn dependency) -----------------------------
def kfold_indices(n: int, k: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = []
    base, rem = divmod(n, k)
    start = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        test_idx  = idx[start:start + size]
        train_idx = np.concatenate([idx[:start], idx[start + size:]])
        folds.append((train_idx, test_idx))
        start += size
    return folds


# ---- cluster bootstrap CI at plant level ---------------------------------
def cluster_bootstrap_mean_ci(
    values: np.ndarray,           # 1-D per-plant statistic (one value per plant)
    plant_ids: np.ndarray,        # plant ID per element of `values`
    n_iter: int = N_BOOTSTRAP,
    rng_seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap-resample unique plants with replacement and recompute mean.

    Returns (mean, 2.5%, 97.5%). If multiple rows per plant exist, this
    samples plants and includes ALL rows for each sampled plant.
    """
    unique_plants, inverse = np.unique(plant_ids, return_inverse=True)
    n_plants = len(unique_plants)
    if n_plants < 2:
        m = float(np.mean(values))
        return (m, float("nan"), float("nan"))
    rng = np.random.default_rng(rng_seed)
    rows_by_plant = [np.where(inverse == i)[0] for i in range(n_plants)]
    boot_means = np.empty(n_iter, dtype=np.float64)
    for it in range(n_iter):
        sampled_plants = rng.integers(0, n_plants, size=n_plants)
        row_idx = np.concatenate([rows_by_plant[p] for p in sampled_plants])
        boot_means[it] = float(np.mean(values[row_idx]))
    mean = float(np.mean(values))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


# ---- stratification by plant size ---------------------------------------
def bin_indices(diameters: np.ndarray):
    """Return dict of size-bin-label → indices of test rows in that bin."""
    bins = {}
    for i in range(len(SIZE_BIN_LABELS)):
        lo, hi = SIZE_BIN_EDGES[i], SIZE_BIN_EDGES[i + 1]
        mask = (diameters >= lo) & (diameters < hi)
        bins[SIZE_BIN_LABELS[i]] = np.where(mask)[0]
    return bins


# ---- per-fold experiment -------------------------------------------------
def run_one_fold(
    fold_idx: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    plant_ids_test: np.ndarray,
    units: str,
    mm_per_unit: float,
) -> list[dict]:
    """Train ensemble baseline + perturbed sweep on one fold's data. Returns
    list of per-ε summary rows."""
    t_fold = time.time()
    n_test = len(X_test)

    # ---- ensemble baseline ----
    fx0 = NumpyMinMax().fit(X_train)
    tx0 = NumpyMinMax().fit(y_train)
    X_train_scaled = fx0.transform(X_train)
    y_train_scaled = tx0.transform(y_train)
    X_test_scaled  = fx0.transform(X_test)

    baseline_preds = []
    per_seed_mae = []
    for k in range(K_BASELINES):
        m = train_one(X_train_scaled, y_train_scaled,
                      input_size=len(FEATURE_COLS),
                      seed=RANDOM_SEED + fold_idx * 1000 + k)
        pred = tx0.inverse_transform(predict(m, X_test_scaled).reshape(-1, 1)).flatten()
        baseline_preds.append(pred)
        per_seed_mae.append(float(np.mean(np.abs(pred - y_test.flatten()))))
    y_pred_baseline = np.mean(baseline_preds, axis=0)
    ensemble_baseline_mae = float(np.mean(np.abs(y_pred_baseline - y_test.flatten())))
    print(f"    baseline: ensemble MAE={ensemble_baseline_mae:.3f} {units}  "
          f"per-seed range=[{min(per_seed_mae):.3f}, {max(per_seed_mae):.3f}]  "
          f"std={np.std(per_seed_mae):.3f} {units}")

    # ---- size-bin masks ----
    bins = bin_indices(y_test.flatten())

    # ---- perturbed sweep ----
    PERTURBED_SEED_BASE = RANDOM_SEED + fold_idx * 1000 + K_BASELINES
    rng = np.random.default_rng(RANDOM_SEED + fold_idx)
    fold_rows = []

    for mae_mm in SIZING_MAES_MM:
        sigma_mm = mae_mm / 0.798
        sigma_label_units = sigma_mm / mm_per_unit

        per_plant_dev = np.zeros((B, n_test), dtype=np.float32)
        per_plant_pred = np.zeros((B, n_test), dtype=np.float32)

        for b in range(B):
            noise = rng.normal(0.0, sigma_label_units, size=y_train.shape)
            y_train_noisy = y_train + noise
            fx = NumpyMinMax().fit(X_train)
            tx = NumpyMinMax().fit(y_train_noisy)
            X_train_scaled  = fx.transform(X_train)
            y_train_scaled  = tx.transform(y_train_noisy)
            X_test_scaled_b = fx.transform(X_test)
            mb = train_one(X_train_scaled, y_train_scaled,
                           input_size=len(FEATURE_COLS),
                           seed=PERTURBED_SEED_BASE + b)
            y_pred_b = tx.inverse_transform(predict(mb, X_test_scaled_b).reshape(-1, 1)).flatten()
            per_plant_pred[b] = y_pred_b
            per_plant_dev[b]  = np.abs(y_pred_b - y_pred_baseline)

        # per-plant aggregate (mean across realisations) - one value per plant
        plant_mean_dev    = per_plant_dev.mean(axis=0)
        plant_mean_test_err = (per_plant_pred - y_test.flatten()[np.newaxis, :]).mean(axis=0)
        plant_mean_test_mae = np.abs(per_plant_pred - y_test.flatten()[np.newaxis, :]).mean(axis=0)

        # cluster bootstrap CI for drift (resample plants)
        drift_mean, drift_lo, drift_hi = cluster_bootstrap_mean_ci(
            plant_mean_dev, plant_ids_test,
            n_iter=N_BOOTSTRAP,
            rng_seed=int(mae_mm * 1000) + fold_idx)
        # cluster bootstrap CI for test MAE (resample plants)
        tmae_mean, tmae_lo, tmae_hi = cluster_bootstrap_mean_ci(
            plant_mean_test_mae, plant_ids_test,
            n_iter=N_BOOTSTRAP,
            rng_seed=int(mae_mm * 1000) + fold_idx + 999999)

        # stratified test MAE per size bin
        strat = {}
        for bin_label, idx in bins.items():
            if len(idx) > 0:
                strat[f"test_mae_{bin_label}"] = float(plant_mean_test_mae[idx].mean())
                strat[f"n_plants_{bin_label}"] = int(len(idx))

        row = {
            "fold":                     fold_idx,
            "sizing_mae_mm":            mae_mm,
            "sigma_mm":                 sigma_mm,
            "drift_mean":               drift_mean,
            "drift_lo":                 drift_lo,
            "drift_hi":                 drift_hi,
            "test_mae_mean":            tmae_mean,
            "test_mae_lo":              tmae_lo,
            "test_mae_hi":              tmae_hi,
            "ensemble_baseline_mae":    ensemble_baseline_mae,
            "n_test":                   n_test,
            "units":                    units,
        }
        row.update(strat)
        fold_rows.append(row)

    print(f"    fold {fold_idx+1} done in {(time.time()-t_fold)/60:.1f} min "
          f"({len(SIZING_MAES_MM)} ε levels × B={B})")
    return fold_rows


# ---- main -----------------------------------------------------------------
def main():
    t0 = time.time()
    print(f"Loading train+test data:")
    df_train = pd.read_csv(TRAIN_CSV)
    df_test  = pd.read_csv(TEST_CSV)
    df_all   = pd.concat([df_train, df_test], ignore_index=True)
    print(f"  train: {len(df_train)} rows")
    print(f"  test:  {len(df_test)} rows")
    print(f"  combined: {len(df_all)} rows  ({df_all[PLANT_ID_COL].nunique()} unique plants)")

    missing = [c for c in FEATURE_COLS if c not in df_all.columns]
    if missing:
        sys.exit(f"FAIL: feature columns missing: {missing}")

    X_all = df_all[FEATURE_COLS].values.astype(np.float32)
    y_all = df_all[TARGET_COL].values.astype(np.float32).reshape(-1, 1)
    plant_ids_all = df_all[PLANT_ID_COL].values

    units = "cm" if y_all.max() < 30 else "mm"
    mm_per_unit = 10.0 if units == "cm" else 1.0
    print(f"  diameter units inferred: {units}; "
          f"range [{y_all.min():.2f}, {y_all.max():.2f}]")
    print(f"  sweep ε grid (mm): {SIZING_MAES_MM}")
    print(f"  K_FOLDS={K_FOLDS}, K_BASELINES={K_BASELINES}, B={B}  "
          f"→ {K_FOLDS * (K_BASELINES + len(SIZING_MAES_MM) * B)} total retrainings")

    # ---- run k-fold ----
    folds = kfold_indices(len(df_all), k=K_FOLDS, seed=RANDOM_SEED)
    all_rows = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        t_fold = time.time()
        print(f"\n=== Fold {fold_idx+1}/{K_FOLDS} "
              f"(train={len(train_idx)}, test={len(test_idx)}) ===")
        fold_rows = run_one_fold(
            fold_idx,
            X_all[train_idx], y_all[train_idx],
            X_all[test_idx],  y_all[test_idx],
            plant_ids_all[test_idx],
            units, mm_per_unit,
        )
        all_rows.extend(fold_rows)
        # progress ETA
        elapsed = time.time() - t0
        eta = elapsed * (K_FOLDS - fold_idx - 1) / (fold_idx + 1)
        print(f"    cumulative: {elapsed/60:.1f} min   ETA: {eta/60:.1f} min")

    # ---- save per-fold table ----
    os.makedirs(OUT_DIR, exist_ok=True)
    per_fold_csv = os.path.join(OUT_DIR, "sq54_training_noise_per_fold.csv")
    pd.DataFrame(all_rows).to_csv(per_fold_csv, index=False)
    print(f"\nSaved per-fold table → {per_fold_csv}")

    # ---- aggregate across folds ----
    df_fold = pd.DataFrame(all_rows)
    summary_rows = []
    for mae_mm in SIZING_MAES_MM:
        sub = df_fold[df_fold["sizing_mae_mm"] == mae_mm]
        row = {"sizing_mae_mm": mae_mm,
               "sigma_mm": float(sub["sigma_mm"].iloc[0])}
        # average per-fold metrics across folds; std across folds gives
        # additional uncertainty estimate
        for col in ["drift_mean", "drift_lo", "drift_hi",
                    "test_mae_mean", "test_mae_lo", "test_mae_hi",
                    "ensemble_baseline_mae"]:
            row[col]         = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std())
        # stratified test MAE per bin (averaged over folds)
        for bin_label in SIZE_BIN_LABELS:
            col = f"test_mae_{bin_label}"
            if col in sub.columns and not sub[col].isna().all():
                row[col]              = float(sub[col].mean())
                row[f"{col}_std"]     = float(sub[col].std())
        row["n_folds"] = len(sub)
        summary_rows.append(row)

    s = pd.DataFrame(summary_rows)
    # init-corrected drift: drift_at_eps - drift_at_eps_0
    drift_at_zero = s.loc[s["sizing_mae_mm"] == 0.0, "drift_mean"].iloc[0]
    s["drift_above_init"]    = s["drift_mean"] - drift_at_zero
    s["drift_above_init_lo"] = s["drift_lo"]   - drift_at_zero
    s["drift_above_init_hi"] = s["drift_hi"]   - drift_at_zero

    summary_csv = os.path.join(OUT_DIR, "sq54_training_noise_summary.csv")
    s.to_csv(summary_csv, index=False)
    print(f"Saved summary table → {summary_csv}")
    print(f"\nTotal elapsed: {(time.time()-t0)/60:.1f} min")

    # ---- print operating points ----
    print(f"\n=== Operating points (Blok 2021), averaged across {K_FOLDS} CV folds ===\n")
    e = s["sizing_mae_mm"].values
    print(f"{'pipeline':<24}  {'sizing-MAE':<11}  "
          f"{'test MAE [95% CI]':<32}  {'drift [95% CI]':<32}  "
          f"{'drift above init':<28}")
    for label, mae in [("MRCNN (visible-mask)", 12.4),
                       ("ORCNN (amodal-mask)",  8.6)]:
        tm  = float(np.interp(mae, e, s["test_mae_mean"].values))
        tlo = float(np.interp(mae, e, s["test_mae_lo"].values))
        thi = float(np.interp(mae, e, s["test_mae_hi"].values))
        dm  = float(np.interp(mae, e, s["drift_mean"].values))
        dlo = float(np.interp(mae, e, s["drift_lo"].values))
        dhi = float(np.interp(mae, e, s["drift_hi"].values))
        im  = float(np.interp(mae, e, s["drift_above_init"].values))
        ilo = float(np.interp(mae, e, s["drift_above_init_lo"].values))
        ihi = float(np.interp(mae, e, s["drift_above_init_hi"].values))
        print(f"{label:<24}  {mae:>6.1f} mm   "
              f"{tm:.3f} [{tlo:.3f}, {thi:.3f}] {units:<3}   "
              f"{dm:.3f} [{dlo:.3f}, {dhi:.3f}] {units:<3}   "
              f"{im:+.3f} [{ilo:+.3f}, {ihi:+.3f}] {units}")

    # ε=0 reference
    eps0 = s[s["sizing_mae_mm"] == 0.0]
    if len(eps0) > 0:
        r = eps0.iloc[0]
        print(f"\n  ε=0 baseline (no training-label noise):")
        print(f"    test MAE = {r['test_mae_mean']:.3f} {units}  "
              f"[{r['test_mae_lo']:.3f}, {r['test_mae_hi']:.3f}]  "
              f"  (Mateijsen reports 0.58 cm intrinsic CV-mean MAE)")
        print(f"    init-noise floor (drift at ε=0): {r['drift_mean']:.3f} {units}")
        print(f"    ensemble baseline MAE: {r['ensemble_baseline_mae']:.3f} {units}  "
              f"(std across {K_FOLDS} folds: {r['ensemble_baseline_mae_std']:.3f})")

    # full per-ε table
    print(f"\n=== Per-ε table (all {len(s)} noise levels, CV-averaged) ===\n")
    print(f"{'ε (mm)':<8} {'test MAE [95% CI]':<28} {'drift [95% CI]':<28}"
          f" {'drift above init':<24}")
    for _, r in s.iterrows():
        print(f"{r['sizing_mae_mm']:>6.1f}   "
              f"{r['test_mae_mean']:.3f} [{r['test_mae_lo']:.3f}, {r['test_mae_hi']:.3f}]   "
              f"{r['drift_mean']:.3f} [{r['drift_lo']:.3f}, {r['drift_hi']:.3f}]   "
              f"{r['drift_above_init']:+.3f} [{r['drift_above_init_lo']:+.3f}, {r['drift_above_init_hi']:+.3f}]")

    # stratified test MAE per size bin
    print(f"\n=== Stratified test MAE by plant size (CV-averaged) ===\n")
    print(f"{'ε (mm)':<8}", end="")
    for bin_label in SIZE_BIN_LABELS:
        print(f"  {bin_label:<22s}", end="")
    print()
    for _, r in s.iterrows():
        line = f"{r['sizing_mae_mm']:>6.1f}  "
        for bin_label in SIZE_BIN_LABELS:
            col = f"test_mae_{bin_label}"
            if col in r and not pd.isna(r[col]):
                line += f"  {r[col]:.3f} {units}            ".ljust(22)
            else:
                line += f"  (no data)            "
        print(line)


if __name__ == "__main__":
    main()
