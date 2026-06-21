"""
run_stratified_mae.py: stratified MAE with cluster bootstrap CIs.

Operates on the per-image diameter tables produced by run_iou_full.py
(sizing_table.csv with MRCNN + ORCNN columns on the Blok test split,
yolo_on_blok_all.csv with YOLOv8n columns on the full 1613-image set).

If both CSVs exist on disk they are outer-merged on (filename, plant_id,
gt_diameter_mm) so the MRCNN/ORCNN columns are NaN outside Blok's test
split and YOLO is populated for every image. The cluster bootstrap drops
NaNs per column, so each model contributes whatever rows it has: MRCNN
and ORCNN get their ~345 test-set rows, YOLO gets all 1613. Paired diffs
are computed only on rows where both models succeeded.

Joins to Blok's GT-measurements CSV for occlusion ratio, extracts
time-of-day from filename, then bootstraps MAE within bins of each
stratification axis.

Axes:
    1. Leaf occlusion: bins of width 0.1 on visible_pixel_ratio (Blok
       convention)
    2. Broccoli size: small (<100 mm), medium (100-150 mm), large
       (>150 mm); rough proxy for growth stage.
    3. Time of day: morning (<11h), midday (11-14h), afternoon (>=14h);
       proxy for lighting / sun angle.

This script does NOT re-run inference. It reads the pre-computed per-image
CSVs.

Usage:
    python run_stratified_mae.py
"""
import os, sys, zipfile, io
import numpy as np
import pandas as pd

# ---- locate lib/ (works on both Mac and Colab) ----
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "lib"))   # Mac layout: 04_Experiments/lib/
sys.path.insert(0, "/content")                          # Colab layout: flat /content/
from evaluator import cluster_bootstrap_ci, paired_cluster_bootstrap_diff

# ---- locate data files (Colab vs Mac auto-detect) ----
if os.path.exists("/content/drive/MyDrive/Broccoli"):
    BASE       = "/content/drive/MyDrive/Broccoli"
    SIZING_CSV = f"{BASE}/results/sizing_table.csv"
    YOLO_CSV   = f"{BASE}/results/yolo_on_blok_all.csv"
    GT_CSV     = f"{BASE}/Blok_Data/ground_truth_measurements/groundtruth_measurements_broccoli.csv"
    GT_ZIP     = f"{BASE}/Blok_Data/ground_truth_measurements.zip"
    OUT_DIR    = f"{BASE}/results"
else:
    # Mac: script is in 04_Experiments/scripts/, project root is two levels up
    _PROJECT = os.path.normpath(os.path.join(_HERE, "..", ".."))
    SIZING_CSV = os.path.join(_PROJECT, "04_Experiments", "results", "sizing_table.csv")
    YOLO_CSV   = os.path.join(_PROJECT, "04_Experiments", "results", "yolo_on_blok_all.csv")
    GT_CSV     = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset",
                              "ground_truth_measurements",
                              "groundtruth_measurements_broccoli.csv")
    GT_ZIP     = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset",
                              "ground_truth_measurements.zip")
    OUT_DIR    = os.path.join(_PROJECT, "04_Experiments", "results")

B = 10000   # bootstrap resamples per bin (reduce to 2000 if slow)


def load_gt_measurements():
    """Read the GT measurements CSV from disk, falling back to reading from the zip."""
    if os.path.exists(GT_CSV):
        return pd.read_csv(GT_CSV)
    if os.path.exists(GT_ZIP):
        with zipfile.ZipFile(GT_ZIP) as z:
            for name in z.namelist():
                if name.endswith("groundtruth_measurements_broccoli.csv"):
                    with z.open(name) as f:
                        return pd.read_csv(io.BytesIO(f.read()))
    raise FileNotFoundError(
        f"Could not find ground-truth CSV at {GT_CSV} or zip at {GT_ZIP}")


# ---- load tables ----
print(f"Reading sizing table from: {SIZING_CSV}")
df = pd.read_csv(SIZING_CSV)
print(f"  → {len(df)} rows, {df['plant_id'].nunique()} plants  (MRCNN + ORCNN, Blok test set)")

# Optionally merge in Mateijsen's YOLOv8n predictions on the full Blok dataset.
# Outer-merge keeps every image: test-set rows get all three models;
# non-test rows leave MRCNN/ORCNN as NaN and only contribute to the YOLO column.
if os.path.exists(YOLO_CSV):
    print(f"Reading YOLO table from: {YOLO_CSV}")
    yolo = pd.read_csv(YOLO_CSV)
    print(f"  → {len(yolo)} rows, {yolo['plant_id'].nunique()} plants  (YOLOv8n, full Blok)")
    # Drop visible_pixel_ratio from the YOLO CSV so it doesn't collide; we
    # re-derive visible_ratio from the GT below for consistency.
    yolo = yolo.drop(columns=[c for c in ["visible_pixel_ratio"] if c in yolo.columns])
    df = pd.merge(df, yolo,
                  on=["filename", "plant_id", "gt_diameter_mm"],
                  how="outer")
    print(f"  → merged table: {len(df)} rows, {df['plant_id'].nunique()} plants")
else:
    print(f"(no YOLO CSV at {YOLO_CSV} - running with MRCNN/ORCNN only)")

print(f"Reading GT measurements (CSV or zip)...")
gt = load_gt_measurements().set_index("image_name")
df["visible_ratio"] = df["filename"].map(gt["visible_pixel_ratio"])

# ---- derive stratification columns ----
# 1. Leaf occlusion: Blok's 10-bin convention on visible_pixel_ratio
df["occlusion_bin"] = pd.cut(
    df["visible_ratio"],
    bins=[i / 10 for i in range(11)],
    labels=[f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)],
    include_lowest=True,
)

# 2. Broccoli size: bin GT diameter (mm)
df["size_bin"] = pd.cut(
    df["gt_diameter_mm"],
    bins=[0, 100, 150, 9999],
    labels=["small (<100mm)", "medium (100-150mm)", "large (>150mm)"],
)

# 3. Time of day: parse hour from filename (positions 9-10 of YYYYMMDD_HHMMSSS...)
def hour_from_filename(fname: str) -> int:
    try:
        # filenames look like "20200713_103155454097_plant1005_rgb_trigger006.png"
        # the "1031..." substring starts the time portion right after the underscore
        return int(fname.split("_")[1][:2])
    except Exception:
        return -1

df["hour"] = df["filename"].apply(hour_from_filename)
df["time_bin"] = pd.cut(
    df["hour"],
    bins=[-1, 10, 13, 24],
    labels=["morning (<11h)", "midday (11-13h)", "afternoon (>=14h)"],
)


# ---- auto-detect which model columns are present ----
MODEL_COLS = [
    ("mrcnn_abs_err_mm", "MRCNN"),
    ("orcnn_abs_err_mm", "ORCNN"),
    ("yolo_abs_err_mm",  "YOLO"),
]
MODELS = [(col, name) for col, name in MODEL_COLS if col in df.columns]
print(f"Models detected after merge: {[name for _, name in MODELS]}")
for col, name in MODELS:
    n = int(df[col].notna().sum())
    p = int(df.dropna(subset=[col])["plant_id"].nunique())
    print(f"  {name:<6} non-null: {n:>5} rows, {p:>3} plants")

# Pairwise diffs to report: (A, B) → report A - B; negative means A is better.
PAIRS = []
if any(c == "orcnn_abs_err_mm" for c, _ in MODELS) and any(c == "mrcnn_abs_err_mm" for c, _ in MODELS):
    PAIRS.append(("orcnn_abs_err_mm", "mrcnn_abs_err_mm", "ORCNN - MRCNN"))
if any(c == "yolo_abs_err_mm" for c, _ in MODELS) and any(c == "mrcnn_abs_err_mm" for c, _ in MODELS):
    PAIRS.append(("yolo_abs_err_mm", "mrcnn_abs_err_mm", "YOLO - MRCNN"))
if any(c == "yolo_abs_err_mm" for c, _ in MODELS) and any(c == "orcnn_abs_err_mm" for c, _ in MODELS):
    PAIRS.append(("yolo_abs_err_mm", "orcnn_abs_err_mm", "YOLO - ORCNN"))


# ---- helper: one stratified report ----
def stratified_report(strat_col: str, title: str):
    print(f"\n=== {title} ===")
    # Header
    header = "{:>22s}  {:>4s}  {:>6s}".format("bin", "n", "plants")
    for _, name in MODELS:
        header += "  {:>20s}".format(name + " MAE (95% CI)")
    for _, _, label in PAIRS:
        header += "  {:>24s}".format(label + " (95% CI)")
    print(header)

    for bin_value in sorted(df[strat_col].dropna().unique(),
                            key=lambda b: str(b)):
        sub_full = df[df[strat_col] == bin_value]
        if sub_full["plant_id"].nunique() < 2:
            continue
        out = "{:>22s}".format(str(bin_value))
        out += "  {:>4d}".format(len(sub_full))
        out += "  {:>6d}".format(sub_full["plant_id"].nunique())

        # marginal MAE per model (drop NaNs per column)
        for col, _ in MODELS:
            sub = sub_full.dropna(subset=[col])
            if sub["plant_id"].nunique() < 2:
                out += "  {:>20s}".format("-")
                continue
            m, lo, hi = cluster_bootstrap_ci(sub, col, "plant_id", B=B)
            out += "  {:>4.1f} [{:>4.1f},{:>4.1f}]".format(m, lo, hi)

        # paired diffs (only rows where both columns succeeded)
        for a, b, _ in PAIRS:
            paired = sub_full.dropna(subset=[a, b])
            if paired["plant_id"].nunique() < 2:
                out += "  {:>24s}".format("-")
                continue
            m, lo, hi = paired_cluster_bootstrap_diff(
                paired, a, b, "plant_id", B=B)
            sig = "***" if (lo > 0 or hi < 0) else "ns "
            out += "  {:+5.1f} [{:+4.1f},{:+4.1f}]{}".format(m, lo, hi, sig)
        print(out)


# ---- run all three stratifications ----
stratified_report("occlusion_bin", "Leaf occlusion (visible_pixel_ratio, Blok 10-bin)")
stratified_report("size_bin",      "Broccoli size (GT diameter)")
stratified_report("time_bin",      "Time of day (proxy for lighting)")

# ---- save the augmented table ----
out_csv = os.path.join(OUT_DIR, "sizing_table_stratified.csv")
df.to_csv(out_csv, index=False)
print(f"\nSaved augmented per-image table with stratification columns to {out_csv}")
