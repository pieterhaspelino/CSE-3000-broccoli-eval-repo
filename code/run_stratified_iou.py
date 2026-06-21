"""
run_stratified_iou.py - stratified mean IoU with cluster bootstrap CIs.

Reads the per-image table written by run_yolo_seg_iou.py (Christofi YOLO +
baseline YOLO segmentation IoUs vs Blok's GT visible and amodal masks) and
bootstraps mean IoU within bins of the same three stratification axes as
run_stratified_mae.py:

    1. Leaf occlusion - Blok's 10-bin convention on visible_pixel_ratio
    2. Broccoli size - small (<100 mm), medium (100-150 mm), large (>150 mm)
    3. Time of day - morning (<11h), midday (11-13h), afternoon (>=14h)

Direction convention for paired diffs:
    Higher IoU is better, so a positive paired diff (A - B > 0) means model A
    is better than model B in that bin. (Opposite sign convention to the MAE
    script, which reports negative-is-better.)

Output:
    sizing_table_iou_stratified.csv  (per-image table augmented with bin columns)
    Plus printed stratified report.

Usage (Mac):
    python3 04_Experiments/scripts/run_stratified_iou.py
"""
from __future__ import annotations
import os, sys, zipfile, io
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "lib"))
sys.path.insert(0, "/content")
from evaluator import cluster_bootstrap_ci, paired_cluster_bootstrap_diff

# ---- locate data files ----
# Prefer the multimodel CSV from run_iou_full.py (DATASET="blok_test"), which
# has columns for MRCNN, ORCNN, Christofi, Baseline plus Mateijsen detection
# flag. Fall back to the YOLO-only CSV from run_yolo_seg_iou.py if the
# multimodel run hasn't been done yet.
if os.path.exists("/content/drive/MyDrive/Broccoli"):
    BASE     = "/content/drive/MyDrive/Broccoli"
    MULTI    = f"{BASE}/results/blok_test_iou_multimodel.csv"
    LEGACY   = f"{BASE}/results/yolo_seg_iou.csv"
    IOU_CSV  = MULTI if os.path.exists(MULTI) else LEGACY
    GT_CSV   = f"{BASE}/Blok_Data/ground_truth_measurements/groundtruth_measurements_broccoli.csv"
    GT_ZIP   = f"{BASE}/Blok_Data/ground_truth_measurements.zip"
    OUT_DIR  = f"{BASE}/results"
else:
    _PROJECT = os.path.normpath(os.path.join(_HERE, "..", ".."))
    MULTI    = os.path.join(_PROJECT, "04_Experiments", "results", "blok_test_iou_multimodel.csv")
    LEGACY   = os.path.join(_PROJECT, "04_Experiments", "results", "yolo_seg_iou.csv")
    IOU_CSV  = MULTI if os.path.exists(MULTI) else LEGACY
    GT_CSV   = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset",
                            "ground_truth_measurements", "groundtruth_measurements_broccoli.csv")
    GT_ZIP   = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset",
                            "ground_truth_measurements.zip")
    OUT_DIR  = os.path.join(_PROJECT, "04_Experiments", "results")

B = 10000  # bootstrap resamples per bin


def load_gt_measurements():
    if os.path.exists(GT_CSV):
        return pd.read_csv(GT_CSV)
    if os.path.exists(GT_ZIP):
        with zipfile.ZipFile(GT_ZIP) as z:
            for name in z.namelist():
                if name.endswith("groundtruth_measurements_broccoli.csv"):
                    with z.open(name) as f:
                        return pd.read_csv(io.BytesIO(f.read()))
    raise FileNotFoundError(f"GT not found at {GT_CSV} or {GT_ZIP}")


# ---- load ----
print(f"Reading IoU table: {IOU_CSV}")
df = pd.read_csv(IOU_CSV)
print(f"  → {len(df)} rows, {df['plant_id'].nunique()} plants")

# visible_ratio: the IoU CSV already has visible_pixel_ratio; fall back to GT if missing.
gt = load_gt_measurements().set_index("image_name")
df["visible_ratio"] = df.get("visible_pixel_ratio", pd.Series(np.nan, index=df.index)).fillna(
    df["filename"].map(gt["visible_pixel_ratio"])
)


# ---- derive stratification columns ----
df["occlusion_bin"] = pd.cut(
    df["visible_ratio"],
    bins=[i / 10 for i in range(11)],
    labels=[f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)],
    include_lowest=True,
)
df["size_bin"] = pd.cut(
    df["gt_diameter_mm"],
    bins=[0, 100, 150, 9999],
    labels=["small (<100mm)", "medium (100-150mm)", "large (>150mm)"],
)


def hour_from_filename(fname: str) -> int:
    try:
        return int(fname.split("_")[1][:2])
    except Exception:
        return -1


df["hour"] = df["filename"].apply(hour_from_filename)
df["time_bin"] = pd.cut(
    df["hour"],
    bins=[-1, 10, 13, 24],
    labels=["morning (<11h)", "midday (11-13h)", "afternoon (>=14h)"],
)


# ---- auto-detect IoU columns ----
ALL_IOU_COLS = [
    ("mrcnn_iou_visible",     "MRCNN/vis    "),
    ("mrcnn_iou_amodal",      "MRCNN/amo    "),
    ("orcnn_iou_visible",     "ORCNN/vis    "),
    ("orcnn_iou_amodal",      "ORCNN/amo    "),
    ("christofi_iou_visible", "Christofi/vis"),
    ("christofi_iou_amodal",  "Christofi/amo"),
    ("baseline_iou_visible",  "Baseline/vis "),
    ("baseline_iou_amodal",   "Baseline/amo "),
]
IOU_COLS = [(c, n) for c, n in ALL_IOU_COLS if c in df.columns]
print(f"IoU columns detected: {[n.strip() for _, n in IOU_COLS]}")

# Within-family pairwise diffs (positive = first model better). Compare
# models trained on the same annotation convention, scored against that
# convention. Cross-target diffs are deliberately omitted because they
# conflate training-target choice with model quality (see paper §IV.B).
ALL_PAIRS = [
    # Visible-mask family: both models trained on visible labels, both
    # scored against Blok's visible GT.
    ("mrcnn_iou_visible",     "baseline_iou_visible",  "MRCNN/vis  - Baseline/vis "),
    # Amodal-mask family: both models trained on amodal labels, both
    # scored against Blok's amodal GT.
    ("orcnn_iou_amodal",      "christofi_iou_amodal",  "ORCNN/amo  - Christofi/amo"),
    # Within-model amo-vs-vis (same predicted mask, two ground truths) for
    # the amodal-trained models: shows whether the model's prediction
    # extrapolates into occluded regions (positive at heavy occlusion)
    # or collapses to visible-shape (negative at low occlusion).
    ("christofi_iou_amodal",  "christofi_iou_visible", "Christofi: amo - vis     "),
    ("orcnn_iou_amodal",      "orcnn_iou_visible",     "ORCNN:     amo - vis     "),
]
PAIRS = [(a, b, label) for a, b, label in ALL_PAIRS
         if a in df.columns and b in df.columns]
print(f"Paired diffs to compute: {[label.strip() for _, _, label in PAIRS]}")

# Mateijsen contributes detection-rate only; track separately.
HAS_MATEIJSEN_DET = "mateijsen_detected" in df.columns


# ---- helper: one stratified report ----
def stratified_report(strat_col: str, title: str):
    print(f"\n=== {title} ===")
    header = "{:>22s}  {:>4s}  {:>6s}".format("bin", "n", "plants")
    for _, name in IOU_COLS:
        header += "  {:>22s}".format(name + " IoU (95% CI)")
    for _, _, label in PAIRS:
        header += "  {:>28s}".format(label + " (95% CI)")
    print(header)

    for bin_value in sorted(df[strat_col].dropna().unique(), key=lambda b: str(b)):
        sub_full = df[df[strat_col] == bin_value]
        if sub_full["plant_id"].nunique() < 2:
            continue
        out = "{:>22s}".format(str(bin_value))
        out += "  {:>4d}".format(len(sub_full))
        out += "  {:>6d}".format(sub_full["plant_id"].nunique())

        for col, _ in IOU_COLS:
            sub = sub_full.dropna(subset=[col])
            if sub["plant_id"].nunique() < 2:
                out += "  {:>22s}".format("-")
                continue
            m, lo, hi = cluster_bootstrap_ci(sub, col, "plant_id", B=B)
            out += "  {:>5.2f} [{:>5.2f},{:>5.2f}]".format(m, lo, hi)

        for a, b, _ in PAIRS:
            paired = sub_full.dropna(subset=[a, b])
            if paired["plant_id"].nunique() < 2:
                out += "  {:>28s}".format("-")
                continue
            m, lo, hi = paired_cluster_bootstrap_diff(paired, a, b, "plant_id", B=B)
            # Higher IoU is better → positive diff means A beats B.
            sig = "***" if (lo > 0 or hi < 0) else "ns "
            out += "  {:+5.2f} [{:+5.2f},{:+5.2f}]{}".format(m, lo, hi, sig)
        print(out)


# ---- print marginal IoUs first as a sanity check ----
print("\n=== Marginal mean IoU per model x GT (cluster bootstrap CIs) ===")
print("{:>26s}  {:>5s}  {:>6s}  {:>22s}".format("model/GT", "n", "plants", "IoU (95% CI)"))
for col, name in IOU_COLS:
    sub = df.dropna(subset=[col])
    if sub["plant_id"].nunique() < 2:
        print(f"  {name}: insufficient data")
        continue
    m, lo, hi = cluster_bootstrap_ci(sub, col, "plant_id", B=B)
    print("  {:<24s}  {:>5d}  {:>6d}  {:>5.3f} [{:>5.3f},{:>5.3f}]".format(
        name, len(sub), sub["plant_id"].nunique(), m, lo, hi))


# ---- run all three stratifications ----
stratified_report("occlusion_bin", "Leaf occlusion (visible_pixel_ratio, Blok 10-bin)")
stratified_report("size_bin",      "Broccoli size (GT diameter)")
stratified_report("time_bin",      "Time of day (proxy for lighting)")


# ---- Mateijsen detection rate stratified (no IoU contribution) ------------
if HAS_MATEIJSEN_DET:
    print("\n=== Mateijsen detection rate per stratification axis ===")
    print("    (Mateijsen produces bounding boxes, not masks - IoU N/A; we report")
    print("     per-bin detection rate as the consistency signal for this model.)")
    for strat_col, title in [("occlusion_bin", "Leaf occlusion"),
                             ("size_bin",      "Broccoli size"),
                             ("time_bin",      "Time of day")]:
        print(f"\n  --- {title} ---")
        print("  {:>22s}  {:>4s}  {:>6s}  {:>11s}".format(
            "bin", "n", "plants", "det rate"))
        for bin_value in sorted(df[strat_col].dropna().unique(), key=str):
            sub = df[df[strat_col] == bin_value]
            if sub["plant_id"].nunique() < 2:
                continue
            rate = float(sub["mateijsen_detected"].mean())
            print("  {:>22s}  {:>4d}  {:>6d}  {:>10.1%}".format(
                str(bin_value), len(sub), sub["plant_id"].nunique(), rate))


# ---- save the augmented table ----
out_csv = os.path.join(OUT_DIR, "sizing_table_iou_stratified.csv")
df.to_csv(out_csv, index=False)
print(f"\nSaved augmented per-image IoU table with stratification columns to {out_csv}")
