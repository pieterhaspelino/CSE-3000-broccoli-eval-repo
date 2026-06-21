"""
analyse_lar_and_perturbations.py - paper-table generation for SQ5.3.

Two analyses, both with cluster bootstrap 95% CIs:

(1) LAR per-camera marginal IoU. For each (model, camera) computes the
    mean IoU vs visible GT on rows where the model detected, with
    CIs clustered on track_id (Hardy's per-camera plant ID).

    Output: results/lar_per_camera_iou_with_ci.csv + readable txt.

(2) Perturbation sweep summaries. For each (perturbation_family, severity,
    model) computes detection rate, mean IoU vs visible GT, mean IoU
    vs amodal GT, mean diameter MAE - all with CIs clustered on plant_id.

    Output: results/blok_perturbation_summary_with_ci.csv + readable txt.

The "nice tables" are written as both .csv (for further analysis) and .txt
(for paper drafting / quick review).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

# ---- lib path ----
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "lib"))
from evaluator import cluster_bootstrap_ci

# ---- paths ----
_PROJECT = os.path.normpath(os.path.join(_HERE, "..", ".."))
RESULTS  = os.path.join(_PROJECT, "04_Experiments", "results")

LAR_CSV  = os.path.join(RESULTS, "lar_iou_multimodel (1).csv")
PERT_CSV = os.path.join(RESULTS, "blok_perturbation_sweep.csv")

OUT_LAR_CSV  = os.path.join(RESULTS, "lar_per_camera_iou_with_ci.csv")
OUT_LAR_TXT  = os.path.join(RESULTS, "lar_per_camera_iou_with_ci.txt")
OUT_PERT_CSV = os.path.join(RESULTS, "blok_perturbation_summary_with_ci.csv")
OUT_PERT_TXT = os.path.join(RESULTS, "blok_perturbation_summary_with_ci.txt")

B = 5000


# ----------------------------------------------------------------------------
# (1) LAR per-camera marginal IoU
# ----------------------------------------------------------------------------
def run_lar():
    print(f"Reading {LAR_CSV}")
    df = pd.read_csv(LAR_CSV)
    cameras = sorted(df["camera"].unique())
    MODELS = [
        ("MRCNN",     "mrcnn_detected",     "mrcnn_iou_visible"),
        ("ORCNN",     "orcnn_detected",     "orcnn_iou_visible"),
        ("Christofi", "christofi_detected", "christofi_iou_visible"),
        ("Baseline",  "baseline_detected",  "baseline_iou_visible"),
    ]

    rows = []
    for cam in cameras:
        sub_cam = df[df["camera"] == cam]
        n_tracks = sub_cam["track_id"].nunique()
        for model, det_col, iou_col in MODELS:
            sub = sub_cam.dropna(subset=[iou_col])
            n_det = len(sub)
            det_rate = sub_cam[det_col].mean() if det_col in sub_cam.columns else np.nan
            if sub["track_id"].nunique() < 2:
                rows.append(dict(camera=cam, model=model, n_total=len(sub_cam),
                                 n_detected=n_det, n_tracks=n_tracks,
                                 detection_rate=det_rate, iou_mean=np.nan,
                                 iou_lo=np.nan, iou_hi=np.nan))
                continue
            m, lo, hi = cluster_bootstrap_ci(sub, iou_col, "track_id", B=B)
            rows.append(dict(camera=cam, model=model, n_total=len(sub_cam),
                             n_detected=n_det, n_tracks=n_tracks,
                             detection_rate=det_rate, iou_mean=m,
                             iou_lo=lo, iou_hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_LAR_CSV, index=False)

    # readable text table
    lines = []
    lines.append("LAR per-camera marginal IoU vs visible GT (95% cluster bootstrap CI, clustered on track_id)\n")
    lines.append("Notes: Hardy LAR has visible-mask GT only. ORCNN/Christofi predictions are AMODAL")
    lines.append("by design, so their IoU vs visible GT is bounded by the head's visible-pixel ratio")
    lines.append("(see §V-B in paper) and is NOT a defensible amodal mask-quality number on this dataset.")
    lines.append("Detection rate is over all frames; IoU is over detected frames only.\n")
    header = f"{'camera':<14} {'model':<10} {'n_tot':>5} {'n_det':>5} {'tracks':>6} {'detection':>10} {'IoU mean [95% CI]':>26}"
    lines.append(header)
    lines.append("-" * len(header))
    for cam in cameras:
        for model in [m for m, _, _ in MODELS]:
            r = out[(out["camera"] == cam) & (out["model"] == model)].iloc[0]
            if np.isnan(r["iou_mean"]):
                iou_str = "  insufficient detections"
            else:
                iou_str = f"{r['iou_mean']:.3f} [{r['iou_lo']:.3f}, {r['iou_hi']:.3f}]"
            lines.append(
                f"{r['camera']:<14} {r['model']:<10} "
                f"{int(r['n_total']):>5} {int(r['n_detected']):>5} {int(r['n_tracks']):>6} "
                f"{r['detection_rate']*100:>9.1f}%  {iou_str:>26}")
        lines.append("")

    with open(OUT_LAR_TXT, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved {OUT_LAR_CSV}")
    print(f"Saved {OUT_LAR_TXT}")
    print()
    for ln in lines:
        print(ln)


# ----------------------------------------------------------------------------
# (2) Perturbation sweep summaries
# ----------------------------------------------------------------------------
def parse_family_severity(label: str):
    """blok_perturbation_sweep folder labels -> (family, severity_index)."""
    if label == "baseline_s0":
        return "baseline", 0
    if label.startswith("motion_blur_"):
        sev = int(label.split("_")[2][1:])  # "s3" -> 3
        return "motion_blur", sev
    if label.startswith("wet_sunny_"):
        sev = int(label.split("_")[2][1:])
        return "wet_sunny", sev
    return "other", -1


def run_perturbation():
    print(f"\nReading {PERT_CSV}")
    df = pd.read_csv(PERT_CSV)
    fams_sevs = df["severity"].apply(parse_family_severity)
    df["family"]      = fams_sevs.apply(lambda x: x[0])
    df["sev_index"]   = fams_sevs.apply(lambda x: x[1])

    MODELS = [
        ("MRCNN",     "mrcnn_detected",     "mrcnn_iou_visible", "mrcnn_iou_amodal",     "mrcnn_diameter_mm"),
        ("ORCNN",     "orcnn_detected",     "orcnn_iou_visible", "orcnn_iou_amodal",     "orcnn_diameter_mm"),
        ("Christofi", "christofi_detected", "christofi_iou_visible", "christofi_iou_amodal", None),
        ("Baseline",  "baseline_detected",  "baseline_iou_visible", "baseline_iou_amodal",  None),
        ("Mateijsen", "mateijsen_detected", None, None, None),
    ]

    def maybe_ci(sub, col, cluster_col="plant_id"):
        if col is None or col not in sub.columns:
            return (np.nan, np.nan, np.nan, 0)
        s = sub.dropna(subset=[col])
        if s["plant_id"].nunique() < 2:
            return (np.nan, np.nan, np.nan, len(s))
        m, lo, hi = cluster_bootstrap_ci(s, col, cluster_col, B=B)
        return (m, lo, hi, len(s))

    rows = []
    for (fam, sev), grp in df.groupby(["family", "sev_index"], sort=True):
        n_imgs = len(grp)
        n_plants = grp["plant_id"].nunique()
        for model, det_col, vis_col, amo_col, dia_col in MODELS:
            det_rate = grp[det_col].mean() if det_col in grp.columns else np.nan
            vis_m, vis_lo, vis_hi, vis_n = maybe_ci(grp, vis_col)
            amo_m, amo_lo, amo_hi, amo_n = maybe_ci(grp, amo_col)
            # diameter MAE: bootstrap mean of |pred - gt|
            if dia_col is not None and dia_col in grp.columns:
                tmp = grp.dropna(subset=[dia_col, "gt_diameter_mm"]).copy()
                tmp["abs_err"] = (tmp[dia_col] - tmp["gt_diameter_mm"]).abs()
                if tmp["plant_id"].nunique() >= 2:
                    dm, dlo, dhi = cluster_bootstrap_ci(tmp, "abs_err", "plant_id", B=B)
                    dia_n = len(tmp)
                else:
                    dm, dlo, dhi, dia_n = (np.nan, np.nan, np.nan, len(tmp))
            else:
                dm, dlo, dhi, dia_n = (np.nan, np.nan, np.nan, 0)
            rows.append(dict(
                family=fam, severity=sev, model=model,
                n_imgs=n_imgs, n_plants=n_plants, n_detected=vis_n,
                detection_rate=det_rate,
                iou_visible_mean=vis_m, iou_visible_lo=vis_lo, iou_visible_hi=vis_hi,
                iou_amodal_mean=amo_m,  iou_amodal_lo=amo_lo,  iou_amodal_hi=amo_hi,
                diameter_mae_mm=dm, diameter_mae_lo=dlo, diameter_mae_hi=dhi,
                diameter_n=dia_n,
            ))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PERT_CSV, index=False)

    # readable text table - one block per family
    lines = []
    lines.append("Blok-test perturbation sweep - per-(family, severity, model) summaries with 95% cluster bootstrap CIs")
    lines.append("Notes:")
    lines.append("  - Detection rate: over all 345 test images per severity.")
    lines.append("  - IoU columns: mean over detected frames only, clustered on plant_id.")
    lines.append("  - Diameter MAE: only computed for MRCNN/ORCNN (mask-fitted-circle sizing).")
    lines.append("  - Baseline is COCO-pretrained YOLO; predictions are visible-mask-like,")
    lines.append("    so its IoU vs amodal GT is the cross-target case (see §V-B).")
    lines.append("")

    def family_block(family_name: str):
        lines.append("=" * 110)
        lines.append(f" FAMILY: {family_name.upper()}")
        lines.append("=" * 110)
        sevs = sorted(out[out["family"] == family_name]["severity"].unique())
        for sev in sevs:
            sub = out[(out["family"] == family_name) & (out["severity"] == sev)]
            n_imgs   = int(sub["n_imgs"].iloc[0])
            n_plants = int(sub["n_plants"].iloc[0])
            lines.append(f"\n--- severity {sev}   (n_imgs={n_imgs}, n_plants={n_plants}) ---")
            header = f"{'model':<10}  {'det':>7}  {'IoU-vis':>22}  {'IoU-amo':>22}  {'diam MAE (mm)':>22}  n_det"
            lines.append(header)
            lines.append("-" * (len(header) + 7))
            for _, r in sub.iterrows():
                det_str = f"{r['detection_rate']*100:>6.1f}%"
                def fmt(m, lo, hi):
                    if np.isnan(m):
                        return "                    -"
                    return f"{m:>6.3f} [{lo:>6.3f},{hi:>6.3f}]"
                def fmt_mae(m, lo, hi):
                    if np.isnan(m):
                        return "                     -"
                    return f"{m:>6.2f} [{lo:>6.2f},{hi:>6.2f}]"
                lines.append(
                    f"{r['model']:<10}  {det_str}  {fmt(r['iou_visible_mean'], r['iou_visible_lo'], r['iou_visible_hi']):>22}  "
                    f"{fmt(r['iou_amodal_mean'],  r['iou_amodal_lo'],  r['iou_amodal_hi']):>22}  "
                    f"{fmt_mae(r['diameter_mae_mm'], r['diameter_mae_lo'], r['diameter_mae_hi']):>22}  "
                    f"{int(r['n_detected'])}")
        lines.append("")

    for fam in ["baseline", "motion_blur", "wet_sunny"]:
        if (out["family"] == fam).any():
            family_block(fam)

    with open(OUT_PERT_TXT, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved {OUT_PERT_CSV}")
    print(f"Saved {OUT_PERT_TXT}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    run_lar()
    run_perturbation()
