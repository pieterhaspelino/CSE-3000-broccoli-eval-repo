"""
SQ5 evaluator - per-image IoU + cluster bootstrap confidence intervals.

Two responsibilities:

1. `compute_iou(...)` and `match_predictions_to_gt(...)` produce a per-image,
   per-instance IoU table from a list of predictions and ground-truth masks.
2. `cluster_bootstrap_ci(...)` takes a per-image IoU table and returns the
   mean + 95 % CI by resampling at the plant-ID level (Varoquaux 2023 §3.1.3,
   Box 4; Bengio & Grandvalet 2004).

Usage from a Colab notebook with predictions in hand:

    from evaluator import (compute_iou, match_predictions_to_gt,
                           cluster_bootstrap_ci, plant_id_from_filename)

    # Build a per-image table: one row per image, one column per metric.
    rows = []
    for fname, pred_mask, gt_mask in dataset_iter():
        rows.append({
            "filename": fname,
            "plant_id": plant_id_from_filename(fname),
            "iou_visible": compute_iou(pred_mask, gt_mask),
        })

    import pandas as pd
    df = pd.DataFrame(rows)
    mean, lo, hi = cluster_bootstrap_ci(df, "iou_visible", "plant_id", B=10000)
    print(f"Visible IoU: {mean:.3f} (95 % CI {lo:.3f}–{hi:.3f})")

This file is meant to be self-contained - no detectron2 import - so the
bootstrap math can be tested without GPU/CPU model loading. Predictions come
from elsewhere (Colab notebook with the model) and are passed in as numpy
arrays.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# IoU and matching
# ----------------------------------------------------------------------------

def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Intersection-over-union between two boolean masks of the same shape.

    Returns 0.0 if both masks are empty (rather than NaN - easier to bootstrap).
    """
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def match_predictions_to_gt(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
) -> list[tuple[int, int, float]]:
    """Greedy IoU-based matching from predictions to ground-truths.

    Returns a list of (gt_index, pred_index, iou) tuples covering every GT.
    Unmatched GTs get pred_index = -1 and iou = 0.0. Use this to compute
    per-GT IoU and per-image mean IoU.

    Greedy matching is the standard choice for detection/segmentation
    evaluation - it matches each GT to its highest-IoU prediction. Hungarian
    would be more principled in pathological cases but in broccoli images
    with typically one head per image it makes no difference.
    """
    matches = []
    used_preds: set[int] = set()
    # Compute full IoU matrix
    if not pred_masks or not gt_masks:
        return [(g, -1, 0.0) for g in range(len(gt_masks))]
    iou_matrix = np.zeros((len(gt_masks), len(pred_masks)))
    for g, gt in enumerate(gt_masks):
        for p, pred in enumerate(pred_masks):
            iou_matrix[g, p] = compute_iou(pred, gt)
    # Greedy: highest IoU first
    while True:
        best = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
        g, p = int(best[0]), int(best[1])
        if iou_matrix[g, p] <= 0:
            break
        matches.append((g, p, float(iou_matrix[g, p])))
        used_preds.add(p)
        iou_matrix[g, :] = -1   # this GT is matched
        iou_matrix[:, p] = -1   # this prediction is used
    # Unmatched GTs
    matched_gts = {g for g, _, _ in matches}
    for g in range(len(gt_masks)):
        if g not in matched_gts:
            matches.append((g, -1, 0.0))
    return matches


# ----------------------------------------------------------------------------
# Plant-ID extraction
# ----------------------------------------------------------------------------

# Blok 2021 filenames look like:
#   20200713_103155454097_plant1005_rgb_trigger006.png
# The plant ID is the "plantNNNN" token.
_PLANT_RE = re.compile(r"plant(\d+)", re.IGNORECASE)


def plant_id_from_filename(filename: str) -> str:
    """Extract a plant-level cluster ID from an image filename.

    Tuned for Blok 2021's naming convention. For other datasets, override or
    pass plant_ids in directly.
    """
    m = _PLANT_RE.search(filename)
    if not m:
        # Fallback: treat each filename as its own cluster (degenerates to
        # naive bootstrap, which is conservative).
        return filename
    return f"plant{m.group(1)}"


# ----------------------------------------------------------------------------
# Cluster bootstrap CI
# ----------------------------------------------------------------------------

def cluster_bootstrap_ci(
    df: pd.DataFrame,
    metric_col: str,
    cluster_col: str = "plant_id",
    B: int = 10000,
    ci: float = 0.95,
    seed: int | None = 0,
    aggregator: Callable[[np.ndarray], float] = np.mean,
) -> tuple[float, float, float]:
    """Cluster bootstrap percentile CI for a per-row metric.

    Parameters
    ----------
    df : DataFrame with at least `metric_col` and `cluster_col`.
        Each row is one observation (e.g., one image). Multiple rows per
        cluster (e.g., multiple images per plant) are expected and handled
        correctly: clusters are resampled with replacement, and all rows
        within a sampled cluster are included.
    metric_col : column to bootstrap (e.g., "iou_visible").
    cluster_col : column identifying clusters to resample (e.g., "plant_id").
    B : number of bootstrap resamples.
    ci : confidence level (default 0.95 → 2.5th and 97.5th percentile).
    seed : RNG seed for reproducibility.
    aggregator : function from 1-D ndarray of per-row metric values to a
                 scalar. Default mean; pass np.median or a custom function
                 to bootstrap a different statistic.

    Returns
    -------
    (point_estimate, ci_low, ci_high)
        point_estimate is the aggregator applied to the full sample,
        ci_low and ci_high are the bootstrap percentile bounds.

    Notes
    -----
    Anchored on Varoquaux & Colliot 2023, Table 2 (bootstrap as the
    test-set sampling-variance estimator) and §3.1.3 (data-leakage
    avoidance - don't break the patient/plant grouping).
    """
    rng = np.random.default_rng(seed)

    # Pre-compute: for each cluster, the array of metric values.
    grouped = df.groupby(cluster_col)[metric_col].apply(lambda s: s.to_numpy())
    cluster_ids = grouped.index.to_numpy()
    cluster_arrays = grouped.to_numpy(dtype=object)   # array-of-arrays
    n_clusters = len(cluster_ids)

    if n_clusters < 2:
        raise ValueError(
            f"Cluster bootstrap needs >= 2 clusters; got {n_clusters}."
        )

    # Point estimate on the full sample.
    point = float(aggregator(df[metric_col].to_numpy()))

    # Bootstrap loop: each iteration resamples cluster IDs with replacement,
    # concatenates all per-row metric values from those sampled clusters,
    # and applies the aggregator.
    boot_stats = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        # np.concatenate of an array of variable-length arrays
        sample = np.concatenate(cluster_arrays[idx].tolist())
        boot_stats[b] = aggregator(sample)

    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot_stats, alpha))
    hi = float(np.quantile(boot_stats, 1.0 - alpha))
    return point, lo, hi


def paired_cluster_bootstrap_diff(
    df: pd.DataFrame,
    metric_col_a: str,
    metric_col_b: str,
    cluster_col: str = "plant_id",
    B: int = 10000,
    ci: float = 0.95,
    seed: int | None = 0,
) -> tuple[float, float, float]:
    """Paired cluster bootstrap on the per-image difference A - B.

    Use this to compare two models evaluated on the SAME images (e.g.,
    Mask R-CNN visible IoU vs ORCNN visible-head IoU). The point estimate
    is the mean of per-image differences; the CI is bootstrapped at the
    plant level so it accounts for within-plant correlation.

    Returns (mean_diff, ci_low, ci_high). If the CI excludes 0, the
    difference is statistically distinguishable from zero at the given
    confidence level.

    This is the percentile-bootstrap analogue of the paired Wilcoxon on
    a fixed test set recommended by Varoquaux 2023 - but in CI form, so
    we report effect sizes rather than just p-values.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["_diff"] = df[metric_col_a] - df[metric_col_b]
    return cluster_bootstrap_ci(
        df, "_diff", cluster_col=cluster_col, B=B, ci=ci, seed=seed
    )


# ----------------------------------------------------------------------------
# Convenience: build the per-image table from raw predictions
# ----------------------------------------------------------------------------

def build_iou_table(
    image_records: Iterable[dict],
) -> pd.DataFrame:
    """Build the per-image IoU table from a list of records.

    Each record is a dict with at least:
        "filename" : str
        "pred_visible" : np.ndarray (boolean), or None
        "pred_amodal"  : np.ndarray (boolean), or None
        "gt_visible"   : np.ndarray (boolean), or None
        "gt_amodal"    : np.ndarray (boolean), or None

    Missing masks → that IoU column is NaN for the row.
    """
    rows = []
    for rec in image_records:
        out = {"filename": rec["filename"],
               "plant_id": plant_id_from_filename(rec["filename"])}
        if rec.get("pred_visible") is not None and rec.get("gt_visible") is not None:
            out["iou_visible"] = compute_iou(rec["pred_visible"], rec["gt_visible"])
        else:
            out["iou_visible"] = np.nan
        if rec.get("pred_amodal") is not None and rec.get("gt_amodal") is not None:
            out["iou_amodal"] = compute_iou(rec["pred_amodal"], rec["gt_amodal"])
        else:
            out["iou_amodal"] = np.nan
        rows.append(out)
    return pd.DataFrame(rows)
