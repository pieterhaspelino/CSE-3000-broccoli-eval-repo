"""
mateijsen_sizing.py - diameter-in-mm estimation from a YOLO bounding box.

Adapted directly from Mateijsen 2025's `diameter_extraction_from_bag.py` so
that our numbers are commensurable with his MSc thesis pipeline.

Pipeline per detection:
1. From the bounding box, take diameter_px = max(width, height)
2. Take median depth inside the centred 50% of the bbox, excluding zeros
3. mm-per-pixel = 0.5 * (depth_mm/fx + depth_mm/fy)   (pinhole average)
4. diameter_mm = diameter_px * mm-per-pixel

This is the *single-image* version. Mateijsen's full pipeline tracks a plant
across many frames and applies a per-track 50th-percentile filter + a global
correction factor (C_b = 0.1) before reporting a final diameter. Neither of
those is meaningful on a one-image-per-plant test set, so we use the raw
single-image diameter - exactly what the YOLOv8n + depth pipeline produces
without temporal aggregation.

Self-contained: numpy only.
"""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np


def _center_roi_depth_median(
    depth: np.ndarray,
    box: Tuple[int, int, int, int],
    shrink: float = 0.5,
) -> Optional[float]:
    """Median depth (mm) inside a centred ROI within a bounding box.

    Shrinks the bbox to `shrink` × its dimensions, then takes the median over
    non-zero pixels in that centred patch. None if the patch is empty/zero.
    """
    x1, y1, x2, y2 = box
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    cx = x1 + w // 2
    cy = y1 + h // 2
    rw = max(1, int(w * shrink))
    rh = max(1, int(h * shrink))
    x1c = max(0, cx - rw // 2)
    x2c = min(depth.shape[1], cx + rw // 2)
    y1c = max(0, cy - rh // 2)
    y2c = min(depth.shape[0], cy + rh // 2)
    roi = depth[y1c:y2c, x1c:x2c]
    if roi.size == 0:
        return None
    vals = roi[roi > 0]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def diameter_mm_from_box(
    box: Tuple[int, int, int, int],
    depth_mm: np.ndarray,
    intrinsics: dict,
) -> Optional[float]:
    """Mateijsen-style diameter in mm from a YOLO bounding box.

    Parameters
    ----------
    box : (x1, y1, x2, y2) integer corner coords of the head bbox.
    depth_mm : (H, W) uint16 depth image with values in millimetres.
    intrinsics : dict with keys 'fx', 'fy' (focal lengths in pixels).

    Returns
    -------
    diameter in millimetres (float), or None if the depth ROI is empty.
    """
    x1, y1, x2, y2 = (int(round(c)) for c in box)
    diameter_px = float(max(1, x2 - x1, y2 - y1))
    med_depth = _center_roi_depth_median(depth_mm, (x1, y1, x2, y2), shrink=0.5)
    if med_depth is None or med_depth <= 0:
        return None
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    mm_per_pixel = 0.5 * (med_depth / fx + med_depth / fy)
    return diameter_px * mm_per_pixel
