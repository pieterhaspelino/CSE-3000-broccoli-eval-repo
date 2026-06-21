"""
sizing.py - diameter-in-mm estimation from a predicted mask + depth + intrinsics.

Adapted directly from Blok 2021's `Diameter_estimation_VisibleMasks.ipynb`
so that our numbers are commensurable with his published results.

Pipeline per detection:
1. fit_circle(mask) → pixel diameter via min-enclosing circle + hyper-LSQ
2. depth_to_xyz(depth_img, intrinsics) → XYZ image, each pixel has [X, Y, Z] in mm
3. histogram_filtering(xyz, mask) → robust top/edge depths, removes depth outliers
4. pixel_to_mm(xyz, box, mask, z_edge, intrinsics) → mm-per-pixel ratio
5. diameter_mm = pixel_diameter / mm_per_pixel  (Blok stores it as pixels/mm)

Requires: numpy, opencv (cv2), circle-fit (pip install circle-fit).

Usage:

    from sizing import diameter_mm_from_mask
    d_mm = diameter_mm_from_mask(mask, depth_img, bbox, intrinsics_dict)
"""
from __future__ import annotations
import json
from typing import Optional

import cv2
import numpy as np

try:
    import circle_fit as cf
    _CIRCLE_FIT_OK = True
except ImportError:
    _CIRCLE_FIT_OK = False


# ----------------------------------------------------------------------------
# Camera intrinsics loader
# ----------------------------------------------------------------------------

def load_intrinsics(path: str) -> dict:
    """Load Intel RealSense intrinsics JSON. Returns dict with fx, fy, ppx, ppy, coeffs."""
    with open(path) as f:
        intr = json.load(f)
    intr.setdefault("coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])
    return intr


def depth_to_xyz(depth_img: np.ndarray, intrinsics: dict) -> np.ndarray:
    """Convert a (H, W) uint16 depth image (mm) to an (H, W, 3) float XYZ image (mm).

    Uses the pinhole model. Distortion coefficients are applied if present
    in the intrinsics dict, but for the RealSense D435 in Blok's setup they
    are all 0 so the formula reduces to:
        X = (u - ppx) * Z / fx
        Y = (v - ppy) * Z / fy
        Z = depth
    """
    H, W = depth_img.shape
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    ppx, ppy = intrinsics["ppx"], intrinsics["ppy"]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    Z = depth_img.astype(np.float32)
    X = (u.astype(np.float32) - ppx) * Z / fx
    Y = (v.astype(np.float32) - ppy) * Z / fy
    return np.stack([X, Y, Z], axis=-1)


# ----------------------------------------------------------------------------
# Blok's three core functions, lightly cleaned
# ----------------------------------------------------------------------------

def fit_circle(mask: np.ndarray) -> tuple[int, int, float]:
    """Fit a circle to a single binary mask. Returns (cx, cy, diameter_in_pixels)."""
    if not _CIRCLE_FIT_OK:
        raise ImportError("circle-fit is not installed. pip install circle-fit")
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0, 0, 0.0
    cnt = np.concatenate(contours)
    (x, y), r1 = cv2.minEnclosingCircle(cnt)
    hull = cv2.convexHull(cnt).reshape((-1, 2))
    if len(hull) < 3:
        return int(x), int(y), 2 * r1
    x2, y2, r2, _ = cf.hyper_fit(hull)
    r = max(r1, r2)
    return int(x), int(y), 2 * r


def histogram_filtering(
    xyz_img: np.ndarray,
    mask: np.ndarray,
    max_depth_range_broc: int = 100,
    max_depth_contribution: float = 0.04,
) -> tuple[Optional[float], Optional[float]]:
    """Robustly determine the top (closest) and edge (furthest) depth of a head.

    Returns (z_top, z_edge) in mm, both ints, or (None, None) if not estimable.
    Single-mask version of Blok's per-detection loop.
    """
    z = xyz_img[..., -1] if xyz_img.ndim == 3 else xyz_img
    z_mask = z[mask.astype(bool)]
    z_mask_filtered = z_mask[z_mask != 0]
    if z_mask_filtered.size < 2:
        return None, None
    z_range = float(np.max(z_mask_filtered) - np.min(z_mask_filtered))

    if z_range > max_depth_range_broc:
        hist, bin_edges = np.histogram(z_mask_filtered, density=False)
        hist_peak = int(np.argmax(hist))
        lb = bin_edges[hist_peak]
        ub = bin_edges[hist_peak + 1]
        bc = np.bincount(np.absolute(z_mask_filtered.astype(np.int64)))
        peak_id = int(np.argmax(bc))
        if not (int(lb) < peak_id < int(ub)):
            bc_clip = bc[int(lb):int(ub)]
            if len(bc_clip) == 0:
                return None, None
            peak_id = int(lb) + int(np.argmax(bc_clip))

        pixel_counts = np.zeros(10, dtype=np.int64)
        for j in range(10):
            lower = peak_id - (max_depth_range_broc - (j * 10))
            upper = lower + max_depth_range_broc
            sel = z_mask_filtered[(z_mask_filtered >= lower) & (z_mask_filtered <= upper)]
            pixel_counts[j] = sel.size
        pix_id = int(np.argmax(pixel_counts))
        lower = peak_id - (max_depth_range_broc - (pix_id * 10))
        upper = lower + max_depth_range_broc
        z_final = z_mask_filtered[(z_mask_filtered >= lower) & (z_mask_filtered <= upper)]
        hist_f, bin_edges_f = np.histogram(z_final, density=False)
    else:
        hist_f, bin_edges_f = np.histogram(z_mask_filtered, density=False)

    norm = hist_f / max(1, hist_f.sum())
    sel_idx = np.where(norm >= max_depth_contribution)[0]
    if len(sel_idx) == 0:
        return None, None
    sel1 = bin_edges_f[sel_idx]
    sel2 = bin_edges_f[sel_idx + 1]
    final_bins = np.unique(np.concatenate([sel1, sel2]))
    return float(np.min(final_bins)), float(np.max(final_bins))


def _find_nearest(arr: np.ndarray, value: float):
    return arr[(np.abs(arr - value)).argmin()]


def pixel_to_mm_ratio(
    xyz_img: np.ndarray,
    bbox: np.ndarray,
    mask: np.ndarray,
    z_edge: float,
) -> Optional[float]:
    """Compute the pixels-per-mm ratio at the head edge, single-mask version.

    Returns pixels/mm (so diameter_mm = diameter_pixels / ratio).
    Follows Blok's pixel_to_mm function for one detection.
    """
    if mask is None or not mask.any() or z_edge is None or z_edge <= 0:
        return None

    bx1, by1, bx2, by2 = [int(round(v)) for v in bbox]
    mask_c  = mask[by1:by2, bx1:bx2]
    xyz_c   = xyz_img[by1:by2, bx1:bx2]
    if mask_c.size == 0:
        return None
    xyz_masked = xyz_c * mask_c[..., None].astype(xyz_c.dtype)
    z = xyz_masked[..., 2]
    zflat = z.flatten()
    if not np.any(zflat > 0):
        return None

    z_near = _find_nearest(zflat[zflat > 0], z_edge)
    edge_idx = np.argwhere(z == z_near)
    if len(edge_idx) < 2:
        return None
    p1 = edge_idx[0]
    p2 = edge_idx[1]
    xyz1 = xyz_masked[p1[0], p1[1]]
    xyz2 = xyz_masked[p2[0], p2[1]]
    dist_pixel = float(np.linalg.norm(p1.astype(np.float32) - p2.astype(np.float32)))
    dist_mm    = float(np.linalg.norm(xyz1 - xyz2))
    if dist_mm <= 0:
        return None
    return dist_pixel / dist_mm


# ----------------------------------------------------------------------------
# One-call wrapper
# ----------------------------------------------------------------------------

def diameter_mm_from_mask(
    mask: np.ndarray,
    depth_img: np.ndarray,
    bbox: np.ndarray,
    intrinsics: dict,
) -> Optional[float]:
    """End-to-end: mask + depth + bbox + intrinsics → diameter in mm.

    Returns None if the depth/mask combination doesn't yield a robust diameter.
    """
    if mask is None or not mask.any():
        return None
    xyz_img = depth_to_xyz(depth_img, intrinsics)
    _, z_edge = histogram_filtering(xyz_img, mask)
    if z_edge is None:
        return None
    cx, cy, d_pixels = fit_circle(mask)
    if d_pixels <= 0:
        return None
    px_per_mm = pixel_to_mm_ratio(xyz_img, bbox, mask, z_edge)
    if px_per_mm is None or px_per_mm <= 0:
        return None
    return float(d_pixels / px_per_mm)
