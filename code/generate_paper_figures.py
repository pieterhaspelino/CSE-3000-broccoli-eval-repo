"""
generate_paper_figures.py - produce the four image figures referenced in paper.tex v2.

Outputs (all saved to 05_Final_Paper/figures/):

    intro_broccoli_mask.png             - Blok test image with amodal mask overlay
    bg_amodal_vs_visible.png            - same image, visible vs amodal masks side by side
    method_perturbation_severities.png  - 2x3 grid: motion_blur and wet_sunny at s0/s3/s5
    method_lar_cameras.png              - 2x2 grid: one representative frame per LAR camera

The intro and amodal-vs-visible figures use Blok's published GT masks (visible
and amodal) rather than predictions from a segmentation model, so that the
illustration is dataset-grounded and reproducible.

Run:
    python 04_Experiments/scripts/generate_paper_figures.py
"""
from __future__ import annotations
import os, sys, glob
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.normpath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_HERE, "..", "lib"))
from load_gt_masks import BlokGTLoader

DATA = os.path.join(_PROJECT, "09_Models_and_Data")
BLOK_RGB = os.path.join(DATA, "blok_2021_dataset", "rgbd_images")
BLOK_ANN = os.path.join(DATA, "blok_2021_dataset", "annotations.zip")
PERTURB  = os.path.join(DATA, "blok_perturbed")
LAR_BASE = os.path.join(DATA, "lar_broccoli_subset", "archive")
OUT      = os.path.join(_PROJECT, "05_Final_Paper", "figures")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------
# Pick a representative test image: high visible-pixel ratio so masks are clear.
# ---------------------------------------------------------------------------
def pick_blok_image() -> str:
    """Return the filename of a Blok test image that exists in BOTH the clean
    rgbd_images folder AND the perturbed folders so the severity figure works.
    """
    perturb_dir = os.path.join(PERTURB, "motion_blur_s3_k7_a0")
    if not os.path.isdir(perturb_dir):
        return sorted(f for f in os.listdir(BLOK_RGB) if "_rgb_" in f and f.endswith(".png"))[0]
    in_perturbed = set(os.listdir(perturb_dir))
    in_clean     = set(os.listdir(BLOK_RGB))
    common       = sorted(in_perturbed & in_clean)
    # prefer a known-clean head with high visible-pixel ratio if present
    preferred = [
        "20200713_122130168290_plant1048_rgb_trigger002.png",
        "20200713_133451353528_plant1083_rgb_trigger004.png",
        "20200713_104101433810_plant1008_rgb_trigger001.png",
    ]
    for p in preferred:
        if p in common:
            return p
    return common[0] if common else sorted(in_clean)[0]


# ---------------------------------------------------------------------------
# Figure 1 - intro broccoli with mask overlay
# ---------------------------------------------------------------------------
def fig_intro_broccoli_mask(fname: str):
    print(f"\n[intro] using {fname}")
    img = cv2.imread(os.path.join(BLOK_RGB, fname))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gt = BlokGTLoader(annotations_zip=BLOK_ANN)
    try:
        _, gt_amo = gt.get_masks(fname)
    except (KeyError, FileNotFoundError):
        gt_amo = None

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(img)
    if gt_amo is not None:
        # yellow overlay for the amodal mask
        overlay = np.zeros((*img.shape[:2], 4), dtype=float)
        overlay[gt_amo] = [1.0, 0.85, 0.0, 0.4]
        ax.imshow(overlay)
        # outline
        contours, _ = cv2.findContours(gt_amo.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color="#ffaa00", linewidth=2.0)
    ax.set_axis_off()
    plt.tight_layout(pad=0)
    out = os.path.join(OUT, "intro_broccoli_mask.png")
    plt.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
# Figure 2 - amodal vs visible mask, side by side
# ---------------------------------------------------------------------------
def fig_amodal_vs_visible(fname: str):
    print(f"\n[amodal vs visible] using {fname}")
    img = cv2.imread(os.path.join(BLOK_RGB, fname))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gt = BlokGTLoader(annotations_zip=BLOK_ANN)
    try:
        gt_vis, gt_amo = gt.get_masks(fname)
    except (KeyError, FileNotFoundError):
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, mask, title, colour in [
        (axes[0], gt_vis, "Visible mask", "#2ca02c"),
        (axes[1], gt_amo, "Amodal mask",  "#d62728"),
    ]:
        ax.imshow(img)
        overlay = np.zeros((*img.shape[:2], 4), dtype=float)
        rgb = matplotlib.colors.to_rgb(colour)
        overlay[mask] = [*rgb, 0.4]
        ax.imshow(overlay)
        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color=colour, linewidth=2.0)
        ax.set_title(title, fontsize=14)
        ax.set_axis_off()
    plt.tight_layout()
    out = os.path.join(OUT, "bg_amodal_vs_visible.png")
    plt.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
# Figure 3 - perturbation severity examples
# ---------------------------------------------------------------------------
def fig_perturbation_severities(fname: str):
    print(f"\n[perturbations] using {fname}")
    clean = cv2.imread(os.path.join(BLOK_RGB, fname))
    if clean is None:
        print(f"  ! clean image missing: {fname}")
        return
    clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

    panels = [
        ("Clean",        clean),
        ("Blur $s_3$",   None),
        ("Blur $s_5$",   None),
        ("Clean",        clean),
        ("Wet+sunny $s_3$", None),
        ("Wet+sunny $s_5$", None),
    ]

    # locate motion_blur folders s3, s5
    blur_dirs = sorted(glob.glob(os.path.join(PERTURB, "motion_blur_s*")))
    wet_dirs  = sorted(glob.glob(os.path.join(PERTURB, "wet_sunny_s*")))
    def find_in(dirs, sev: str):
        for d in dirs:
            if sev in os.path.basename(d):
                p = os.path.join(d, fname)
                if os.path.exists(p):
                    img = cv2.imread(p)
                    if img is not None:
                        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    panels[1] = ("Motion blur $s_3$", find_in(blur_dirs, "s3"))
    panels[2] = ("Motion blur $s_5$", find_in(blur_dirs, "s5"))
    panels[4] = ("Wet+sunny $s_3$",   find_in(wet_dirs, "s3"))
    panels[5] = ("Wet+sunny $s_5$",   find_in(wet_dirs, "s5"))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (title, img) in zip(axes.flatten(), panels):
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "(missing)", ha="center", va="center",
                    transform=ax.transAxes)
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    plt.tight_layout()
    out = os.path.join(OUT, "method_perturbation_severities.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
# Figure 4 - one representative frame per LAR camera
# ---------------------------------------------------------------------------
def fig_lar_cameras():
    print(f"\n[LAR cameras]")
    # (camera_name, subfolder, exact filename picked by hand for the paper)
    cameras = [
        ("RealSense_A", "RealSense A Images LAR Broccoli Dataset/RealSense RGB Annotation Images A", "RS_A_frame_000662.PNG"),
        ("RealSense_B", "RealSense B Images LAR Broccoli Dataset/RealSense RGB Annotation Images B", "RS_B_frame_000174.PNG"),
        ("Logitech",    "Logitech Camera Images LAR Broccoli Dataset/Logitech Camera Backwards Images", "LG_frame_000828.PNG"),
        ("ZED-2",       "Z2_images_LAR_Broccoli_Dataset/Z2B2_images", "Z2_frame_000072.PNG"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (cam, subdir, filename) in zip(axes.flatten(), cameras):
        path = os.path.join(LAR_BASE, subdir, filename)
        img = cv2.imread(path)
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.text(0.5, 0.5, f"(missing {filename})",
                    ha="center", va="center", transform=ax.transAxes)
            print(f"  ! missing: {path}")
        ax.set_title(cam, fontsize=14)
        ax.set_axis_off()
    plt.tight_layout()
    out = os.path.join(OUT, "method_lar_cameras.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fname = pick_blok_image()
    fig_intro_broccoli_mask(fname)
    fig_amodal_vs_visible(fname)
    fig_perturbation_severities(fname)
    fig_lar_cameras()
    print("\nDone.")
