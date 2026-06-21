"""
generate_perturbed_blok.py - generate SQ5.3 perturbed datasets.

Reads Blok's 345 test images and produces perturbed copies at five
severity levels for each of two perturbation families:

    motion_blur: directional linear kernel, fixed angle (default 0
        degrees = horizontal, approximating tractor row direction).
        Hendrycks and Dietterich-style severity-to-kernel-size mapping;
        reports per-severity Laplacian variance for Hardy-calibration
        cross-check.

    wet_sunny: joint specular-highlight + brightness elevation. Gamma
        curve brightness raise (sunny) plus N Gaussian highlight blobs
        of varying intensity placed in the upper 2/3 of the image
        (wet leaf specular reflections). Severity scales N + blob
        intensity + gamma jointly.

Each output folder mirrors the original Blok rgbd_images layout (same
filenames), so the existing inference scripts can be pointed at one of
these folders by changing BLOK_IMAGES_DIR.

Output:
    09_Models_and_Data/blok_perturbed/motion_blur_s{1..5}_k{...}_a{...}/
    09_Models_and_Data/blok_perturbed/wet_sunny_s{1..5}/
    + a CSV log: 04_Experiments/results/blok_perturbation_log.csv with
      per-severity Laplacian variance + Hardy comparison.

Run on Mac:
    conda activate broccoli
    python 04_Experiments/scripts/generate_perturbed_blok.py
"""
from __future__ import annotations
import os, sys, csv
import numpy as np
import pandas as pd
import cv2

# ---- configuration --------------------------------------------------------
KERNEL_SIZES   = {1: 3, 2: 5, 3: 7, 4: 9, 5: 11}   # severity → kernel pixels
ANGLE_DEG      = 0.0                                # 0 = horizontal (tractor row)
SOURCE_PATTERN = "_rgb_"                            # only RGB frames; skip depth
HARDY_VARIANCES = {                                 # for comparison output
    "Logitech (3.4 km/h)": 27,
    "RealSense D435 (1.2 km/h)": 260,
    "ZED-2 (1.5 km/h)": 416,
}

# ---- paths ----------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.normpath(os.path.join(_HERE, "..", ".."))
IMAGES_DIR  = os.path.join(_PROJECT, "09_Models_and_Data",
                           "blok_2021_dataset", "rgbd_images")
TEST_CSV    = os.path.join(_PROJECT, "09_Models_and_Data",
                           "blok_2021_dataset", "test.csv")
OUTPUT_BASE = os.path.join(_PROJECT, "09_Models_and_Data", "blok_perturbed")
LOG_CSV     = os.path.join(_PROJECT, "04_Experiments", "results",
                           "blok_perturbation_log.csv")


# ---- motion blur ----------------------------------------------------------
def make_motion_kernel(kernel_size: int, angle_deg: float) -> np.ndarray:
    """Create a directional motion-blur kernel.

    Builds a horizontal line in a (kernel_size, kernel_size) array, rotates
    it to angle_deg, normalises so the kernel sums to 1.
    """
    if kernel_size <= 1:
        # identity kernel
        k = np.zeros((1, 1), dtype=np.float32); k[0, 0] = 1.0
        return k
    k = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    centre = kernel_size // 2
    cv2.line(k, (0, centre), (kernel_size - 1, centre), color=1.0, thickness=1)
    M = cv2.getRotationMatrix2D((kernel_size / 2 - 0.5,
                                  kernel_size / 2 - 0.5),
                                 angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (kernel_size, kernel_size))
    s = k.sum()
    if s > 0:
        k = k / s
    return k


def apply_motion_blur(image: np.ndarray, kernel_size: int,
                      angle_deg: float = 0.0) -> np.ndarray:
    if kernel_size <= 1:
        return image
    k = make_motion_kernel(kernel_size, angle_deg)
    return cv2.filter2D(image, -1, k)


def laplacian_variance(img: np.ndarray) -> float:
    """Hardy 2024's blur quantification metric: variance of Laplacian."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ---- wet + sunny perturbation --------------------------------------------
# Joint specular-highlight (wet) + brightness elevation (sunny) mechanism.
# Gamma curve brightness elevation (direct-sun overexposure) joined with
# Gaussian highlight blobs (specular reflections from wet leaves under
# direct sunlight). Severity scales gamma, blob count, and blob intensity
# jointly so we cannot tease apart the two mechanisms - that's the point.
# Blob positions are deterministic per (severity, image) seed so the same
# input always produces the same perturbation.

WET_SUNNY_GAMMA      = {1: 1.15, 2: 1.30, 3: 1.50, 4: 1.75, 5: 2.05}
WET_SUNNY_N_BLOBS    = {1: 3,    2: 6,    3: 10,   4: 15,   5: 22}
WET_SUNNY_BLOB_PEAK  = {1: 60,   2: 90,   3: 130,  4: 170,  5: 220}


def apply_wet_sunny(image: np.ndarray, severity: int,
                    seed: int | None = None) -> np.ndarray:
    """Apply joint wet+sunny perturbation at integer severity 1..5."""
    if severity not in WET_SUNNY_GAMMA:
        raise ValueError(f"severity must be in {sorted(WET_SUNNY_GAMMA)}")
    gamma     = WET_SUNNY_GAMMA[severity]
    n_blobs   = WET_SUNNY_N_BLOBS[severity]
    blob_peak = WET_SUNNY_BLOB_PEAK[severity]

    H, W = image.shape[:2]
    # gamma-curve brightness elevation (sunny over-exposure)
    out = image.astype(np.float32)
    out = np.power(out / 255.0, 1.0 / gamma) * 255.0

    # specular highlight blobs (wet leaf reflections)
    rng = np.random.default_rng(seed if seed is not None else severity * 1000)
    for _ in range(n_blobs):
        cx    = int(rng.uniform(0, W))
        cy    = int(rng.uniform(0, 2 * H / 3))   # upper 2/3 only
        sigma = float(rng.uniform(5.0, 15.0))
        ext   = int(4 * sigma)
        x0, x1 = max(0, cx - ext), min(W, cx + ext)
        y0, y1 = max(0, cy - ext), min(H, cy + ext)
        if x1 <= x0 or y1 <= y0:
            continue
        Y, X = np.mgrid[y0:y1, x0:x1]
        blob = blob_peak * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) /
                                   (2 * sigma ** 2))
        for c in range(3):
            out[y0:y1, x0:x1, c] = np.minimum(out[y0:y1, x0:x1, c] + blob, 255)

    return np.clip(out, 0, 255).astype(np.uint8)


# ---- main -----------------------------------------------------------------
def main():
    # load test split
    print(f"Reading test split: {TEST_CSV}")
    with open(TEST_CSV) as f:
        reader = csv.reader(f); next(reader)
        test_fns = [row[0] for row in reader if row and row[0]]
    images_on_disk = set(os.listdir(IMAGES_DIR))
    test_fns = [f for f in test_fns if f in images_on_disk
                and SOURCE_PATTERN in f.lower()]
    print(f"  → {len(test_fns)} RGB test images")

    # per-severity processing
    laplacian_log = []  # rows for the variance log

    # baseline (no perturbation) for comparison
    print("\nMeasuring baseline Laplacian variance (no perturbation)...")
    baseline_vars = []
    for fname in test_fns[:50]:  # sample 50 images for speed
        img = cv2.imread(os.path.join(IMAGES_DIR, fname))
        if img is not None:
            baseline_vars.append(laplacian_variance(img))
    mean_baseline = float(np.mean(baseline_vars))
    print(f"  mean Laplacian variance (baseline, n=50): {mean_baseline:.1f}")

    # ---- motion blur family ----
    print("\n############################################################")
    print("# Generating MOTION BLUR perturbed datasets")
    print("############################################################")
    for severity, kernel_size in sorted(KERNEL_SIZES.items()):
        out_dir = os.path.join(OUTPUT_BASE,
                               f"motion_blur_s{severity}_k{kernel_size}_a{int(ANGLE_DEG)}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== motion_blur severity {severity} "
              f"(kernel={kernel_size}, angle={ANGLE_DEG}°) ===")
        print(f"  → {out_dir}")

        vars_for_severity = []
        n_copied = 0
        for i, fname in enumerate(test_fns, 1):
            src = os.path.join(IMAGES_DIR, fname)
            dst = os.path.join(out_dir, fname)
            if os.path.exists(dst):
                if i % 100 == 0:
                    print(f"  [{i:>3}/{len(test_fns)}] (cached)")
                continue
            img = cv2.imread(src)
            if img is None:
                continue
            perturbed = apply_motion_blur(img, kernel_size, ANGLE_DEG)
            cv2.imwrite(dst, perturbed)
            if len(vars_for_severity) < 50:
                vars_for_severity.append(laplacian_variance(perturbed))
            n_copied += 1
            if i <= 3 or i % 50 == 0 or i == len(test_fns):
                print(f"  [{i:>3}/{len(test_fns)}] {fname[:50]}")

        if not vars_for_severity:
            for fname in test_fns[:50]:
                img = cv2.imread(os.path.join(out_dir, fname))
                if img is not None:
                    vars_for_severity.append(laplacian_variance(img))

        mean_var = float(np.mean(vars_for_severity)) if vars_for_severity else float("nan")
        print(f"  copied: {n_copied}; mean Laplacian variance: {mean_var:.1f}")
        laplacian_log.append({
            "family":               "motion_blur",
            "severity":             severity,
            "param_kernel_size":    kernel_size,
            "param_angle_deg":      ANGLE_DEG,
            "mean_laplacian_var":   mean_var,
            "n_sampled":            len(vars_for_severity),
        })

    # ---- wet + sunny family ----
    print("\n############################################################")
    print("# Generating WET+SUNNY perturbed datasets")
    print("############################################################")
    for severity in sorted(WET_SUNNY_GAMMA.keys()):
        gamma     = WET_SUNNY_GAMMA[severity]
        n_blobs   = WET_SUNNY_N_BLOBS[severity]
        blob_peak = WET_SUNNY_BLOB_PEAK[severity]
        out_dir = os.path.join(OUTPUT_BASE, f"wet_sunny_s{severity}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== wet_sunny severity {severity} "
              f"(gamma={gamma}, n_blobs={n_blobs}, peak={blob_peak}) ===")
        print(f"  → {out_dir}")

        n_copied = 0
        for i, fname in enumerate(test_fns, 1):
            src = os.path.join(IMAGES_DIR, fname)
            dst = os.path.join(out_dir, fname)
            if os.path.exists(dst):
                if i % 100 == 0:
                    print(f"  [{i:>3}/{len(test_fns)}] (cached)")
                continue
            img = cv2.imread(src)
            if img is None:
                continue
            # deterministic seed per (severity, filename) for reproducibility
            seed = (severity * 100003) ^ (hash(fname) & 0xFFFFFFFF)
            perturbed = apply_wet_sunny(img, severity, seed=seed)
            cv2.imwrite(dst, perturbed)
            n_copied += 1
            if i <= 3 or i % 50 == 0 or i == len(test_fns):
                print(f"  [{i:>3}/{len(test_fns)}] {fname[:50]}")
        print(f"  copied: {n_copied}")
        laplacian_log.append({
            "family":               "wet_sunny",
            "severity":             severity,
            "param_gamma":          gamma,
            "param_n_blobs":        n_blobs,
            "param_blob_peak":      blob_peak,
            "mean_laplacian_var":   float("nan"),
            "n_sampled":            0,
        })

    # save the variance log
    os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)
    pd.DataFrame(laplacian_log).to_csv(LOG_CSV, index=False)
    print(f"\nSaved Laplacian-variance log → {LOG_CSV}")

    # Hardy comparison (only for motion_blur - wet_sunny doesn't define Laplacian)
    print("\n=== Hardy 2024 reference values ===")
    for label, hardy_var in HARDY_VARIANCES.items():
        deltas = [(abs(row["mean_laplacian_var"] - hardy_var), row)
                  for row in laplacian_log
                  if row.get("family") == "motion_blur"
                  and not np.isnan(row["mean_laplacian_var"])]
        if deltas:
            closest = min(deltas, key=lambda t: t[0])[1]
            print(f"  Hardy {label:<28s} variance={hardy_var:>4}  →  "
                  f"closest motion_blur severity {closest['severity']} "
                  f"(kernel={closest['param_kernel_size']}, "
                  f"variance={closest['mean_laplacian_var']:.1f})")
    print(f"\nBaseline (no perturbation) mean Laplacian variance: {mean_baseline:.1f}")
    print("\nIf no synthetic severity matches a Hardy target, edit KERNEL_SIZES")
    print("at the top of the script and re-run; cached frames will be skipped.")


if __name__ == "__main__":
    main()
