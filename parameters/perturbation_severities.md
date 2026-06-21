# SQ5.3 perturbation severity definitions

Two perturbation families, five severity levels each, applied to the RGB
channel of each Blok test-set image. Depth channel is left clean throughout
(see `generate_perturbed_blok.py` for the full implementation).

## Motion blur : H&D directional kernel calibrated to Hardy's Laplacian variances

| Severity | Kernel size | Angle | Calibration anchor |
|:---:|:---:|:---:|---|
| s1  | 3  | 0° (row-aligned) | clean baseline neighbourhood |
| s2  | 5  | 0° | between Hardy's ZED-2 and RealSense D435 |
| s3  | 7  | 0° | ≈ Hardy's RealSense D435 (Laplacian var 260) |
| s4  | 9  | 0° | between RealSense D435 and Logitech |
| s5  | 11 | 0° | ≈ Hardy's Logitech (Laplacian var 27) at 3.4 km/h |

Hardy's measured Laplacian variances: Logitech 27, RealSense D435 260,
ZED-2 416. The severity-to-kernel-size mapping is set so the synthetic
perturbed images have Laplacian variance matching one of these in-deployment
anchors.

## Wet-and-sunny : gamma elevation + Gaussian highlight blobs

| Severity | Gamma | Blob count | Peak intensity (0–255) |
|:---:|:---:|:---:|:---:|
| s1 | 1.15 | 3  | 60  |
| s2 | 1.35 | 7  | 105 |
| s3 | 1.55 | 12 | 150 |
| s4 | 1.80 | 17 | 185 |
| s5 | 2.05 | 22 | 220 |

Gaussian blobs are placed within the broccoli-mask region only and use a
deterministic per-severity random seed so the same image at the same severity
always produces the same perturbation.

## File layout produced by `generate_perturbed_blok.py`

```
blok_perturbed/
├── motion_blur_s1_k3_a0/    (345 PNG files, same names as Blok test split)
├── motion_blur_s2_k5_a0/
├── motion_blur_s3_k7_a0/
├── motion_blur_s4_k9_a0/
├── motion_blur_s5_k11_a0/
├── wet_sunny_s1/
├── wet_sunny_s2/
├── wet_sunny_s3/
├── wet_sunny_s4/
└── wet_sunny_s5/
```

11 folders × 345 images = 3,795 perturbed images total.
