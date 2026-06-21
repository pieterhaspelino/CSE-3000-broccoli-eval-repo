# An Evaluation Template for Broccoli Head Segmentation: release repository

Companion repository for the CSE3000 Research Project paper *An Evaluation
Template for Broccoli Head Segmentation: Stratification and Robustness in
the Context of Deployment Use Cases* (TU Delft, 2026).

The repository contains every script that produced a number in the paper,
the exact parameter values used (perturbation severity-to-kernel mappings,
ε grid, bootstrap iteration counts, MoSCoW grid), the output CSVs each
table and figure is derived from, the figures included in the paper, and
the AI-use disclosure log.

## Folder layout

```
paper_release/
├── README.md                              this file
├── ai_use_log.md                          responsible-research LLM disclosure
├── code/
│   ├── lib/                               pure helpers, no I/O side effects
│   │   ├── evaluator.py                   IoU, GT matching, cluster bootstrap
│   │   ├── sizing.py                      diameter-from-mask+depth (Blok pipeline)
│   │   ├── mateijsen_sizing.py            diameter-from-bbox (Mateijsen pipeline)
│   │   ├── load_gt_masks.py               Blok visible+amodal GT loader
│   │   └── load_lar_masks.py              Hardy LAR visible-only GT loader
│   ├── generate_perturbed_blok.py         create motion-blur + wet-and-sunny datasets
│   ├── run_iou_full.py                    five-model IoU + detection on Blok and LAR
│   ├── run_perturbation_sweep.py          per-(severity, model) eval on perturbed Blok
│   ├── run_stratified_mae.py              stratified diameter MAE with cluster bootstrap
│   ├── run_stratified_iou.py              stratified IoU with cluster bootstrap
│   ├── run_sq54_training_noise_sweep.py   RQ4 ε-sweep on Mateijsen's MLP
│   ├── analyse_lar_and_perturbations.py   per-camera + per-severity CIs into tables
│   ├── generate_paper_figures.py          figures 1, 3, 4 of the paper
│   ├── plot_sq54_slope_extrapolation.py   figure 2 of the paper
│   └── plot_sq54_figures.py               diagnostic multi-panel (not in paper)
├── parameters/
│   ├── perturbation_severities.md         motion-blur kernel sizes, wet-and-sunny gamma/blob schedule
│   ├── sq54_epsilon_grid.md               RQ4 ε grid, B, K, MLP hyperparameters
│   └── moscow_grid.md                     full MoSCoW grid (paper appendix uses a condensed version)
├── results/                               every numeric claim in the paper is derived from these
│   ├── sizing_table.csv                   per-image MRCNN/ORCNN diameter on Blok test
│   ├── sizing_table_stratified.csv        + per-image stratification covariates (occlusion, size, time)
│   ├── sizing_table_iou_stratified.csv    per-image IoU for the four mask-producing models
│   ├── blok_test_iou_multimodel.csv       per-image IoU on the Blok test split
│   ├── blok_perturbation_sweep.csv        per-(severity, image, model) results
│   ├── blok_perturbation_summary_with_ci.csv  per-(severity, model) with bootstrap CIs
│   ├── blok_perturbation_summary_with_ci.txt  human-readable version
│   ├── lar_iou_multimodel.csv             Hardy LAR per-image five-model detection + IoU
│   ├── lar_per_camera_iou_with_ci.csv     per-(model, camera) detection + IoU with CIs
│   ├── lar_per_camera_iou_with_ci.txt     human-readable version
│   ├── yolo_on_blok_all.csv               Mateijsen YOLOv8n on full 1613-image Blok set
│   ├── sq54_training_noise_summary.csv    RQ4 per-ε aggregated test MAE
│   └── sq54_training_noise_per_fold.csv   RQ4 per-fold per-ε test MAE
└── figures/                               PNGs included in the paper
    ├── intro_broccoli_mask.png            (figure removed in the final version of the paper)
    ├── bg_amodal_vs_visible.png           figure 1
    ├── method_perturbation_severities.png figure 3 (appendix)
    ├── method_lar_cameras.png             figure 4 (appendix)
    └── sq54_fig4_slope_with_extrapolation.png  figure 2
```

## Cross-reference: which file backs which part of the paper

| Paper section                | Backing code                                       | Backing data                              |
|------------------------------|----------------------------------------------------|-------------------------------------------|
| §3.2 RQ2 method              | `run_iou_full.py`, `lib/sizing.py`                 | `sizing_table.csv`                        |
| §3.3 RQ3 method (perturb)    | `generate_perturbed_blok.py`                       | (perturbed dataset, regenerated locally)  |
| §3.3 RQ3 method (LAR)        | `run_iou_full.py` with `DATASET="lar"`             | `lar_iou_multimodel.csv`                  |
| §3.4 RQ4 method              | `run_sq54_training_noise_sweep.py`                 | `sq54_training_noise_*.csv`               |
| §3.5 Statistical aggregation | `lib/evaluator.py`                                 | (used by all CI-bearing tables)           |
| §4.2 Tables I, VIII, IX, X   | `run_stratified_mae.py`, `run_stratified_iou.py`   | `sizing_table_stratified.csv`             |
| §4.3 Tables II, III, IV      | `run_perturbation_sweep.py`, `analyse_lar_and_perturbations.py` | `blok_perturbation_*.csv`, `lar_per_camera_*.csv` |
| §4.4 Fig. 2, Table V         | `plot_sq54_slope_extrapolation.py`                 | `sq54_training_noise_*.csv`               |
| Figs. 1, 3, 4                | `generate_paper_figures.py`                        | (sourced from Blok and LAR datasets)      |

## Not included in this repo

- **Blok 2021 dataset** (Sexbierum). Publicly released by Wageningen UR;
  see https://research.wur.nl/en/datasets/ for the RGB-D images,
  annotations, and ground-truth measurements.
- **Hardy 2024 LAR Broccoli dataset.** Publicly released; see Hardy et
  al., *Agronomy* 14(5):964, 2024.
- **Mateijsen 2025 derived data.** Published as part of the MSc thesis at
  https://repository.tudelft.nl. We use the released `train_data.csv`,
  `test_data.csv` from `0_data/processed/verdonk/` and the MLP weights
  from `3_growth_modeling/MLP/models/verdonk/`.
- **Model weights.** Mask R-CNN and ORCNN: Blok 2021 release. COCO
  pre-trained YOLOv26s-seg: official Ultralytics release. Mateijsen's
  YOLOv8n head detector: Mateijsen 2025 release. Christofi's
  YOLOv26s-seg: not publicly released; used here under direct
  collaboration with the author and not re-distributed by this
  repository.
- **Perturbed Blok images** (~3,800 PNGs, 11 severities × 345 images).
  Too large to include; regenerate with
  `python code/generate_perturbed_blok.py` after pointing the script at
  the Blok dataset (deterministic, ~10 minutes on a laptop).

## Reproducing the paper numbers

Set up a Python environment with `torch`, `pandas`, `numpy`, `matplotlib`,
`opencv-python`, `circle-fit`, `detectron2` (for MRCNN + ORCNN), and
`ultralytics` (for YOLO models). Then:

```sh
# 1. download Blok 2021 and Hardy 2024 LAR datasets; set local paths at the
#    top of each run_*.py script (each has a Mac/Colab auto-detect block).

# 2. RQ2: sizing-MAE and IoU on Blok test split
python code/run_iou_full.py            # DATASET = "blok_test" at top of file
python code/run_stratified_mae.py
python code/run_stratified_iou.py

# 3. RQ3: controlled perturbation sweep + cross-camera
python code/generate_perturbed_blok.py
python code/run_perturbation_sweep.py
python code/run_iou_full.py            # change DATASET to "lar"
python code/analyse_lar_and_perturbations.py

# 4. RQ4: training-noise sweep on the Mateijsen MLP
python code/run_sq54_training_noise_sweep.py

# 5. paper figures
python code/generate_paper_figures.py
python code/plot_sq54_slope_extrapolation.py
```

All confidence intervals use the cluster bootstrap at the plant-identity
level with fixed seed (default 0); iteration counts are documented in
`parameters/sq54_epsilon_grid.md` and shared across the analysis scripts.

## Licensing

Code released under MIT. Derivative perturbed Blok images inherit Blok
2021's research-use licence; do not redistribute outside that scope.
