"""
run_perturbation_sweep.py - SQ5.3 motion-blur sensitivity sweep on Blok test.

Loops over severity levels (0 = clean baseline, plus the severities generated
by generate_perturbed_blok.py), runs all five models on each, and produces a
single sensitivity CSV with per-(severity, image, model) rows.

For each (severity, image) the script records:

    MRCNN (visible-trained Blok detectron2):
        diameter_mm (via lib/sizing.diameter_mm_from_mask, depth from clean folder)
        iou_visible / iou_amodal (mask scored against Blok GT)
        detected (boolean)
    ORCNN (amodal-trained Blok detectron2):
        same columns as MRCNN
    Christofi (YOLOv26s-seg, amodal training):
        iou_visible / iou_amodal, detected
    Baseline (YOLOv26s-seg, COCO):
        iou_visible / iou_amodal, detected
    Mateijsen (YOLOv8n head detection, bbox-only):
        detected (no IoU, no diameter via this script)

Depth images are always loaded from the clean Blok folder, not perturbed.
This reflects the realistic scenario where motion blur affects the RGB
sensor more than the IR-based depth sensor on RealSense-class cameras.

Outputs:
    results/blok_perturbation_sweep_motion_blur.csv

Run (Colab with detectron2+ultralytics, or Mac with ultralytics only -
will skip MRCNN/ORCNN gracefully):
    PY="/usr/local/envs/sizecnn/bin/python"
    !$PY /content/run_perturbation_sweep.py
"""
from __future__ import annotations
import os, sys, csv, glob, time
import numpy as np
import pandas as pd
import cv2

# ---- configuration --------------------------------------------------------
CONF_THRESH = 0.25
# Auto-discover every subfolder of blok_perturbed/ as a perturbation severity.
# Each severity_label encodes its family prefix (motion_blur_ or wet_sunny_)
# so per-family aggregation is downstream parsing in the analysis script.
OUTPUT_NAME = "blok_perturbation_sweep.csv"

# ---- lib path (Mac + Colab) -----------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "lib"))
sys.path.insert(0, "/content")
from evaluator import compute_iou, plant_id_from_filename

# ---- optional model libraries --------------------------------------------
HAVE_DETECTRON2 = False
try:
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from detectron2 import model_zoo
    HAVE_DETECTRON2 = True
except Exception as e:
    print(f"detectron2 not available ({e}); MRCNN + ORCNN will be skipped.")

HAVE_YOLO = False
try:
    from ultralytics import YOLO
    HAVE_YOLO = True
except Exception as e:
    print(f"ultralytics not available ({e}); YOLO models will be skipped.")

# sizing pipeline (Blok's MRCNN/ORCNN diameter computation)
try:
    from sizing import diameter_mm_from_mask, load_intrinsics
    HAVE_SIZING = True
except Exception as e:
    print(f"sizing not available ({e}); diameter computation will be skipped.")
    HAVE_SIZING = False


# ---- paths ----------------------------------------------------------------
if os.path.exists("/content/drive/MyDrive/Broccoli"):
    BASE              = "/content/drive/MyDrive/Broccoli"
    BLOK_IMAGES_DIR   = f"{BASE}/Blok_Data"
    BLOK_TEST_CSV     = f"{BASE}/Blok_Data/test.csv"
    BLOK_GT_CSV       = f"{BASE}/Blok_Data/ground_truth_measurements/groundtruth_measurements_broccoli.csv"
    BLOK_ANN_ZIP      = f"{BASE}/Blok_Data/annotations.zip"
    BLOK_INTRIN_FILE  = f"{BASE}/Blok_Data/camera_intrinsics/depth_intrin.json"
    PERTURB_BASE      = f"{BASE}/blok_perturbed"
    MRCNN_WEIGHTS     = f"{BASE}/weights/model_0008999.pth"
    ORCNN_WEIGHTS     = f"{BASE}/weights/model_0007999.pth"
    CHRISTOFI_WEIGHTS = f"{BASE}/weights/christofi_best.pt"
    BASELINE_WEIGHTS  = f"{BASE}/weights/yolo26s-seg.pt"
    MATEIJSEN_WEIGHTS = f"{BASE}/weights/best.pt"
    OUT_DIR           = f"{BASE}/results"
else:
    _PROJECT          = os.path.normpath(os.path.join(_HERE, "..", ".."))
    BLOK_IMAGES_DIR   = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset", "rgbd_images")
    BLOK_TEST_CSV     = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset", "test.csv")
    BLOK_GT_CSV       = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset",
                                     "ground_truth_measurements", "groundtruth_measurements_broccoli.csv")
    BLOK_ANN_ZIP      = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset", "annotations.zip")
    BLOK_INTRIN_FILE  = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_dataset",
                                     "camera_intrinsics", "depth_intrin.json")
    PERTURB_BASE      = os.path.join(_PROJECT, "09_Models_and_Data", "blok_perturbed")
    MRCNN_WEIGHTS     = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_models", "model_0008999.pth")
    ORCNN_WEIGHTS     = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_models", "model_0007999.pth")
    CHRISTOFI_WEIGHTS = os.path.join(_PROJECT, "09_Models_and_Data", "Christofi model", "best.pt")
    BASELINE_WEIGHTS  = os.path.join(_PROJECT, "09_Models_and_Data", "Christofi model", "yolo26s-seg.pt")
    MATEIJSEN_WEIGHTS = os.path.join(_PROJECT, "09_Models_and_Data", "mateijsen_2025",
                                     "1_head_detection", "models", "best.pt")
    OUT_DIR           = os.path.join(_PROJECT, "04_Experiments", "results")


# ---- detectron2 helpers (verbatim from run_iou_full.py) -------------------
def make_predictor(config_name: str, weights_path: str):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_name))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.01
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.DEVICE = "cpu"
    cfg.DATASETS.TEST = ("broccoli_amodal_test",)
    return DefaultPredictor(cfg)


def detectron2_top_mask_box(inst, mask_field, target_shape):
    if len(inst) == 0 or not inst.has(mask_field):
        return None, None
    t = inst.scores.argmax().item()
    mask = inst.get(mask_field)[t].cpu().numpy().astype(bool)
    box  = inst.pred_boxes.tensor[t].cpu().numpy()
    H, W = target_shape
    if mask.shape != (H, W):
        mask = cv2.resize(mask.astype(np.uint8), (W, H),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask, box


# ---- YOLO helpers ---------------------------------------------------------
def yolo_top_mask(yolo_result, target_shape, class_filter=None):
    if yolo_result is None or yolo_result.masks is None or yolo_result.masks.data is None:
        return None
    if yolo_result.boxes is None or len(yolo_result.boxes) == 0:
        return None
    confs = yolo_result.boxes.conf.cpu().numpy()
    if class_filter is not None:
        classes = yolo_result.boxes.cls.cpu().numpy().astype(int)
        keep = (classes == class_filter)
        if not keep.any():
            return None
        confs = np.where(keep, confs, -np.inf)
    t = int(np.argmax(confs))
    masks = yolo_result.masks.data.cpu().numpy()
    m = masks[t].astype(np.uint8)
    H, W = target_shape
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return m.astype(bool)


def yolo_detected(yolo_result, class_filter=None) -> bool:
    if yolo_result is None or yolo_result.boxes is None or len(yolo_result.boxes) == 0:
        return False
    if class_filter is not None:
        classes = yolo_result.boxes.cls.cpu().numpy().astype(int)
        return bool((classes == class_filter).any())
    return True


def safe_iou(pred, gt):
    if pred is None or gt is None:
        return np.nan
    return compute_iou(pred, gt)


# ---- find severity folders -----------------------------------------------
def discover_severities():
    """Return list of (severity_label, image_dir) tuples, baseline first.

    Auto-discovers all subfolders of PERTURB_BASE as separate severities.
    The folder name encodes the family (e.g. motion_blur_s3_k7_a0 vs
    wet_sunny_s3) so the downstream analysis can group by prefix.

    Filtered by env vars when set so a single Colab cell can run one
    family / severity slice at a time:
        PERTURB_FAMILY    = motion_blur | wet_sunny | baseline
                            (comma-separated for multiple)
        PERTURB_SEVERITY  = s1,s2,s3 etc. - substring match on folder name
    """
    severities = [("baseline_s0", BLOK_IMAGES_DIR)]
    if os.path.isdir(PERTURB_BASE):
        for entry in sorted(os.listdir(PERTURB_BASE)):
            full = os.path.join(PERTURB_BASE, entry)
            if os.path.isdir(full):
                severities.append((entry, full))

    fam = os.environ.get("PERTURB_FAMILY", "").strip()
    if fam:
        wanted = {f.strip() for f in fam.split(",") if f.strip()}
        severities = [s for s in severities
                      if any(s[0].startswith(f) for f in wanted)]
        print(f"PERTURB_FAMILY filter: keeping families {sorted(wanted)} "
              f"-> {[s[0] for s in severities]}")

    sev = os.environ.get("PERTURB_SEVERITY", "").strip()
    if sev:
        wanted_sev = {s.strip() for s in sev.split(",") if s.strip()}
        # match folders containing any wanted token (e.g. "s3")
        severities = [s for s in severities
                      if any(tok in s[0] for tok in wanted_sev)]
        print(f"PERTURB_SEVERITY filter: keeping {sorted(wanted_sev)} "
              f"-> {[s[0] for s in severities]}")

    return severities


# ---- main -----------------------------------------------------------------
def main():
    t0 = time.time()

    # ---- load models ----
    mrcnn, orcnn = None, None
    if HAVE_DETECTRON2 and os.path.exists(MRCNN_WEIGHTS):
        print(f"Loading MRCNN: {MRCNN_WEIGHTS}")
        mrcnn = make_predictor(
            "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml", MRCNN_WEIGHTS)
    if HAVE_DETECTRON2 and os.path.exists(ORCNN_WEIGHTS):
        print(f"Loading ORCNN: {ORCNN_WEIGHTS}")
        orcnn = make_predictor(
            "COCO-InstanceSegmentation/mask_orcnn_X_101_32x8d_FPN_3x.yaml", ORCNN_WEIGHTS)

    christofi, baseline, mateijsen, baseline_broccoli_idx = None, None, None, None
    if HAVE_YOLO:
        if os.path.exists(CHRISTOFI_WEIGHTS):
            print(f"Loading Christofi: {CHRISTOFI_WEIGHTS}")
            christofi = YOLO(CHRISTOFI_WEIGHTS)
        if os.path.exists(BASELINE_WEIGHTS):
            print(f"Loading Baseline:  {BASELINE_WEIGHTS}")
            baseline = YOLO(BASELINE_WEIGHTS)
            baseline_broccoli_idx = next(
                (idx for idx, name in baseline.names.items() if name.lower() == "broccoli"),
                None,
            )
        if os.path.exists(MATEIJSEN_WEIGHTS):
            print(f"Loading Mateijsen: {MATEIJSEN_WEIGHTS}")
            mateijsen = YOLO(MATEIJSEN_WEIGHTS)

    print("\nLoaded models:",
          [name for name, m in [("MRCNN", mrcnn), ("ORCNN", orcnn),
                                ("Christofi", christofi), ("Baseline", baseline),
                                ("Mateijsen", mateijsen)] if m is not None])

    # ---- load intrinsics + GT ----
    intrinsics = None
    if HAVE_SIZING and os.path.exists(BLOK_INTRIN_FILE):
        intrinsics = load_intrinsics(BLOK_INTRIN_FILE)
        print(f"\nLoaded camera intrinsics: fx={intrinsics['fx']:.1f}, "
              f"fy={intrinsics['fy']:.1f}, ppx={intrinsics['ppx']:.1f}, "
              f"ppy={intrinsics['ppy']:.1f}")
    else:
        print("\nNo intrinsics found; diameter computation disabled.")

    from load_gt_masks import BlokGTLoader
    print(f"\nLoading Blok GT masks: {BLOK_ANN_ZIP}")
    gt_loader = BlokGTLoader(annotations_zip=BLOK_ANN_ZIP)
    print(f"Reading GT measurements: {BLOK_GT_CSV}")
    gt_meas = pd.read_csv(BLOK_GT_CSV).set_index("image_name")

    # ---- discover severity folders ----
    severities = discover_severities()
    print(f"\nFound {len(severities)} severity folders:")
    for label, path in severities:
        n_imgs = len([f for f in os.listdir(path) if "_rgb_" in f.lower()
                      and f.lower().endswith(".png")])
        print(f"  {label:<30s}  {n_imgs:>4} RGB files  {path}")

    # ---- load test split ----
    print(f"\nReading test split: {BLOK_TEST_CSV}")
    with open(BLOK_TEST_CSV) as f:
        reader = csv.reader(f); next(reader)
        test_fns = [row[0] for row in reader if row and row[0]]
    test_fns = [f for f in test_fns if "_rgb_" in f.lower()]
    print(f"  → {len(test_fns)} RGB test images requested")

    # ---- main loop ----
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    n_total = len(severities) * len(test_fns)
    n_done = 0
    for severity_label, images_dir in severities:
        sev_csv = os.path.join(OUT_DIR,
                               f"blok_perturbation_sweep_{severity_label}.csv")
        # Resume: skip severity if checkpoint already exists
        if os.path.exists(sev_csv):
            print(f"\n=== Severity: {severity_label} - checkpoint exists, "
                  f"loading: {sev_csv} ===")
            sev_df = pd.read_csv(sev_csv)
            rows.extend(sev_df.to_dict("records"))
            n_done += len(sev_df)
            continue

        print(f"\n=== Severity: {severity_label} ===")
        t_sev = time.time()
        sev_rows = []
        for i, fname in enumerate(test_fns, 1):
            rgb_path   = os.path.join(images_dir, fname)
            depth_path = os.path.join(BLOK_IMAGES_DIR,
                                       fname.replace("_rgb_", "_depth_"))
            img   = cv2.imread(rgb_path)
            depth = cv2.imread(depth_path, -1)
            if img is None:
                continue
            H, W = img.shape[:2]
            try:
                gt_v, gt_a = gt_loader.get_masks(fname)
            except (KeyError, FileNotFoundError):
                gt_v, gt_a = None, None

            gt_mm = float(gt_meas.loc[fname, "diameter (mm)"]) \
                    if fname in gt_meas.index else np.nan
            vpr   = float(gt_meas.loc[fname, "visible_pixel_ratio"]) \
                    if fname in gt_meas.index else np.nan

            rec = {
                "severity":              severity_label,
                "filename":              fname,
                "plant_id":              plant_id_from_filename(fname),
                "gt_diameter_mm":        gt_mm,
                "visible_pixel_ratio":   vpr,
                "image_h": H, "image_w": W,
            }

            # ---- MRCNN ----
            if mrcnn is not None:
                inst = mrcnn(img)["instances"]
                m_mask, m_box = detectron2_top_mask_box(inst, "pred_masks", (H, W))
                rec["mrcnn_detected"]    = m_mask is not None
                rec["mrcnn_iou_visible"] = safe_iou(m_mask, gt_v)
                rec["mrcnn_iou_amodal"]  = safe_iou(m_mask, gt_a)
                if HAVE_SIZING and intrinsics is not None and m_mask is not None and depth is not None:
                    try:
                        rec["mrcnn_diameter_mm"] = float(
                            diameter_mm_from_mask(m_mask, depth, m_box, intrinsics))
                    except Exception:
                        rec["mrcnn_diameter_mm"] = np.nan
                else:
                    rec["mrcnn_diameter_mm"] = np.nan

            # ---- ORCNN ----
            if orcnn is not None:
                inst = orcnn(img)["instances"]
                o_mask, o_box = detectron2_top_mask_box(inst, "pred_masks", (H, W))
                rec["orcnn_detected"]    = o_mask is not None
                rec["orcnn_iou_visible"] = safe_iou(o_mask, gt_v)
                rec["orcnn_iou_amodal"]  = safe_iou(o_mask, gt_a)
                if HAVE_SIZING and intrinsics is not None and o_mask is not None and depth is not None:
                    try:
                        rec["orcnn_diameter_mm"] = float(
                            diameter_mm_from_mask(o_mask, depth, o_box, intrinsics))
                    except Exception:
                        rec["orcnn_diameter_mm"] = np.nan
                else:
                    rec["orcnn_diameter_mm"] = np.nan

            # ---- Christofi ----
            if christofi is not None:
                res = christofi.predict(img, conf=CONF_THRESH, verbose=False)
                c_mask = yolo_top_mask(res[0] if res else None, (H, W))
                rec["christofi_detected"]    = c_mask is not None
                rec["christofi_iou_visible"] = safe_iou(c_mask, gt_v)
                rec["christofi_iou_amodal"]  = safe_iou(c_mask, gt_a)

            # ---- Baseline ----
            if baseline is not None:
                res = baseline.predict(img, conf=CONF_THRESH, verbose=False)
                b_mask = yolo_top_mask(res[0] if res else None, (H, W),
                                       class_filter=baseline_broccoli_idx)
                rec["baseline_detected"]    = b_mask is not None
                rec["baseline_iou_visible"] = safe_iou(b_mask, gt_v)
                rec["baseline_iou_amodal"]  = safe_iou(b_mask, gt_a)

            # ---- Mateijsen ----
            if mateijsen is not None:
                res = mateijsen.predict(img, conf=CONF_THRESH, verbose=False)
                rec["mateijsen_detected"] = yolo_detected(res[0] if res else None)

            sev_rows.append(rec)
            n_done += 1

            if i <= 3 or i % 50 == 0 or i == len(test_fns):
                elapsed = time.time() - t0
                eta = elapsed * (n_total - n_done) / max(n_done, 1)
                print(f"  [{i:>3}/{len(test_fns)}] {fname[:48]}   "
                      f"({n_done}/{n_total} total, ETA {eta/60:.1f} min)")

        # per-severity checkpoint so progress isn't lost on cell timeout
        sev_df = pd.DataFrame(sev_rows)
        sev_df.to_csv(sev_csv, index=False)
        print(f"  CHECKPOINT: saved {len(sev_df)} rows -> {sev_csv}")
        rows.extend(sev_rows)
        print(f"  severity {severity_label} done in {(time.time()-t_sev)/60:.1f} min")

    # ---- combined save (tag with filter so it doesn't overwrite full sweep) ----
    df = pd.DataFrame(rows)
    fam = os.environ.get("PERTURB_FAMILY", "").strip()
    sev = os.environ.get("PERTURB_SEVERITY", "").strip()
    if fam or sev:
        tag_bits = []
        if fam:
            tag_bits.append("fam-" + fam.replace(",", "_"))
        if sev:
            tag_bits.append("sev-" + sev.replace(",", "_"))
        out_csv = os.path.join(
            OUT_DIR,
            "blok_perturbation_sweep_combined_" + "_".join(tag_bits) + ".csv")
    else:
        out_csv = os.path.join(OUT_DIR, OUTPUT_NAME)
    df.to_csv(out_csv, index=False)
    print(f"\n=== Done. Saved {len(df)} rows → {out_csv} ===")
    print(f"Total elapsed: {(time.time()-t0)/60:.1f} min")

    # ---- per-severity summary ----
    print("\n=== Per-severity summary (mean metrics across test set) ===")
    for sev in df["severity"].unique():
        sub = df[df["severity"] == sev]
        line = f"  {sev:<30s}  n={len(sub)}"
        for col in ["mrcnn_iou_visible", "orcnn_iou_amodal",
                    "christofi_iou_amodal", "baseline_iou_visible",
                    "mrcnn_diameter_mm",   "orcnn_diameter_mm"]:
            if col in sub.columns:
                v = sub[col].dropna()
                if len(v) > 0:
                    suffix = "mm" if "diameter" in col else ""
                    line += f"  {col[:18]}={v.mean():.3f}{suffix}"
        print(line)


if __name__ == "__main__":
    main()
