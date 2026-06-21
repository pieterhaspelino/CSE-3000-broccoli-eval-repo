"""
run_iou_full.py - five-model IoU pipeline for Blok test set and Hardy LAR.

Models evaluated:

    1. Mask R-CNN  (Blok 2021, visible-mask sizing model) → visible mask
    2. ORCNN       (Blok 2021, amodal-mask sizing model)   → amodal mask
    3. Christofi   (YOLOv26s-seg, Blok ORCNN-split labels) → amodal-ish mask
    4. Baseline    (YOLOv26s-seg, COCO-pretrained)         → visible mask
    5. Mateijsen   (YOLOv8n, head detection)               → bbox only - detection rate only

Models 1–4 are the four "mask-producing" models; Mateijsen is included for
detection-rate consistency on Hardy LAR because his bbox-only output does
not fit the mask-IoU comparison cleanly. The output CSV records a per-
image detection flag for Mateijsen and mask-IoU for the other four.

Datasets supported (set DATASET at top of script):

    "blok_test" → Blok's 345-image test split, scored against Blok's
                  visible AND amodal GT (gives the within-family IoU
                  comparison missing from paper §IV.B).
    "lar"       → Hardy LAR's four camera subsets, scored against
                  Hardy visible-only GT (gives the SQ5.3 §2.4 camera-
                  consistency analysis).

Detectron2 is required for MRCNN + ORCNN; the script gracefully degrades
to YOLO-only if detectron2 is not importable. Intended primary use is on
Colab with Blok's sizecnn env.

Run via:
    PY="/usr/local/envs/sizecnn/bin/python"
    !$PY /content/run_iou_full.py
"""
from __future__ import annotations
import os, sys, csv
import numpy as np
import pandas as pd
import cv2

# ---- configuration ---------------------------------------------------------
DATASET            = "blok_test"   # "blok_test" or "lar"
FRAMES_PER_TRACK   = 5             # used only when DATASET == "lar"
CONF_THRESH        = 0.25
SAVE_DEBUG_TILES   = False

# ---- lib path (Colab + Mac) -----------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "lib"))
sys.path.insert(0, "/content")
from evaluator import compute_iou, plant_id_from_filename


# ---- detectron2 (optional) ------------------------------------------------
HAVE_DETECTRON2 = False
try:
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from detectron2 import model_zoo
    HAVE_DETECTRON2 = True
except Exception as e:
    print(f"detectron2 not available ({e}); MRCNN + ORCNN will be skipped.")

# ---- ultralytics ----------------------------------------------------------
try:
    from ultralytics import YOLO
    HAVE_YOLO = True
except Exception as e:
    print(f"ultralytics not available ({e}); YOLO models will be skipped.")
    HAVE_YOLO = False


# ---- paths (Colab vs Mac auto-detect) -------------------------------------
if os.path.exists("/content/drive/MyDrive/Broccoli"):
    BASE              = "/content/drive/MyDrive/Broccoli"
    BLOK_IMAGES_DIR   = f"{BASE}/Blok_Data"
    BLOK_TEST_CSV     = f"{BASE}/Blok_Data/test.csv"
    BLOK_GT_CSV       = f"{BASE}/Blok_Data/ground_truth_measurements/groundtruth_measurements_broccoli.csv"
    BLOK_ANN_ZIP      = f"{BASE}/Blok_Data/annotations.zip"
    LAR_BASE          = f"{BASE}/LAR_Broccoli/archive"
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
    LAR_BASE          = os.path.join(_PROJECT, "09_Models_and_Data", "lar_broccoli_dataset", "archive")
    MRCNN_WEIGHTS     = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_models", "model_0008999.pth")
    ORCNN_WEIGHTS     = os.path.join(_PROJECT, "09_Models_and_Data", "blok_2021_models", "model_0007999.pth")
    CHRISTOFI_WEIGHTS = os.path.join(_PROJECT, "09_Models_and_Data", "Christofi model", "best.pt")
    BASELINE_WEIGHTS  = os.path.join(_PROJECT, "09_Models_and_Data", "Christofi model", "yolo26s-seg.pt")
    MATEIJSEN_WEIGHTS = os.path.join(_PROJECT, "09_Models_and_Data", "mateijsen_2025",
                                     "1_head_detection", "models", "best.pt")
    OUT_DIR           = os.path.join(_PROJECT, "04_Experiments", "results")


# ---- detectron2 model loaders ---------------------------------------------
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


def detectron2_top_mask(inst, mask_field: str, target_shape):
    if len(inst) == 0 or not inst.has(mask_field):
        return None, None
    t = inst.scores.argmax().item()
    mask = inst.get(mask_field)[t].cpu().numpy().astype(bool)
    box  = inst.pred_boxes.tensor[t].cpu().numpy()
    # detectron2 masks should already be at full image resolution
    H, W = target_shape
    if mask.shape != (H, W):
        mask = cv2.resize(mask.astype(np.uint8), (W, H),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask, box


# ---- ultralytics helpers --------------------------------------------------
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


# ---- load all models -------------------------------------------------------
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
        print(f"Loading Baseline: {BASELINE_WEIGHTS}")
        baseline = YOLO(BASELINE_WEIGHTS)
        baseline_broccoli_idx = next(
            (idx for idx, name in baseline.names.items() if name.lower() == "broccoli"),
            None,
        )
        print(f"  baseline broccoli class id: {baseline_broccoli_idx}")
    if os.path.exists(MATEIJSEN_WEIGHTS):
        print(f"Loading Mateijsen: {MATEIJSEN_WEIGHTS}")
        mateijsen = YOLO(MATEIJSEN_WEIGHTS)

print("\nLoaded models:",
      [name for name, m in [("MRCNN", mrcnn), ("ORCNN", orcnn),
                            ("Christofi", christofi), ("Baseline", baseline),
                            ("Mateijsen", mateijsen)] if m is not None])


# ---- per-image inference ---------------------------------------------------
def evaluate_image(img, gt_visible, gt_amodal, image_shape):
    """Run all available models on one image and return a result dict.

    Mask-IoU is computed for the four mask models. Mateijsen contributes a
    detection flag only.
    """
    rec = {}
    # ---- detectron2 models ----
    if mrcnn is not None:
        inst = mrcnn(img)["instances"]
        m_mask, _ = detectron2_top_mask(inst, "pred_masks", image_shape)
        rec["mrcnn_detected"] = m_mask is not None
        rec["mrcnn_iou_visible"] = safe_iou(m_mask, gt_visible)
        rec["mrcnn_iou_amodal"]  = safe_iou(m_mask, gt_amodal)
    if orcnn is not None:
        inst = orcnn(img)["instances"]
        o_mask, _ = detectron2_top_mask(inst, "pred_masks", image_shape)
        rec["orcnn_detected"] = o_mask is not None
        rec["orcnn_iou_visible"] = safe_iou(o_mask, gt_visible)
        rec["orcnn_iou_amodal"]  = safe_iou(o_mask, gt_amodal)

    # ---- ultralytics mask models ----
    if christofi is not None:
        res = christofi.predict(img, conf=CONF_THRESH, verbose=False)
        c_mask = yolo_top_mask(res[0] if res else None, image_shape)
        rec["christofi_detected"] = c_mask is not None
        rec["christofi_iou_visible"] = safe_iou(c_mask, gt_visible)
        rec["christofi_iou_amodal"]  = safe_iou(c_mask, gt_amodal)
    if baseline is not None:
        res = baseline.predict(img, conf=CONF_THRESH, verbose=False)
        b_mask = yolo_top_mask(res[0] if res else None, image_shape,
                               class_filter=baseline_broccoli_idx)
        rec["baseline_detected"] = b_mask is not None
        rec["baseline_iou_visible"] = safe_iou(b_mask, gt_visible)
        rec["baseline_iou_amodal"]  = safe_iou(b_mask, gt_amodal)

    # ---- Mateijsen (detection only) ----
    if mateijsen is not None:
        res = mateijsen.predict(img, conf=CONF_THRESH, verbose=False)
        rec["mateijsen_detected"] = yolo_detected(res[0] if res else None)
    return rec


# ===========================================================================
# Dataset-specific iteration
# ===========================================================================
def run_blok_test():
    from load_gt_masks import BlokGTLoader
    print(f"\n=== Blok test split ===")
    print(f"Loading GT masks: {BLOK_ANN_ZIP}")
    gt_loader = BlokGTLoader(annotations_zip=BLOK_ANN_ZIP)

    print(f"Reading GT measurements: {BLOK_GT_CSV}")
    gt_meas = pd.read_csv(BLOK_GT_CSV).set_index("image_name")

    print(f"Reading test split: {BLOK_TEST_CSV}")
    with open(BLOK_TEST_CSV) as f:
        reader = csv.reader(f); next(reader)
        test_fns = [row[0] for row in reader if row and row[0]]
    images_on_disk = set(os.listdir(BLOK_IMAGES_DIR))
    test_fns = [f for f in test_fns if f in images_on_disk]
    print(f"  → {len(test_fns)} test images present")

    rows = []
    for i, fname in enumerate(test_fns, 1):
        rgb_path = os.path.join(BLOK_IMAGES_DIR, fname)
        img = cv2.imread(rgb_path)
        if img is None:
            continue
        H, W = img.shape[:2]
        try:
            gt_v, gt_a = gt_loader.get_masks(fname)
        except (KeyError, FileNotFoundError):
            gt_v, gt_a = None, None

        rec = {
            "filename":            fname,
            "plant_id":            plant_id_from_filename(fname),
            "gt_diameter_mm":      float(gt_meas.loc[fname, "diameter (mm)"])           if fname in gt_meas.index else np.nan,
            "visible_pixel_ratio": float(gt_meas.loc[fname, "visible_pixel_ratio"])     if fname in gt_meas.index else np.nan,
            "image_h": H, "image_w": W,
        }
        rec.update(evaluate_image(img, gt_v, gt_a, (H, W)))
        rows.append(rec)

        if i <= 3 or i % 25 == 0 or i == len(test_fns):
            print(f"[{i:>3}/{len(test_fns)}] {fname[:50]}")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "blok_test_iou_multimodel.csv")
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} rows → {out_csv}")
    summarise(df, group_col=None)


def run_lar():
    from load_lar_masks import LARGTLoader
    print(f"\n=== Hardy LAR ===")

    CAMERAS = [
        ("RealSense_A", "RealSense_A_Annotated.xml",
         "RealSense A Images LAR Broccoli Dataset/RealSense RGB Annotation Images A",
         "RS_A_frame_{frame:06d}.PNG"),
        ("RealSense_B", "RealSense_B_Annotated.xml",
         "RealSense B Images LAR Broccoli Dataset/RealSense RGB Annotation Images B",
         "RS_B_frame_{frame:06d}.PNG"),
        ("Logitech",    "lg_b_sep.xml",
         "Logitech Camera Images LAR Broccoli Dataset/Logitech Camera Backwards Images",
         "LG_frame_{frame:06d}.PNG"),
        ("ZED-2",       "z2b2 lr.xml",
         "Z2_images_LAR_Broccoli_Dataset/Z2B2_images",
         "Z2_frame_{frame:06d}.PNG"),
    ]

    # Optional camera filter via env var so a single Colab cell can run one
    # camera at a time. Set LAR_CAMERAS="RealSense_A" or
    # LAR_CAMERAS="RealSense_A,Logitech" etc. Default = all four.
    cam_filter = os.environ.get("LAR_CAMERAS", "").strip()
    if cam_filter:
        wanted = {c.strip() for c in cam_filter.split(",") if c.strip()}
        CAMERAS = [c for c in CAMERAS if c[0] in wanted]
        print(f"LAR_CAMERAS filter active: running {[c[0] for c in CAMERAS]}")
    else:
        print(f"No LAR_CAMERAS filter - running all {len(CAMERAS)} cameras.")

    def sample_evenly(frames: list[int], k: int):
        if not frames or k is None or k >= len(frames):
            return list(frames)
        idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
        return [frames[i] for i in idx]

    os.makedirs(OUT_DIR, exist_ok=True)

    all_rows = []
    for cam_name, xml_filename, image_subfolder, template in CAMERAS:
        xml_path   = os.path.join(LAR_BASE, xml_filename)
        images_dir = os.path.join(LAR_BASE, image_subfolder)
        print(f"\n--- {cam_name} ---")
        loader = LARGTLoader(xml_path)
        tracks = loader.tracks()
        print(f"  {len(tracks)} tracks")

        cam_rows = []
        for ti, track_id in enumerate(tracks, 1):
            frames = sample_evenly(loader.get_annotated_frames(track_id), FRAMES_PER_TRACK)
            for frame_idx in frames:
                img_path = os.path.join(images_dir, template.format(frame=frame_idx))
                if not os.path.exists(img_path):
                    continue
                img = cv2.imread(img_path)
                if img is None:
                    continue
                H, W = img.shape[:2]
                gt_v = loader.get_track_mask(track_id, frame_idx, (H, W))
                # Hardy has no amodal GT
                rec = {
                    "camera":    cam_name,
                    "track_id":  int(track_id),
                    "frame_idx": int(frame_idx),
                    "image_h": H, "image_w": W,
                }
                rec.update(evaluate_image(img, gt_v, None, (H, W)))
                cam_rows.append(rec)
            if ti <= 3 or ti % 25 == 0 or ti == len(tracks):
                print(f"  [{ti:>3}/{len(tracks)}] track {track_id}")

        # ---- per-camera checkpoint so progress is never lost ----
        cam_df  = pd.DataFrame(cam_rows)
        cam_csv = os.path.join(OUT_DIR, f"lar_iou_multimodel_{cam_name}.csv")
        cam_df.to_csv(cam_csv, index=False)
        print(f"  CHECKPOINT: saved {len(cam_df)} rows → {cam_csv}")
        all_rows.extend(cam_rows)

    # ---- combined CSV (only the cameras that ran this invocation) ----
    df = pd.DataFrame(all_rows)
    if len(CAMERAS) == 4:
        out_csv = os.path.join(OUT_DIR, "lar_iou_multimodel.csv")
    else:
        tag = "_".join(c[0] for c in CAMERAS) or "none"
        out_csv = os.path.join(OUT_DIR, f"lar_iou_multimodel_combined_{tag}.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} rows → {out_csv}")
    summarise(df, group_col="camera")


def summarise(df: pd.DataFrame, group_col: str | None):
    """Print marginal detection rate + mean IoU per model, optionally grouped."""
    print("\n=== Marginal summary ===")
    model_cols = [
        ("mrcnn",     "iou_visible", "iou_amodal"),
        ("orcnn",     "iou_visible", "iou_amodal"),
        ("christofi", "iou_visible", "iou_amodal"),
        ("baseline",  "iou_visible", "iou_amodal"),
        ("mateijsen", None,          None),
    ]
    groups = df[group_col].unique().tolist() if group_col else [None]
    for g in groups:
        sub = df if g is None else df[df[group_col] == g]
        label = f"[{group_col}={g}]  " if g is not None else "[all]  "
        print(label + f"n={len(sub)}")
        for name, vis_col, amo_col in model_cols:
            det_col = f"{name}_detected"
            if det_col not in sub.columns:
                continue
            det = sub[det_col].mean()
            line = f"  {name:<10} det={det:.1%}"
            if vis_col and f"{name}_{vis_col}" in sub.columns:
                v = sub[f"{name}_{vis_col}"].dropna()
                if len(v) > 0:
                    line += f"  vis-IoU mean={v.mean():.3f} (n={len(v)})"
            if amo_col and f"{name}_{amo_col}" in sub.columns:
                a = sub[f"{name}_{amo_col}"].dropna()
                if len(a) > 0:
                    line += f"  amo-IoU mean={a.mean():.3f} (n={len(a)})"
            print(line)


# ===========================================================================
# Main
# ===========================================================================
print(f"\nDATASET = {DATASET}")
if DATASET == "blok_test":
    run_blok_test()
elif DATASET == "lar":
    run_lar()
elif DATASET == "both":
    run_blok_test()
    run_lar()
else:
    raise ValueError(f"unknown DATASET {DATASET!r}")
