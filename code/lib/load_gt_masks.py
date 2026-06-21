"""
load_gt_masks.py

Ground-truth mask loader for Blok 2021's LabelMe-format annotations.

Blok's annotations.zip contains three subfolders with one JSON per image
(LabelMe format, not COCO despite what the dataset README implies):

- annotations/mask_annotations/   - visible mask polygons
                                    (label "broccoli", shape_type "polygon")
- annotations/circle_annotations/ - amodal mask circles
                                    (label "broccoli", shape_type "circle",
                                     points = [[cx, cy], [edge_x, edge_y]])
- annotations/orcnn_annotations/  - both, with labels
                                    "broccoli_visible" and "broccoli_amodal"
                                    grouped by group_id

This loader prefers orcnn_annotations/ (single source of truth, both masks
guaranteed consistent) but falls back to combining mask + circle folders.

Self-contained: depends only on numpy + cv2 (no pycocotools, no detectron2).
Reads from either an extracted directory or directly from the .zip file.

Usage:
    loader = BlokGTLoader(annotations_zip="/path/to/annotations.zip")
    visible, amodal = loader.get_masks("20200713_103155_plant1005_rgb_trigger006.png")
    # both are boolean numpy arrays of shape (1280, 1280)
"""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class BlokGTLoader:
    """LabelMe-format ground-truth mask loader for Blok 2021.

    Parameters
    ----------
    annotations_zip : path to Blok's annotations.zip (mutually exclusive with annotations_dir).
    annotations_dir : path to an extracted annotations/ folder (mutually exclusive
                      with annotations_zip). The folder must contain at least one
                      of the subfolders: mask_annotations/, circle_annotations/,
                      orcnn_annotations/.

    Methods
    -------
    get_masks(filename) -> (visible_mask, amodal_mask)
        Each is a boolean ndarray of shape (H, W) or None if not annotated.
    filenames() -> set[str]
        Union of all annotated filenames across the three folders.
    """

    LABEL_VISIBLE = "broccoli_visible"
    LABEL_AMODAL  = "broccoli_amodal"

    def __init__(
        self,
        annotations_zip: Optional[str] = None,
        annotations_dir: Optional[str] = None,
    ):
        if (annotations_zip is None) == (annotations_dir is None):
            raise ValueError(
                "Provide exactly one of annotations_zip or annotations_dir."
            )
        self._zip = zipfile.ZipFile(annotations_zip) if annotations_zip else None
        self._dir = Path(annotations_dir) if annotations_dir else None

        self._visible_idx = self._index_folder("mask_annotations")
        self._amodal_idx  = self._index_folder("circle_annotations")
        self._orcnn_idx   = self._index_folder("orcnn_annotations")

    # - indexing ------------------------------------------------------------

    def _index_folder(self, subfolder: str) -> dict[str, str]:
        """Map image_filename → json_path for one annotation subfolder."""
        out: dict[str, str] = {}
        if self._zip is not None:
            for name in self._zip.namelist():
                if name.endswith(".json") and f"/{subfolder}/" in name:
                    base = os.path.basename(name)
                    img_name = base[:-len(".json")] + ".png"
                    out[img_name] = name
        else:
            folder = self._dir / subfolder if self._dir else None
            if folder is not None and folder.exists():
                for jp in folder.glob("*.json"):
                    img_name = jp.stem + ".png"
                    out[img_name] = str(jp)
        return out

    def _read_json(self, path: str) -> dict:
        if self._zip is not None:
            with self._zip.open(path) as f:
                return json.load(f)
        with open(path) as f:
            return json.load(f)

    # - rasterisation -------------------------------------------------------

    @staticmethod
    def _rasterise(shapes: list[dict], h: int, w: int,
                   label_filter: Optional[str] = None) -> np.ndarray:
        """Rasterise a list of LabelMe shapes onto a boolean (H, W) mask.

        Polygons → cv2.fillPoly. Circles → cv2.circle with radius computed
        as the distance from the first point (centre) to the second (edge).
        Multiple shapes are combined by union.
        """
        mask = np.zeros((h, w), dtype=np.uint8)
        for shape in shapes:
            if label_filter is not None and shape.get("label") != label_filter:
                continue
            pts = shape["points"]
            kind = shape["shape_type"]
            if kind == "polygon":
                poly = np.array(pts, dtype=np.float32).round().astype(np.int32)
                poly = poly.reshape((-1, 1, 2))
                cv2.fillPoly(mask, [poly], 1)
            elif kind == "circle":
                cx, cy = pts[0]
                ex, ey = pts[1]
                r = int(round(((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5))
                cv2.circle(
                    mask,
                    (int(round(cx)), int(round(cy))),
                    r,
                    color=1,
                    thickness=-1,
                )
            # other shape types (rectangle, point, line) are ignored
        return mask.astype(bool)

    # - public API ----------------------------------------------------------

    def get_masks(
        self, filename: str
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return (visible_mask, amodal_mask) for the image filename.

        Prefers orcnn_annotations/ when present; falls back to combining
        mask_annotations/ (visible) and circle_annotations/ (amodal).
        Returns (None, None) if the filename isn't in any annotation folder.
        """
        if filename in self._orcnn_idx:
            data = self._read_json(self._orcnn_idx[filename])
            h, w = int(data["imageHeight"]), int(data["imageWidth"])
            shapes = data.get("shapes", [])
            visible = self._rasterise(shapes, h, w, label_filter=self.LABEL_VISIBLE)
            amodal  = self._rasterise(shapes, h, w, label_filter=self.LABEL_AMODAL)
            return visible, amodal

        visible = amodal = None
        if filename in self._visible_idx:
            data = self._read_json(self._visible_idx[filename])
            h, w = int(data["imageHeight"]), int(data["imageWidth"])
            visible = self._rasterise(data.get("shapes", []), h, w)
        if filename in self._amodal_idx:
            data = self._read_json(self._amodal_idx[filename])
            h, w = int(data["imageHeight"]), int(data["imageWidth"])
            amodal = self._rasterise(data.get("shapes", []), h, w)
        return visible, amodal

    def filenames(self) -> set[str]:
        """Union of all image filenames present across the annotation folders."""
        return (set(self._visible_idx)
                | set(self._amodal_idx)
                | set(self._orcnn_idx))

    # - cleanup -------------------------------------------------------------

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
