"""
load_lar_masks.py - CVAT XML mask loader for Hardy 2024 LAR Broccoli dataset.

Hardy's annotations are CVAT video XML. The structure is one ``<track>``
element per unique broccoli head, containing one ``<polygon>`` per frame
the head appears in. This is fundamentally different from Blok's per-image
LabelMe JSON (one file per image, one polygon per visible head), so it
needs its own loader.

Self-contained: depends only on numpy + opencv-python + xml from stdlib.

Usage::

    loader = LARGTLoader(xml_path=".../RealSense_A_Annotated.xml")
    print(loader.tracks())                      # list[int], unique heads
    print(loader.frames_with_annotations())     # list[int], frames with >= 1 polygon

    mask = loader.get_mask(frame_idx=648, image_shape=(720, 1280))
    # boolean ndarray, union of all polygons in that frame (visible masks only)

    track_mask = loader.get_track_mask(track_id=3, frame_idx=648,
                                       image_shape=(720, 1280))
    # boolean ndarray, mask of one specific track in that frame

Track IDs are the natural clustering unit for cluster bootstrap CIs (each
track = one unique broccoli head photographed across many frames), the LAR
analogue of Blok's plant ID.

Hardy does NOT provide amodal masks - only the largest visible region of
each head is annotated. Mask R-CNN can be evaluated against this loader's
output directly; ORCNN amodal output should also be compared against this
visible GT (it's the only GT Hardy provides), with the understanding that
the comparison is conservative for ORCNN by construction.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
import cv2


class LARGTLoader:
    """CVAT XML visible-mask loader for one Hardy LAR camera subset."""

    LABEL = "Broccoli Head"

    def __init__(self, xml_path: str):
        self.xml_path = Path(xml_path)
        self._by_frame: dict[int, list[dict]] = {}
        self._by_track: dict[int, list[int]] = {}
        self._load()

    # ---- loading -----------------------------------------------------------

    def _load(self) -> None:
        tree = ET.parse(self.xml_path)
        root = tree.getroot()
        for track_node in root.findall("track"):
            if track_node.get("label", "").strip() != self.LABEL:
                continue
            track_id = int(track_node.get("id"))
            for poly_node in track_node.findall("polygon"):
                # Skip frames marked outside=1 (CVAT convention for "track is
                # not visible in this frame"). Such polygons are placeholder.
                if poly_node.get("outside", "0") == "1":
                    continue
                frame = int(poly_node.get("frame"))
                points_str = poly_node.get("points", "")
                if not points_str:
                    continue
                pts = []
                for pair in points_str.split(";"):
                    pair = pair.strip()
                    if not pair:
                        continue
                    x_str, y_str = pair.split(",")
                    pts.append([float(x_str), float(y_str)])
                if len(pts) < 3:
                    continue  # not a valid polygon
                points = np.asarray(pts, dtype=np.float32)
                entry = {"track_id": track_id, "points": points}
                self._by_frame.setdefault(frame, []).append(entry)
                self._by_track.setdefault(track_id, []).append(frame)
        for tid in self._by_track:
            self._by_track[tid] = sorted(set(self._by_track[tid]))

    # ---- introspection -----------------------------------------------------

    def tracks(self) -> list[int]:
        return sorted(self._by_track.keys())

    def n_tracks(self) -> int:
        return len(self._by_track)

    def frames_with_annotations(self) -> list[int]:
        return sorted(self._by_frame.keys())

    def get_annotated_frames(self, track_id: int) -> list[int]:
        return self._by_track.get(track_id, [])

    def get_tracks_in_frame(self, frame_idx: int) -> list[int]:
        return [e["track_id"] for e in self._by_frame.get(frame_idx, [])]

    # ---- mask rasterisation ------------------------------------------------

    def get_mask(self, frame_idx: int, image_shape: tuple[int, int]) -> Optional[np.ndarray]:
        """Union of all polygons in this frame as a boolean mask.

        Returns None if the frame has no annotations.
        """
        entries = self._by_frame.get(frame_idx)
        if not entries:
            return None
        H, W = image_shape
        mask = np.zeros((H, W), dtype=np.uint8)
        for entry in entries:
            pts = entry["points"].round().astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
        return mask.astype(bool)

    def get_track_mask(
        self,
        track_id: int,
        frame_idx: int,
        image_shape: tuple[int, int],
    ) -> Optional[np.ndarray]:
        """Mask of ONE specific track in this frame. Returns None if absent."""
        entries = self._by_frame.get(frame_idx)
        if not entries:
            return None
        for entry in entries:
            if entry["track_id"] == track_id:
                H, W = image_shape
                mask = np.zeros((H, W), dtype=np.uint8)
                pts = entry["points"].round().astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
                return mask.astype(bool)
        return None
