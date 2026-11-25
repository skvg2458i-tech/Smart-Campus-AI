"""Optional SAM 2 boundary refinement for saved UNKNOWN OBJECT images.

SAM 2 (Segment Anything 2) outlines WHERE an object is, given a box prompt. It does NOT
recognise WHAT the object is - it adds no class name. Measured on this laptop's CPU,
SAM 2.1-tiny takes ~3 s per object, so it is used only on demand from the AI Test Lab,
never in the live loop. Weights (sam2.1_t.pt) come from the official Ultralytics release.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np

from config import MODELS_DIR
from services.logger import get_logger

log = get_logger("segmentation")
_SAM = None
_LOCK = threading.Lock()


def _sam():
    global _SAM
    with _LOCK:
        if _SAM is None:
            from ultralytics import SAM
            _SAM = SAM(str(MODELS_DIR / "sam2.1_t.pt"))
        return _SAM


def outline_unknown(obj: dict) -> str | None:
    """Draw the SAM 2 mask of an unknown object onto its full frame; returns the image path."""
    frame_path = obj.get("frame_path")
    if not frame_path or not Path(frame_path).exists():
        return None
    frame = cv2.imread(frame_path)
    x1, y1, x2, y2 = map(int, json.loads(obj["bbox"]))
    res = _sam()(frame, bboxes=[x1, y1, x2, y2], verbose=False)[0]
    if res.masks is None or len(res.masks) == 0:
        return None
    mask = res.masks.data[0].cpu().numpy().astype(bool)
    if mask.shape != frame.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0])).astype(bool)
    over = frame.copy()
    over[mask] = (0.5 * over[mask] + 0.5 * np.array([60, 200, 60])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(over, contours, -1, (60, 255, 60), 2)
    pad = 40
    h, w = frame.shape[:2]
    crop = over[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    cv2.putText(crop, "SAM 2 boundary (no class)", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    out = Path(obj["image_path"]).with_name(Path(obj["image_path"]).stem + "_sam2.jpg")
    cv2.imwrite(str(out), crop)
    log.info("SAM 2 outline saved for %s", obj["ref"])
    return str(out)
