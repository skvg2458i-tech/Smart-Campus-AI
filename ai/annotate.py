"""Draw detections, tracking IDs, confidences, activity / event states and HUD on frames."""
from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np

from ai.detector import Detection

PERSON_COLOR = (235, 160, 40)     # BGR - blue
WASTE_COLOR = (40, 200, 255)      # amber - waste-type object
ITEM_COLOR = (110, 190, 60)       # green - ordinary (non-waste) object
BIN_COLOR = (200, 90, 160)        # purple - dustbin
UNKNOWN_COLOR = (150, 150, 150)   # grey - unknown object (never waste)
STATE_COLORS = {
    "OBJECT_DETECTED": WASTE_COLOR,
    "OBJECT_HELD": WASTE_COLOR,
    "OBJECT_CARRIED": WASTE_COLOR,
    "OBJECT_RELEASED": (0, 140, 255),
    "OBJECT_FALLING": (0, 90, 255),
    "OBJECT_ON_GROUND": (0, 90, 255),
    "AWAITING_ADMIN_REVIEW": (40, 40, 230),
    "DISPOSED_IN_DUSTBIN": (110, 190, 60),
}
HAND_COLOR = (60, 220, 255)


def _label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y = max(th + 6, y)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def stamp(img: np.ndarray, text: str | None = None) -> np.ndarray:
    """Burn a timestamp (and optional text) into the bottom-left corner."""
    text = text or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    h = img.shape[0]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (0, h - th - 12), (tw + 12, h), (20, 20, 20), -1)
    cv2.putText(img, text, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw(frame: np.ndarray, detections: list[Detection], obj_states: dict | None = None,
         fps: float | None = None, status: str = "", ground_zone: float | None = None, ground=None,
         hands=None) -> np.ndarray:
    img = frame.copy()
    obj_states = obj_states or {}
    h, w = img.shape[:2]
    if ground is not None:
        ground.draw(img)
    elif ground_zone is not None:
        gy = int(ground_zone * h)
        cv2.line(img, (0, gy), (w, gy), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.putText(img, "ground zone", (6, gy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
    for hd in hands or []:
        x1, y1, x2, y2 = map(int, hd.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), HAND_COLOR, 1)
        cv2.circle(img, (int(hd.x), int(hd.y)), 4, HAND_COLOR, -1)
    for d in detections:
        x1, y1, x2, y2 = map(int, d.bbox)
        if d.category == "person":
            color = PERSON_COLOR
            text = f"PERSON {d.name} {d.conf:.2f}"
        elif d.category == "item":
            color = ITEM_COLOR
            text = f"{d.name} {d.label} {d.conf:.2f} (non-waste)"
        elif d.category == "bin":
            color = BIN_COLOR
            text = f"DUSTBIN {d.name} {d.conf:.2f}"
        elif d.category == "unknown":
            color = UNKNOWN_COLOR
            text = f"UNKNOWN OBJECT {d.name} {d.conf:.2f}"
        else:
            st = obj_states.get(d.track_id, {})
            state = st.get("state", "OBJECT_DETECTED")
            color = STATE_COLORS.get(state, WASTE_COLOR)
            text = f"{d.category_display}: {d.label} {d.name} {d.conf:.2f}"
            if state in ("OBJECT_HELD", "OBJECT_CARRIED"):
                text += f" | {state.replace('OBJECT_', '')}" + (f" by {st['carrier']}" if st.get("carrier") else "") \
                    + " (in use)"
            elif state not in ("OBJECT_DETECTED", ""):
                text += f" | {state}"
        if getattr(d, "visibility", "OK") == "LOW" and d.category != "person":
            text += " | LOW VISIBILITY"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        _label(img, text, x1, y1, color)
    hud = []
    if fps is not None:
        hud.append(f"FPS {fps:4.1f}")
    if status:
        hud.append(status)
    if hud:
        txt = "  |  ".join(hud)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (0, 0), (tw + 16, th + 14), (20, 20, 20), -1)
        cv2.putText(img, txt, (8, th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def crop(frame: np.ndarray, bbox, pad: float = 0.15, min_size: int = 64) -> np.ndarray:
    """Crop a box (with padding) out of a raw frame; tiny boxes are grown to min_size."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = max(bw * (1 + 2 * pad), min_size), max(bh * (1 + 2 * pad), min_size)
    a, b = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
    c, d = int(min(w, cx + bw / 2)), int(min(h, cy + bh / 2))
    return frame[b:d, a:c].copy()


def label_crop(img: np.ndarray, title: str, when: str) -> np.ndarray:
    """Add a caption bar (ID + timestamp) above an evidence crop."""
    scale = max(1.0, 240 / max(1, img.shape[1]))
    if scale > 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    bar = np.full((44, img.shape[1], 3), 25, np.uint8)
    cv2.putText(bar, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, when, (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([bar, img])
