"""Configurable ground zone (where litter can land), calibrated by the administrator.

The ground is a polygon in normalised frame coordinates (0..1), so it works for any camera
placement: a trapezoid follows the floor's perspective, and the bottom of the image is NOT
assumed to be the floor. Objects are tested with their BOTTOM-CENTRE point (where they touch
the surface), not the box centre.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

DEFAULT_POLYGON = [(0.0, 0.55), (1.0, 0.55), (1.0, 1.0), (0.0, 1.0)]   # bottom 45 % of the frame
SETTING_KEY = "ground_polygon"


class GroundZone:
    def __init__(self, polygon: list[tuple[float, float]] | None = None):
        self.polygon = [(float(x), float(y)) for x, y in (polygon or DEFAULT_POLYGON)]
        if len(self.polygon) < 3:
            raise ValueError("ground polygon needs at least 3 points")

    @classmethod
    def from_settings(cls) -> "GroundZone":
        from database.db import get_setting
        raw = get_setting(SETTING_KEY)
        try:
            return cls(json.loads(raw)) if raw else cls()
        except (ValueError, TypeError):
            return cls()

    def to_json(self) -> str:
        return json.dumps([[round(x, 4), round(y, 4)] for x, y in self.polygon])

    def pixels(self, w: int, h: int) -> np.ndarray:
        return np.array([[x * w, y * h] for x, y in self.polygon], np.float32)

    def contains(self, px: float, py: float, w: int, h: int, margin_px: float = 0.0) -> bool:
        return cv2.pointPolygonTest(self.pixels(w, h), (float(px), float(py)), True) >= -margin_px

    def draw(self, img: np.ndarray, color=(110, 110, 110)) -> np.ndarray:
        h, w = img.shape[:2]
        pts = self.pixels(w, h).astype(np.int32)
        cv2.polylines(img, [pts], True, color, 1, cv2.LINE_AA)
        top = pts[np.argmin(pts[:, 1])]
        cv2.putText(img, "ground zone", (int(top[0]) + 4, int(top[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (160, 160, 160), 1, cv2.LINE_AA)
        return img
