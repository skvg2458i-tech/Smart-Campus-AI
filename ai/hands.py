"""Hand detection for hand/object association (action recognition, module B).

Evaluated on this laptop (CPU, webcam at desk distance, 26 Nov 2026):
  * YOLO11n-pose wrist keypoints: 33-71 ms/frame, but 0 visible wrists in 15 frames -
    pose needs elbows/shoulders in view, which a close laptop webcam rarely gives.
  * MediaPipe Hand Landmarker (Tasks API, float16): 44 ms/frame at 640x360, a hand found
    in 99% of frames  -> chosen.
The model file models/hand_landmarker.task is Google's official MediaPipe model
(storage.googleapis.com/mediapipe-models/hand_landmarker/...). If MediaPipe or the model is
missing, HandTracker.available is False and the analysis marks associations UNCERTAIN.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from config import MODELS_DIR
from services.logger import get_logger

log = get_logger("hands")
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/"
             "hand_landmarker.task")
PALM_POINTS = (0, 5, 9, 13, 17)      # wrist + finger bases


@dataclass
class Hand:
    x: float                          # palm centre (pixels, full frame)
    y: float
    bbox: tuple[float, float, float, float]
    score: float
    person_tid: int | None = None     # person whose box contains the hand (set by the analyser)

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(8.0, float(np.hypot(x2 - x1, y2 - y1)))


class HandTracker:
    def __init__(self, max_hands: int = 4, width: int = 640, min_conf: float = 0.4):
        self.available = False
        self.error = None
        self.width = width
        self._t0 = time.time()
        self._last_ms = -1
        self.last_latency_ms = 0.0
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"{MODEL_PATH.name} missing - download it from {MODEL_URL}")
            opts = vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO, num_hands=max_hands,
                min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
                min_tracking_confidence=min_conf)
            self._mp = mp
            self._lm = vision.HandLandmarker.create_from_options(opts)
            self.available = True
        except Exception as exc:  # pragma: no cover - depends on local install
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("Hand tracking unavailable: %s", self.error)

    def detect(self, frame: np.ndarray) -> list[Hand]:
        if not self.available:
            return []
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        scale = self.width / w
        small = cv2.resize(frame, (self.width, int(h * scale)))
        ms = int((time.time() - self._t0) * 1000)
        ms = max(ms, self._last_ms + 1)            # VIDEO mode needs strictly increasing timestamps
        self._last_ms = ms
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        res = self._lm.detect_for_video(img, ms)
        out = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            xs = np.array([p.x for p in lms]) * w
            ys = np.array([p.y for p in lms]) * h
            cx = float(np.mean(xs[list(PALM_POINTS)]))
            cy = float(np.mean(ys[list(PALM_POINTS)]))
            out.append(Hand(cx, cy, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                            float(hd[0].score) if hd else 0.5))
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return out
