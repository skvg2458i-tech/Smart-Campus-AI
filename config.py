"""Central configuration for Smart Campus AI.

Every tunable value lives here. Values can be overridden with environment
variables prefixed ``SCAI_`` (for example ``SCAI_CAMERA_INDEX=1``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EVIDENCE_DIR = BASE_DIR / "evidence"
RECEIPTS_DIR = BASE_DIR / "receipts"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
DB_PATH = Path(os.getenv("SCAI_DB_PATH", DATA_DIR / "smart_campus.db"))

APP_NAME = "Smart Campus AI"
APP_SUBTITLE = "Waste Detection & Violation Management - BNMIT, Bengaluru (AIML project)"
DEMO_BANNER = "DEMONSTRATION ONLY - fictional students, no real fines"


def _env(name: str, default, cast=str):
    raw = os.getenv(f"SCAI_{name}")
    if raw is None:
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass
class CameraConfig:
    index: int = _env("CAMERA_INDEX", 0, int)
    width: int = _env("CAMERA_WIDTH", 960, int)
    height: int = _env("CAMERA_HEIGHT", 540, int)
    open_timeout_s: float = 6.0
    max_consecutive_failures: int = 30


# COCO class ids that are reasonable *waste candidates*. Only these COCO
# classes are ever labelled as waste - everything else COCO detects is ignored.
# COCO cannot detect paper, wrappers or generic litter; that needs custom weights.
COCO_PERSON_ID = 0                       # COCO class 0  "person"
COCO_WASTE_CLASSES: dict[int, str] = {
    39: "plastic_bottle",   # COCO class 39 "bottle"
    41: "cup",              # COCO class 41 "cup" (disposable cups)
}
# Carried items: detected and tracked for context, NEVER treated as waste.
COCO_ITEM_CLASSES: dict[int, str] = {
    24: "backpack",         # COCO class 24
    28: "suitcase",         # COCO class 28
}

# Categories used by the custom waste model (training/ pipeline).
CUSTOM_WASTE_CATEGORIES = ["plastic_bottle", "paper", "wrapper", "food_packaging", "other_litter"]

# Display prefixes for temporary, anonymous tracking IDs:
# P- person, W- waste-type object, O- ordinary object, B- dustbin, U- unknown object.
ID_PREFIX = {"person": "P", "waste": "W", "item": "O", "bin": "B", "unknown": "U"}


DETECTOR_MODES = {
    "coco": "Standard YOLO (YOLO11n, 80 COCO classes)",
    "world": "YOLO-World open-vocabulary (YOLOv8s-worldv2 + text prompts from ai/taxonomy.yaml)",
    "custom": "Custom-trained waste model (models/waste_custom.pt) + YOLO11n for people",
}


def _auto_device() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"


@dataclass
class ModelConfig:
    # Default detector mode; the Admin Console setting (app_settings.detector_mode) overrides it.
    mode: str = _env("DETECTOR_MODE", "world")
    # Standard COCO model (people + COCO objects). Downloaded automatically from the official
    # Ultralytics GitHub release. yolo11s.pt is more accurate but ~2x slower on CPU.
    person_model: str = _env("PERSON_MODEL", str(MODELS_DIR / "yolo11n.pt"))
    # Open-vocabulary model. First use also downloads the CLIP ViT-B/32 text encoder (~340 MB,
    # cached in ~/.cache/clip); the vocabulary-baked model is then cached in models/cache/.
    world_model: str = _env("WORLD_MODEL", str(MODELS_DIR / "yolov8s-worldv2.pt"))
    # Optional custom-trained waste model (training/train.py writes it here).
    custom_waste_model: Path = Path(_env("WASTE_MODEL", str(MODELS_DIR / "waste_custom.pt")))
    trackers = {
        "coco": str(BASE_DIR / "ai" / "trackers" / "bytetrack_campus.yaml"),
        "custom": str(BASE_DIR / "ai" / "trackers" / "bytetrack_campus.yaml"),
        "world": str(BASE_DIR / "ai" / "trackers" / "bytetrack_world.yaml"),
    }
    # Inference input size per mode (frame is resized by YOLO; smaller = faster).
    imgsz = {"coco": _env("IMGSZ", 640, int), "custom": _env("IMGSZ", 640, int),
             "world": _env("WORLD_IMGSZ", 480, int)}
    # Run the detector on every Nth camera frame (1 = every frame). Skipped frames reuse the
    # last boxes for display only; analysis runs on inferred frames.
    infer_every: int = _env("INFER_EVERY", 1, int)
    # Confidence needed to START a track / to NAME an object, per mode and kind.
    thresholds = {
        "coco":   {"person": 0.40, "waste": 0.25, "item": 0.35, "bin": 0.30, "unknown": 1.01},
        "custom": {"person": 0.40, "waste": 0.25, "item": 0.35, "bin": 0.30, "unknown": 1.01},
        # open-vocabulary scores run lower; waste NAMES need more evidence than everyday objects
        "world":  {"person": 0.30, "waste": 0.30, "item": 0.20, "bin": 0.20, "unknown": 0.15},
    }
    # Confirmed tracks survive weaker frames (hand occlusion / motion blur) down to:
    keep_conf: float = _env("KEEP_CONF", 0.10, float)
    person_keep_conf: float = _env("PERSON_KEEP_CONF", 0.25, float)
    # World mode: an object the detector localises but cannot name confidently becomes UNKNOWN OBJECT.
    unknown_enabled: bool = _env("UNKNOWN_OBJECTS", True, bool)
    unknown_min_area: float = 0.002      # fraction of frame area; smaller unknown boxes are ignored
    device: str = _env("DEVICE", _auto_device())
    iou: float = 0.5

    # legacy single-value accessors (used by older code / tests)
    @property
    def tracker(self) -> str:
        return self.trackers.get(self.mode, self.trackers["coco"])

    @property
    def person_conf(self) -> float:
        return self.thresholds.get(self.mode, self.thresholds["coco"])["person"]

    @property
    def waste_conf(self) -> float:
        return self.thresholds.get(self.mode, self.thresholds["coco"])["waste"]

    @property
    def item_conf(self) -> float:
        return self.thresholds.get(self.mode, self.thresholds["coco"])["item"]


@dataclass
class ActionConfig:
    """Thresholds for the temporal littering-action baseline (see ai/action_analysis.py).

    Distances are normalised by the associated person's bounding-box height so
    they are roughly independent of how far the person is from the camera.
    """
    near_margin: float = 0.10            # expand person box by this fraction when testing "near"
    carry_min_seconds: float = 0.6       # object must move with one person at least this long
    carry_min_motion: float = 0.12       # ...and travel at least this far (x person height)
    separation_thr: float = 0.35         # object-to-person gap that counts as "separated"
    descent_thr: float = 0.15            # downward object movement (x person height)
    descent_window_s: float = 1.0
    stationary_seconds: float = 1.0      # object must stay still this long after the drop
    stationary_tol: float = 0.015        # max movement while "still" (fraction of frame height)
    ground_zone: float = 0.55            # object bottom below this fraction of frame height = ground proxy
    lost_timeout_s: float = 2.0          # possible drop + object lost this long -> uncertain
    crowd_radius: float = 0.6            # other people this close at drop time -> ambiguous association
    report_uncertain: bool = True        # create incident records for UNCERTAIN events too
    observe_seconds: float = _env("OBSERVE_SECONDS", 60.0, float)  # watch period after a suspected drop
    bin_margin: float = 0.15             # expand dustbin boxes by this fraction for "at the bin"
    report_unattributed: bool = True     # object appears on the ground with no carrier seen -> UNCERTAIN
    warmup_s: float = 10.0               # objects already there in the first seconds are not "new"
    unattributed_person_window_s: float = 5.0
    unattributed_min_age_s: float = 3.0     # ...and must have been seen (still) at least this long
    track_forget_s: float = 5.0


@dataclass
class EvidenceConfig:
    pre_seconds: float = 3.0
    post_seconds: float = 3.0
    jpeg_quality: int = 90
    cooldown_s: float = 8.0              # minimum time between two incidents


@dataclass
class FineConfig:
    default_amount: float = 200.0
    currency: str = "INR"
    min_amount: float = 50.0
    max_amount: float = 2000.0


@dataclass
class Settings:
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    fine: FineConfig = field(default_factory=FineConfig)


settings = Settings()

# Demo credentials (local only, stored hashed in SQLite at seed time).
DEMO_ADMIN_USERNAME = _env("ADMIN_USER", "admin")
DEMO_ADMIN_PASSWORD = _env("ADMIN_PASSWORD", "admin@123")
DEMO_STUDENT_PIN = _env("STUDENT_PIN", "1234")


def ensure_dirs() -> None:
    for d in (DATA_DIR, EVIDENCE_DIR, RECEIPTS_DIR, MODELS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
