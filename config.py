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
        # open-vocabulary scores run lower. Waste and everyday-object names need the SAME evidence:
        # an asymmetric threshold made unsure close-up objects default to NON-WASTE (bug, fixed).
        "world":  {"person": 0.30, "waste": 0.28, "item": 0.28, "bin": 0.25, "unknown": 0.15},
    }
    # Confirmed tracks survive weaker frames (hand occlusion / motion blur) down to:
    keep_conf: float = _env("KEEP_CONF", 0.10, float)
    person_keep_conf: float = _env("PERSON_KEEP_CONF", 0.25, float)
    # World mode: an object the detector localises but cannot name confidently becomes UNKNOWN OBJECT.
    unknown_enabled: bool = _env("UNKNOWN_OBJECTS", True, bool)
    unknown_min_area: float = 0.002      # fraction of frame area; smaller unknown boxes are ignored
    # Visibility (object recognition): these only lower certainty, never change the category.
    edge_margin_px: int = 3              # box touching the frame edge -> "cut off"
    too_close_area: float = 0.35         # informational only: a CLOSE but sharp, uncut object is still named
    blur_threshold: float = 35.0         # Laplacian variance of the 128x128 crop below this -> "blurred"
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
    """Thresholds for action recognition (ai/action_analysis.py). Distances in *hand sizes*
    are relative to the detected hand; distances in *H* are fractions of the frame height."""
    # --- hand / object association
    hand_near: float = 0.6               # object within 0.6 hand sizes of a palm = "in the hand"
    held_min_s: float = 0.3              # in hand this long -> OBJECT_HELD
    carry_motion: float = 0.06           # held object moved >= 6 % of H in 1 s -> OBJECT_CARRIED
    near_margin: float = 0.10            # person-box margin used only when no hand is visible
    # --- release / fall / ground
    release_min_s: float = 0.25          # out of the hand at least this long ...
    release_gap: float = 1.2             # ... and >= 1.2 hand sizes away from the holding hand
    hand_lost_timeout_s: float = 1.5     # held object, hand vanished, object still -> put down unseen (no event)
    fall_speed: float = 0.25             # downward speed of the bottom-centre, H per second
    fall_min: float = 0.06               # total descent after release, H
    settle_s: float = 0.8                # stationary this long = settled
    stationary_tol: float = 0.015        # max movement while "still" (H)
    pickup_lift: float = 0.04            # object lifted this much while in a hand = picked up (H)
    crowd_hand_gap: float = 2.0          # another person's hand this close at release = ambiguous
    # --- bookkeeping
    lost_timeout_s: float = 1.5
    track_forget_s: float = 5.0
    unknown_person_window_s: float = 2.0  # no person seen this long before a fall -> UNKNOWN_PERSON
    observe_seconds: float = _env("OBSERVE_SECONDS", 60.0, float)  # watch period after an incident
    bin_margin: float = 0.15             # (legacy, unused) - disposal now needs verified entry, see below
    bin_memory_s: float = 120.0          # a detected dustbin is remembered this long (people stand in front of it)
    bin_opening_above: float = 0.35      # opening band: from 35 % of the bin height ABOVE its rim ...
    bin_opening_below: float = 0.35      # ... to 35 % below the rim
    bin_inset: float = 0.10              # "inside the bin" = bin box shrunk by 10 % on every side
    disposal_confirm_s: float = 1.5      # vanished through the opening and not back within this time = disposed
    report_uncertain: bool = True        # create incident records for UNCERTAIN / UNKNOWN_PERSON too
    report_lost_falls: bool = True       # released + falling + left view -> UNCERTAIN (ground not seen)
    ground_zone: float = 0.55            # default ground polygon = frame below this line (Admin can redraw)
    save_unknown_images: bool = True     # review image for UNKNOWN objects - never while held / near a hand


@dataclass
class EvidenceConfig:
    buffer_seconds: float = 12.0         # circular in-memory frame buffer (JPEG-compressed)
    buffer_jpeg_quality: int = 80
    pre_seconds: float = 2.0             # pre-event frame / clip start: this long before the release
    post_seconds: float = 3.0            # post-event frame / clip end: this long after ground contact
    jpeg_quality: int = 90
    cooldown_s: float = 3.0              # minimum time between two incidents (one-per-cycle is enforced per object)


@dataclass
class FineConfig:
    default_amount: float = 200.0
    currency: str = "INR"
    min_amount: float = 50.0
    max_amount: float = 2000.0


@dataclass
class IdentifyConfig:
    """Stage-2 object identification (ai/identify.py): CLIP crop classifier + track label fusion."""
    classifier: str = _env("CLASSIFIER", "clip")         # "clip" | "none" (fall back to the detector's label)
    # Official OpenAI CLIP ViT-B/32 weights (SHA-256 40d36571...), stored locally - see README.
    weights: str = _env("CLIP_WEIGHTS", str(BASE_DIR / "weights" / "clip" / "ViT-B-32.pt"))
    device: str = _env("CLIP_DEVICE", "auto")            # auto = CUDA if available, else CPU
    input_size: int = 224                                 # CLIP ViT-B/32 input (fixed by the model)
    min_prob: float = _env("CLIP_MIN_PROB", 0.40, float)  # best label below this -> UNKNOWN OBJECT
    margin: float = _env("CLIP_MARGIN", 0.15, float)      # best - second below this -> UNKNOWN (ambiguous)
    background_max: float = 0.50                          # hand/face/wall/floor/blur classes above this -> UNKNOWN
    min_crop_px: int = 28                                 # shorter crop side below this -> LOW VISIBILITY
    edge_margin_px: int = 3                               # crop touching the frame edge -> LOW VISIBILITY
    blur_threshold: float = 35.0                          # Laplacian variance below this -> LOW VISIBILITY
    classify_every_s: float = _env("CLASSIFY_EVERY_S", 0.6, float)  # per track (CPU: ~100-150 ms per crop)
    max_crops_per_frame: int = _env("MAX_CROPS_PER_FRAME", 2, int)
    asynchronous: bool = True                             # classify in a background thread (live loop never waits)
    # track label fusion
    window_s: float = 3.0                                 # only observations from the last 3 s count
    half_life_s: float = 1.0                              # older observations weigh less
    min_clear_obs: int = 2                                # a name needs >= 2 clear recent views
    min_share: float = 0.65                               # ... and >= 65 % of the recent (time-weighted) clear evidence
    detector_name_conf: float = 0.30                      # fallback (no classifier): detector label confidence


@dataclass
class Settings:
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    identify: IdentifyConfig = field(default_factory=IdentifyConfig)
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
