"""Real YOLO / YOLO-World detection + ByteTrack tracking + waste classification.

Modes (config.DETECTOR_MODES; chosen in Admin Console > Settings)
-----------------------------------------------------------------
* ``coco``   - YOLO11n, 80 COCO classes. Only classes listed in ai/taxonomy.yaml (``coco:``)
               are used. COCO has NO paper / cardboard / wrapper / can / peel / dustbin class.
* ``world``  - YOLOv8s-worldv2 open-vocabulary detector prompted with every prompt in
               ai/taxonomy.yaml (+ generic "object" prompts). One model detects people, waste,
               ordinary objects and dustbins. The vocabulary-baked model is cached in models/cache/.
* ``custom`` - YOLO11n for people + custom-trained waste weights (models/waste_custom.pt).

Why open-vocabulary needs care: at low confidence YOLO-World will happily put a wrong name on
an object (in testing it called white headphones "drink can" at 0.26). So:
  * a track gets a NAME only once its accumulated best label reaches that kind's threshold;
  * weaker but persistent objects are shown as UNKNOWN OBJECT (never waste);
  * labels are voted per track (sum of confidences) so they don't flicker between names.

Object recognition is ONLY about what an object is. Whether it is held, carried, dropped or
disposed of is decided by the separate action-recognition module (ai/action_analysis.py).

Visibility: a box that is cut off by the frame edge, very large (object too close to the lens)
or blurred is marked LOW VISIBILITY; its waste status becomes UNCERTAIN and its label votes
count less. Box SIZE never changes an object's category.

Tracking IDs are anonymous ByteTrack numbers shown as P-001 (person), W-001 (waste-type
object), O-001 (ordinary object), B-001 (dustbin), U-001 (unknown). They identify nobody.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ai.taxonomy import DISPLAY, Entry, Taxonomy, load_taxonomy, waste_status
from config import DETECTOR_MODES, ID_PREFIX, MODELS_DIR, ModelConfig, settings
from services.logger import get_logger

log = get_logger("detector")

class ModelUnavailable(RuntimeError):
    """Raised when the selected mode's weights are missing (with instructions)."""


@dataclass
class Detection:
    category: str            # kind: "person" | "waste" | "item" | "bin" | "unknown"
    label: str               # object name, e.g. "plastic bottle", "book", "unknown object"
    conf: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
    track_id: int | None = None
    source: str = "coco"     # "coco" | "world" | "custom"
    ref: str | None = None   # display ID, e.g. "P-001" / "W-002" (None when not tracked)
    material: str = ""       # PLASTIC_WASTE ... NON_WASTE | DUSTBIN | PERSON | UNKNOWN
    raw_label: str = ""      # what the model output for this box this frame (prompt / class)
    visibility: str = "OK"   # "OK" | "LOW"
    visibility_reasons: list = field(default_factory=list)   # e.g. ["cut off by frame edge", "blurred"]
    alt_label: str = ""      # runner-up name when the label is ambiguous
    classifier_label: str = ""   # stage-2 CLIP top label for the last classified crop (raw, unfused)
    classifier_conf: float = 0.0
    identity: str = ""           # NAMED | UNKNOWN | LOW_VISIBILITY (fused track identity)
    identity_reason: str = ""

    def __post_init__(self):
        if not self.material:
            self.material = {"person": "PERSON", "waste": "OTHER_WASTE", "item": "NON_WASTE",
                             "bin": "DUSTBIN", "unknown": "UNKNOWN"}.get(self.category, "UNKNOWN")

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def name(self) -> str:
        """Display ID if tracked, else '#<track>' / '-'."""
        if self.ref:
            return self.ref
        return f"#{self.track_id}" if self.track_id is not None else "-"

    @property
    def category_display(self) -> str:
        return DISPLAY.get(self.material, self.material)

    @property
    def waste_status(self) -> str:
        if self.visibility == "LOW" and self.category not in ("person", "bin"):
            return "UNCERTAIN"
        return waste_status(self.material)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, y2

    def to_dict(self) -> dict:
        return {
            "category": self.category, "label": self.label, "material": self.material,
            "category_display": self.category_display, "waste_status": self.waste_status,
            "conf": round(self.conf, 3), "bbox": [round(v, 1) for v in self.bbox], "track_id": self.track_id,
            "ref": self.ref, "source": self.source, "raw_label": self.raw_label,
            "visibility": self.visibility, "visibility_reasons": self.visibility_reasons,
            "alt_label": self.alt_label, "classifier_label": self.classifier_label,
            "classifier_conf": round(self.classifier_conf, 3), "identity": self.identity,
            "identity_reason": self.identity_reason,
        }


@dataclass
class FrameResult:
    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0

    def _kind(self, k):
        return [d for d in self.detections if d.category == k]

    @property
    def persons(self):
        return self._kind("person")

    @property
    def waste(self):
        return self._kind("waste")

    @property
    def items(self):
        return self._kind("item")

    @property
    def bins(self):
        return self._kind("bin")

    @property
    def unknown(self):
        return self._kind("unknown")


# ------------------------------------------------------------------ model cache
_MODEL_CACHE: dict[str, object] = {}
_CACHE_LOCK = threading.Lock()


def _load_yolo(path: str):
    from ultralytics import YOLO
    with _CACHE_LOCK:
        if path not in _MODEL_CACHE:
            log.info("Loading model %s", path)
            _MODEL_CACHE[path] = YOLO(path)
        return _MODEL_CACHE[path]


def _load_world(weights: str, prompts: list[str]):
    """YOLO-World with the vocabulary baked in. The first time, CLIP encodes the prompts
    (slow); the result is saved to models/cache/ so later starts skip CLIP entirely."""
    from ultralytics import YOLO, YOLOWorld
    vocab_hash = hashlib.sha1(("\n".join(prompts) + Path(weights).name).encode()).hexdigest()[:12]
    cached = MODELS_DIR / "cache" / f"world_{vocab_hash}.pt"
    key = str(cached)
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        if cached.exists():
            log.info("Loading cached YOLO-World vocabulary model %s", cached.name)
            m = YOLO(str(cached))
            if list(m.names.values()) != prompts:     # defensive: stale cache
                cached.unlink()
                m = None
        else:
            m = None
        if m is None:
            if not Path(weights).exists():
                log.info("YOLO-World weights not found locally; Ultralytics will download %s", Path(weights).name)
            m = YOLOWorld(weights)
            t0 = time.time()
            m.set_classes(prompts)
            log.info("YOLO-World vocabulary of %d prompts encoded in %.1fs", len(prompts), time.time() - t0)
            cached.parent.mkdir(parents=True, exist_ok=True)
            m.save(str(cached))
        _MODEL_CACHE[key] = m
        return m


class _TrackLabels:
    """Per-track label voting with recency decay (old frames fade) and visibility weighting
    (low-visibility frames count less), so a wrong label from a blurred / cut-off / too-close
    view cannot dominate the object's name."""

    DECAY = 0.92                      # per observation (~half-life of 8 frames)

    def __init__(self):
        self.votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.best: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.entries: dict[str, Entry] = {}

    def add(self, tid: int, entry: Entry | None, conf: float, weight: float = 1.0) -> None:
        key = entry.name if entry else "__unknown__"
        if entry:
            self.entries[key] = entry
        v = self.votes[tid]
        for k in v:
            v[k] *= self.DECAY
        v[key] += conf * weight
        if weight >= 1.0:             # only a clear view may prove a name
            self.best[tid][key] = max(self.best[tid][key], conf)

    def decide(self, tid: int) -> tuple[Entry | None, float, Entry | None]:
        named = {k: v for k, v in self.votes[tid].items() if k != "__unknown__"}
        if not named:
            return None, 0.0, None
        ranked = sorted(named, key=named.get, reverse=True)
        best = self.entries[ranked[0]]
        runner = self.entries[ranked[1]] if len(ranked) > 1 else None
        # ambiguous: a waste name and a non-waste name are nearly tied
        if runner is not None and (best.kind == "waste") != (runner.kind == "waste") \
                and named[ranked[1]] >= 0.8 * named[ranked[0]]:
            return None, 0.0, best
        return best, self.best[tid][ranked[0]], runner

    def clear(self):
        self.votes.clear()
        self.best.clear()


def assess_visibility(frame: np.ndarray, xyxy, cfg) -> list[str]:
    """Reasons an object is poorly visible (empty = OK). Size never changes the category;
    it only lowers certainty."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    reasons = []
    edge = cfg.edge_margin_px
    if x1 <= edge or y1 <= edge or x2 >= w - edge or y2 >= h - edge:
        reasons.append("cut off by the frame edge")
    if (x2 - x1) * (y2 - y1) / float(w * h) >= cfg.too_close_area:
        reasons.append("very close to the camera")
    a, b = max(0, int(y1)), min(h, int(y2))
    c, d = max(0, int(x1)), min(w, int(x2))
    if b - a > 8 and d - c > 8:
        crop = cv2.cvtColor(frame[a:b, c:d], cv2.COLOR_BGR2GRAY)
        crop = cv2.resize(crop, (128, 128))
        if cv2.Laplacian(crop, cv2.CV_64F).var() < cfg.blur_threshold:
            reasons.append("blurred")
    return reasons


class Detector:
    def __init__(self, cfg: ModelConfig | None = None, mode: str | None = None, taxonomy: Taxonomy | None = None):
        self.cfg = cfg or settings.model
        self.mode = mode or self.cfg.mode
        if self.mode not in DETECTOR_MODES:
            raise ValueError(f"unknown detector mode {self.mode!r}")
        self.taxonomy = taxonomy or load_taxonomy()
        self.thr = dict(self.cfg.thresholds[self.mode])
        self.imgsz = self.cfg.imgsz[self.mode]
        self.tracker = self.cfg.trackers[self.mode]
        self.person_model = self.world_model = self.waste_model = None
        self._world_owners: list[Entry | None] = []
        self._coco_map: dict[int, Entry] = {}
        self._custom_map: dict[int, Entry] = {}
        t0 = time.time()
        if self.mode == "world":
            prompts, self._world_owners = self.taxonomy.world_vocab()
            self.world_model = _load_world(self.cfg.world_model, prompts)
        else:
            self.person_model = _load_yolo(self.cfg.person_model)
            self._coco_map = self.taxonomy.coco_map(self.person_model.names)
            if self.mode == "custom":
                custom = Path(self.cfg.custom_waste_model)
                if not custom.exists():
                    raise ModelUnavailable(
                        f"Custom waste weights not found at {custom}. Train them with "
                        "`python -m training.train --data datasets/waste/data.yaml` (see training/ANNOTATION_GUIDE.md) "
                        "or switch to 'world' / 'coco' mode in Admin Console > Settings.")
                self.waste_model = _load_yolo(str(custom))
                self._custom_map = self.taxonomy.custom_map(self.waste_model.names)
                # people still come from COCO; COCO waste classes are replaced by the custom model
                self._coco_map = {k: e for k, e in self._coco_map.items() if e.kind != "waste"}
        self.load_seconds = time.time() - t0
        self._labels = _TrackLabels()
        self._confirmed: set[int] = set()
        self._refs: dict[tuple[str, int], str] = {}
        self._counters: dict[str, int] = {}
        self.last_latency_ms = 0.0
        self.identifier = None      # stage-2 identification (ai/identify.Identifier); set by the pipeline

    # ------------------------------------------------------------------ info
    @property
    def model_name(self) -> str:
        if self.mode == "world":
            return Path(self.cfg.world_model).name + f" ({len(self._world_owners)} prompts)"
        if self.mode == "custom":
            return f"{Path(self.cfg.person_model).name} + {Path(self.cfg.custom_waste_model).name}"
        return Path(self.cfg.person_model).name

    def vocabulary(self) -> list[Entry]:
        """Taxonomy entries this mode can actually detect."""
        if self.mode == "world":
            return [e for e in self.taxonomy.enabled()]
        ents = {e.name: e for e in self._coco_map.values()}
        ents.update({e.name: e for e in self._custom_map.values()})
        return list(ents.values())

    def supports(self, entry_name: str) -> bool:
        return any(e.name == entry_name for e in self.vocabulary())

    def supported_classes(self) -> dict:
        vocab = self.vocabulary()
        by_cat = defaultdict(list)
        for e in vocab:
            by_cat[e.category].append(e.name)
        missing = [e.name for e in self.taxonomy.enabled() if e not in vocab and e.name not in {v.name for v in vocab}]
        return {"mode": self.mode, "model": self.model_name, "by_category": dict(by_cat),
                "unknown_objects": self.mode == "world" and self.cfg.unknown_enabled,
                "not_supported_in_this_mode": missing}

    def describe(self) -> dict:
        ident = getattr(self, "identifier", None)
        clf = getattr(ident, "clf", None)
        return {"mode": self.mode, "mode_description": DETECTOR_MODES[self.mode], "model": self.model_name,
                "device": "GPU (CUDA)" if self.cfg.device != "cpu" else "CPU", "imgsz": self.imgsz,
                "infer_every": self.cfg.infer_every, "tracker": "ByteTrack", "thresholds": self.thr,
                "load_seconds": round(self.load_seconds, 1),
                "classifier": (f"CLIP ViT-B/32 on {clf.device.upper()} ({len(clf.entries)} labels)" if clf else
                               "none - detector label + track fusion" if ident else "legacy detector voting")}

    def reset_tracking(self) -> None:
        """Clear ByteTrack state and display IDs (new camera session -> IDs restart at 001)."""
        for m in (self.person_model, self.world_model, self.waste_model):
            if m is not None and getattr(m, "predictor", None) is not None:
                m.predictor = None
        self._labels.clear()
        self._confirmed.clear()
        self._refs.clear()
        self._counters.clear()
        if getattr(self, "identifier", None) is not None:
            self.identifier.reset()

    def _ref_for(self, kind: str, tid: int) -> str:
        key = (kind, tid)
        if key not in self._refs:
            prefix = ID_PREFIX[kind]
            self._counters[prefix] = self._counters.get(prefix, 0) + 1
            self._refs[key] = f"{prefix}-{self._counters[prefix]:03d}"
        return self._refs[key]

    # ---------------------------------------------------------------- detect
    def _run(self, model, frame, classes, conf, track: bool, agnostic: bool = False):
        kwargs = dict(classes=classes, conf=conf, iou=self.cfg.iou, imgsz=self.imgsz, device=self.cfg.device,
                      verbose=False, agnostic_nms=agnostic)
        if track:
            return model.track(frame, persist=True, tracker=self.tracker, **kwargs)[0]
        return model.predict(frame, **kwargs)[0]

    @staticmethod
    def _boxes(result):
        b = result.boxes
        if b is None or len(b) == 0:
            return []
        xyxy = b.xyxy.cpu().numpy()
        confs = b.conf.cpu().numpy()
        clss = b.cls.cpu().numpy().astype(int)
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else [None] * len(b)
        return list(zip(xyxy, confs, clss, ids))

    def _accept(self, kind: str, conf: float, tid: int | None, track: bool) -> bool:
        need = self.thr.get(kind, 1.01)
        if not track or tid is None:
            return conf >= need
        if tid in self._confirmed:
            keep = self.cfg.person_keep_conf if kind == "person" else self.cfg.keep_conf
            return conf >= keep
        if conf >= need:
            self._confirmed.add(tid)
            return True
        return False

    def _classify(self, entry: Entry | None, conf: float, tid: int | None, track: bool, frame_area: float,
                  xyxy, low_vis: bool = False) -> tuple[Entry | None, str] | None:
        """Decide (entry, kind) for one box; None = drop it."""
        self._last_alt = None
        if track and tid is not None:
            self._labels.add(tid, entry, conf, weight=0.3 if low_vis else 1.0)
            best, best_conf, alt = self._labels.decide(tid)
            self._last_alt = alt
            # a name is only used once that name itself has reached its kind's threshold on this track
            if best is not None and best_conf >= self.thr.get(best.kind, 1.01):
                return best, best.kind
        elif entry is not None and conf >= self.thr.get(entry.kind, 1.01) and not low_vis:
            return entry, entry.kind
        # not confidently nameable -> UNKNOWN OBJECT (world mode only, never a person)
        if self.mode == "world" and self.cfg.unknown_enabled and (entry is None or entry.kind != "person"):
            x1, y1, x2, y2 = xyxy
            if (x2 - x1) * (y2 - y1) / frame_area >= self.cfg.unknown_min_area:
                return None, "unknown"
        return None

    def detect(self, frame: np.ndarray, track: bool = True, t: float | None = None) -> FrameResult:
        t0 = time.perf_counter()
        out: list[Detection] = []
        h, w = frame.shape[:2]
        area = float(h * w)
        floor = min(self.cfg.keep_conf, self.thr.get("unknown", 1.0)) if track else \
            min(v for v in self.thr.values())
        if self.mode == "world":
            res = self._run(self.world_model, frame, None, floor, track, agnostic=True)
            boxes = [(xyxy, c, self._world_owners[k] if k < len(self._world_owners) else None, tid,
                      self.world_model.names.get(k, str(k)), "world") for xyxy, c, k, tid in self._boxes(res)]
        else:
            res = self._run(self.person_model, frame, sorted(self._coco_map), floor, track)
            boxes = [(xyxy, c, self._coco_map.get(k), tid, self.person_model.names.get(k, str(k)), "coco")
                     for xyxy, c, k, tid in self._boxes(res)]
            if self.waste_model is not None:
                res_w = self._run(self.waste_model, frame, None, floor, track)
                boxes += [(xyxy, c, self._custom_map.get(k), None if tid is None else 100000 + tid,
                           self.waste_model.names.get(k, str(k)), "custom") for xyxy, c, k, tid in self._boxes(res_w)]
        if getattr(self, "identifier", None) is not None and track:
            out = self._identify(frame, boxes, area, time.time() if t is None else t)
            self.last_latency_ms = (time.perf_counter() - t0) * 1000
            return FrameResult(out, self.last_latency_ms)
        for xyxy, c, entry, tid, raw, source in boxes:
            c = float(c)
            vis = [] if (entry is not None and entry.kind == "person") else assess_visibility(frame, xyxy, self.cfg)
            decided = self._classify(entry, c, tid, track, area, xyxy, low_vis=bool(vis))
            if decided is None:
                continue
            ent, kind = decided
            if not self._accept(kind, c, tid, track):
                continue
            label = ent.name if ent else "unknown object"
            material = ent.category if ent else "UNKNOWN"
            ref = self._ref_for(kind, tid) if (track and tid is not None) else None
            alt = self._last_alt.name if (self._last_alt is not None and ent is None) else ""
            out.append(Detection(kind, label, c, tuple(map(float, xyxy)), tid, source, ref, material, raw,
                                 "LOW" if vis else "OK", vis, alt))
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return FrameResult(out, self.last_latency_ms)

    def _identify(self, frame, boxes, area: float, t: float) -> list[Detection]:
        """Two-stage path: the detector only LOCATES non-person objects; the identifier names them."""
        from ai.identify import LOW, NAMED, crop_quality
        icfg = self.identifier.cfg
        out, cands = [], []
        obj_thr = min(v for k, v in self.thr.items() if k in ("waste", "item", "bin", "unknown"))
        for xyxy, c, entry, tid, raw, source in boxes:
            c = float(c)
            bbox = tuple(map(float, xyxy))
            if entry is not None and entry.kind == "person":
                if self._accept("person", c, tid, True):
                    out.append(Detection("person", "person", c, bbox, tid, source,
                                         self._ref_for("person", tid) if tid is not None else None, "PERSON", raw))
                continue
            if tid is None or (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / area < self.cfg.unknown_min_area:
                continue
            if tid not in self._confirmed:
                if c < obj_thr:
                    continue
                self._confirmed.add(tid)
            elif c < self.cfg.keep_conf:
                continue
            cands.append((tid, bbox, entry, c, raw, source))
        self.identifier.observe(frame, [(tid, bbox, entry, c) for tid, bbox, entry, c, _, _ in cands], t)
        for tid, bbox, entry, c, raw, source in cands:
            ob = self.identifier.decide(tid, t)
            q = crop_quality(frame, bbox, icfg)
            if ob.status == NAMED:
                ent, kind = ob.entry, ob.entry.kind
                label, material = ent.name, ent.category
            else:
                ent, kind, label, material = None, "unknown", "unknown object", "UNKNOWN"
            r = self.identifier.raw.get(tid)
            clf_label = (r.entry.name if r and r.entry and not r.top_is_background else
                         "background/hand" if r else "")
            vis = q or ([ob.reason] if ob.status == LOW else [])
            out.append(Detection(kind, label, c, bbox, tid, source, self._ref_for(kind, tid), material, raw,
                                 "LOW" if vis else "OK", vis, ob.alt.name if (ob.alt and ent is None) else "",
                                 clf_label, float(r.prob) if r else 0.0, ob.status, ob.reason))
        return out
