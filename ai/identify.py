"""Object identification (stage 2 of object recognition).

Pipeline:
  1. Detector  (ai/detector.py)  - LOCATES and tracks object regions (YOLO-World / YOLO + ByteTrack).
  2. Crop classifier (this file) - NAMES each sufficiently visible crop with CLIP ViT-B/32 against
                                   the taxonomy's candidate labels + explicit background classes.
  3. Track identity (this file)  - fuses recent, clear crop observations into one stable label.
  4. Waste classifier (ai/taxonomy.py waste_status) - maps the name to waste / non-waste / uncertain.
  5. Action analyser (ai/action_analysis.py) - held / carried / released / dropped / disposed.

Rules
  * crop too small, cut off by the frame edge or blurred  -> LOW VISIBILITY (no name)
  * best match is a background class (hand, face, wall, floor, blur) -> UNKNOWN OBJECT
  * best probability < min_prob, or best - second < margin  -> UNKNOWN OBJECT (never force a label)
  * a track keeps a name only while RECENT clear observations support it; votes decay with time,
    so an early wrong label cannot persist; conflicting recent views -> UNKNOWN OBJECT
  * box size alone never changes the category (a close, sharp, fully visible object is named normally)

Model: OpenAI CLIP ViT-B/32 (weights: openaipublic.azureedge.net/clip/models/40d36571.../ViT-B-32.pt,
SHA-256 40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af), loaded from a LOCAL file
with the `clip` package (Ultralytics fork, AGPL-3.0 like Ultralytics; original OpenAI CLIP code MIT).
Measured on this laptop's CPU: 93-148 ms per crop -> run asynchronously and rate-limited per track.
Nothing leaves the machine.
"""
from __future__ import annotations

import hashlib
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ai.taxonomy import Entry, Taxonomy
from services.logger import get_logger

log = get_logger("identify")

# Background classes absorb crops that are not a nameable object (prevents forcing a label).
BACKGROUND_PROMPTS = [
    "a photo of a human hand", "a photo of fingers", "a photo of a person's face", "a photo of a person",
    "a photo of a blank wall", "a photo of the floor", "a photo of a bed sheet", "a blurry photo",
    "a photo of a ceiling", "a photo of a curtain",
]
TEMPLATES = ["a photo of a {}", "a close-up photo of a {}"]

NAMED, UNKNOWN, LOW = "NAMED", "UNKNOWN", "LOW_VISIBILITY"


@dataclass
class CropResult:
    """Raw classifier output for one crop."""
    entry: Entry | None            # best object entry (None if a background class won)
    prob: float                    # probability of the best object entry
    alt: Entry | None              # runner-up object entry
    alt_prob: float
    background_prob: float         # total probability of background classes
    top_is_background: bool


@dataclass
class Observation:
    t: float
    status: str                    # NAMED | UNKNOWN | LOW_VISIBILITY
    entry: Entry | None
    prob: float
    reason: str
    alt: Entry | None = None
    source: str = "classifier"     # "classifier" | "detector"


def decide_crop(res: CropResult | None, quality: list[str], cfg, t: float = 0.0) -> Observation:
    """Turn one classifier result + crop quality into an observation (never forces a label)."""
    if quality:
        return Observation(t, LOW, None, 0.0, "low visibility: " + ", ".join(quality))
    if res is None:
        return Observation(t, UNKNOWN, None, 0.0, "not classified")
    if res.top_is_background or res.background_prob >= cfg.background_max:
        return Observation(t, UNKNOWN, None, res.prob, f"crop looks like background/hand ({res.background_prob:.2f})",
                           res.entry)
    if res.entry is None or res.prob < cfg.min_prob:
        return Observation(t, UNKNOWN, None, res.prob, f"low confidence ({res.prob:.2f})", res.entry)
    if res.alt is not None and res.prob - res.alt_prob < cfg.margin:
        return Observation(t, UNKNOWN, None, res.prob,
                           f"ambiguous: {res.entry.name} {res.prob:.2f} vs {res.alt.name} {res.alt_prob:.2f}", res.entry)
    return Observation(t, NAMED, res.entry, res.prob, f"{res.entry.name} {res.prob:.2f}", res.alt)


def crop_quality(frame: np.ndarray, xyxy, cfg) -> list[str]:
    """Reasons a crop is not reliable enough to name. Size alone only matters when TOO SMALL to see."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    reasons = []
    if min(x2 - x1, y2 - y1) < cfg.min_crop_px:
        reasons.append("too small")
    e = cfg.edge_margin_px
    if x1 <= e or y1 <= e or x2 >= w - e or y2 >= h - e:
        reasons.append("cut off by the frame edge")
    a, b, c, d = max(0, int(y1)), min(h, int(y2)), max(0, int(x1)), min(w, int(x2))
    if b - a > 8 and d - c > 8:
        g = cv2.resize(cv2.cvtColor(frame[a:b, c:d], cv2.COLOR_BGR2GRAY), (128, 128))
        if cv2.Laplacian(g, cv2.CV_64F).var() < cfg.blur_threshold:
            reasons.append("blurred")
    return reasons


class TrackIdentity:
    """Fuses recent observations per track into one label with time decay."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.obs: dict[int, deque] = {}

    def add(self, tid: int, ob: Observation) -> None:
        self.obs.setdefault(tid, deque(maxlen=60)).append(ob)

    def clear(self) -> None:
        self.obs.clear()

    def decide(self, tid: int, t: float) -> Observation:
        cfg = self.cfg
        recent = [o for o in self.obs.get(tid, ()) if t - o.t <= cfg.window_s]
        if not recent:
            return Observation(t, UNKNOWN, None, 0.0, "identifying..." if tid not in self.obs else "no recent view")
        clear = [o for o in recent if o.status == NAMED]
        if not clear:
            low = [o for o in recent if o.status == LOW]
            last = recent[-1]
            return Observation(t, LOW if low and last.status == LOW else UNKNOWN, None, 0.0, last.reason, last.alt)
        score, count, probs = {}, {}, {}
        for o in clear:
            w = 0.5 ** ((t - o.t) / cfg.half_life_s)
            score[o.entry.name] = score.get(o.entry.name, 0.0) + w * o.prob
            count[o.entry.name] = count.get(o.entry.name, 0) + 1
            probs.setdefault(o.entry.name, []).append(o.prob)
            probs[o.entry.name + "#e"] = [o.entry]
        best = max(score, key=score.get)
        total = sum(score.values())
        share = score[best] / total if total else 0.0
        entry = probs[best + "#e"][0]
        runner = sorted(score, key=score.get, reverse=True)[1] if len(score) > 1 else None
        if count[best] < cfg.min_clear_obs:
            return Observation(t, UNKNOWN, None, 0.0, f"needs {cfg.min_clear_obs} clear views ({best} seen {count[best]}x)",
                               entry)
        if share < cfg.min_share:
            return Observation(t, UNKNOWN, None, 0.0, f"conflicting views: {best} {share:.0%} vs {runner}", entry)
        return Observation(t, NAMED, entry, float(np.mean(probs[best])),
                           f"{best} in {count[best]} recent clear views ({share:.0%})",
                           probs[runner + "#e"][0] if runner else None)


# ---------------------------------------------------------------- CLIP classifier
class CropClassifier:
    """CLIP ViT-B/32 zero-shot crop classifier over the taxonomy's labels (local weights only)."""

    def __init__(self, taxonomy: Taxonomy, cfg, cache_dir: Path):
        import clip  # Ultralytics' CLIP package (installed with ultralytics' YOLO-World support)
        import torch

        self.torch = torch
        self.cfg = cfg
        weights = Path(cfg.weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"CLIP weights not found at {weights}. Download the official file from "
                "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt "
                f"and save it as {weights}")
        self.device = "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else \
            ("cpu" if cfg.device == "auto" else cfg.device)
        t0 = time.time()
        self.model, _ = clip.load(str(weights), device=self.device)
        self.model.eval()
        self.entries = [e for e in taxonomy.enabled() if e.category != "PERSON"]
        self.prompts, self.owner = [], []            # owner: index into entries, or -1 = background
        for i, e in enumerate(self.entries):
            for p in e.prompts:
                for tpl in TEMPLATES:
                    self.prompts.append(tpl.format(p))
                    self.owner.append(i)
        for p in BACKGROUND_PROMPTS:
            self.prompts.append(p)
            self.owner.append(-1)
        self.owner_t = torch.tensor(self.owner)
        key = hashlib.sha1(("\n".join(self.prompts) + weights.name).encode()).hexdigest()[:12]
        cache = Path(cache_dir) / f"clip_text_{key}.pt"
        if cache.exists():
            self.text = torch.load(cache, map_location=self.device)
        else:
            with torch.no_grad():
                feats = []
                for i in range(0, len(self.prompts), 64):
                    feats.append(self.model.encode_text(clip.tokenize(self.prompts[i:i + 64]).to(self.device)).float())
                text = torch.cat(feats)
                self.text = text / text.norm(dim=-1, keepdim=True)
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.text.cpu(), cache)
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
        self.std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
        self.load_seconds = time.time() - t0
        self.last_latency_ms = 0.0
        log.info("CLIP crop classifier ready on %s: %d labels, %d prompts (%.1fs)", self.device, len(self.entries),
                 len(self.prompts), self.load_seconds)

    def _prep(self, crop: np.ndarray) -> np.ndarray:
        """Letterbox to a square (no centre-crop, so tall bottles are not cut), 224 px, CLIP-normalised."""
        h, w = crop.shape[:2]
        s = max(h, w)
        canvas = np.full((s, s, 3), 124, np.uint8)
        canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
        img = cv2.cvtColor(cv2.resize(canvas, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return img.transpose(2, 0, 1)

    def classify(self, crops: list[np.ndarray]) -> list[CropResult]:
        if not crops:
            return []
        torch = self.torch
        t0 = time.perf_counter()
        x = torch.from_numpy(np.stack([self._prep(c) for c in crops])).to(self.device)
        with torch.no_grad():
            img = self.model.encode_image(x).float()
            img = img / img.norm(dim=-1, keepdim=True)
            logits = 100.0 * img @ self.text.T                       # (n_crops, n_prompts)
        out = []
        n_ent = len(self.entries)
        for row in logits.cpu():
            # per label: its BEST prompt (max). log-sum-exp would favour labels with more prompts
            # (the 10-prompt background group, or 4-synonym entries) - unfair comparison.
            grp = torch.full((n_ent + 1,), -1e9)
            for gi in range(n_ent + 1):
                mask = self.owner_t == (gi if gi < n_ent else -1)
                grp[gi] = row[mask].max()
            p = torch.softmax(grp, 0).numpy()
            obj = p[:n_ent]
            order = np.argsort(obj)[::-1]
            b = float(p[n_ent])
            out.append(CropResult(self.entries[order[0]], float(obj[order[0]]), self.entries[order[1]],
                                  float(obj[order[1]]), b, b > float(obj[order[0]])))
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return out


class Identifier:
    """Orchestrates crop classification per track (async, rate-limited) and track identity fusion.
    Falls back to the detector's own label (same fusion rules) when no classifier is available."""

    def __init__(self, classifier: CropClassifier | None, cfg, asynchronous: bool = True):
        self.clf = classifier
        self.cfg = cfg
        self.identity = TrackIdentity(cfg)
        self.async_mode = asynchronous and classifier is not None
        self._last_sent: dict[int, float] = {}
        self._results: queue.Queue = queue.Queue()
        self._jobs: queue.Queue = queue.Queue(maxsize=4)
        self.latencies: deque = deque(maxlen=100)
        self.raw: dict[int, CropResult] = {}             # last raw classifier output per track (for the UI)
        if self.async_mode:
            threading.Thread(target=self._worker, daemon=True, name="scai-crop-classifier").start()

    @property
    def available(self) -> bool:
        return self.clf is not None

    def reset(self) -> None:
        self.identity.clear()
        self._last_sent.clear()
        self.raw.clear()

    def _worker(self) -> None:
        while True:
            batch = self._jobs.get()
            try:
                res = self.clf.classify([c for _, c, _, _ in batch])
                self.latencies.append(self.clf.last_latency_ms)
                for (tid, _, quality, t), r in zip(batch, res):
                    self._results.put((tid, t, quality, r))
            except Exception:  # pragma: no cover - keep the live loop alive
                log.exception("crop classification failed")

    def _absorb(self) -> None:
        while True:
            try:
                tid, t, quality, r = self._results.get_nowait()
            except queue.Empty:
                return
            self.raw[tid] = r
            self.identity.add(tid, decide_crop(r, quality, self.cfg, t))

    def observe(self, frame: np.ndarray, cands: list[tuple[int, tuple, Entry | None, float]], t: float) -> None:
        """cands: (track_id, bbox, detector_entry, detector_conf) for tracked non-person boxes."""
        cfg = self.cfg
        if self.clf is None:                                       # fallback: detector label, same fusion
            for tid, bbox, entry, conf in cands:
                q = crop_quality(frame, bbox, cfg)
                if q:
                    self.identity.add(tid, Observation(t, LOW, None, 0.0, "low visibility: " + ", ".join(q),
                                                       source="detector"))
                elif entry is not None and conf >= cfg.detector_name_conf:
                    self.identity.add(tid, Observation(t, NAMED, entry, conf, f"detector: {entry.name} {conf:.2f}",
                                                       source="detector"))
                else:
                    self.identity.add(tid, Observation(t, UNKNOWN, None, conf, "detector not confident",
                                                       source="detector"))
            return
        self._absorb()
        due = [c for c in cands if t - self._last_sent.get(c[0], -1e9) >= cfg.classify_every_s]
        due.sort(key=lambda c: self._last_sent.get(c[0], -1e9))     # least recently classified first
        batch = []
        for tid, bbox, _entry, _conf in due[:cfg.max_crops_per_frame]:
            q = crop_quality(frame, bbox, cfg)
            self._last_sent[tid] = t
            if q:                                                  # don't spend CLIP time on unusable crops
                self.identity.add(tid, Observation(t, LOW, None, 0.0, "low visibility: " + ", ".join(q)))
                continue
            x1, y1, x2, y2 = map(int, bbox)
            pw, ph = int((x2 - x1) * 0.08), int((y2 - y1) * 0.08)
            h, w = frame.shape[:2]
            crop = frame[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)].copy()
            batch.append((tid, crop, q, t))
        if not batch:
            return
        if self.async_mode:
            try:
                self._jobs.put_nowait(batch)
            except queue.Full:                                     # classifier busy: retry next time
                for tid, *_ in batch:
                    self._last_sent.pop(tid, None)
        else:
            res = self.clf.classify([c for _, c, _, _ in batch])
            self.latencies.append(self.clf.last_latency_ms)
            for (tid, _, q, tt), r in zip(batch, res):
                self.raw[tid] = r
                self.identity.add(tid, decide_crop(r, q, cfg, tt))

    def decide(self, tid: int, t: float) -> Observation:
        if self.async_mode:
            self._absorb()
        return self.identity.decide(tid, t)


_CLF_CACHE: dict = {}
_CLF_LOCK = threading.Lock()


def build_identifier(taxonomy: Taxonomy, cfg=None) -> Identifier:
    """Identifier with the CLIP crop classifier (loaded once per process and cached), or the
    detector-label fallback when the classifier is disabled or its local weights are missing."""
    from config import MODELS_DIR, settings
    cfg = cfg or settings.identify
    clf = None
    if cfg.classifier == "clip":
        with _CLF_LOCK:
            key = (cfg.weights, cfg.device, id(taxonomy))
            if key not in _CLF_CACHE:
                try:
                    _CLF_CACHE[key] = CropClassifier(taxonomy, cfg, MODELS_DIR / "cache")
                except Exception as exc:
                    log.warning("Crop classifier unavailable (%s) - using the detector's labels", exc)
                    _CLF_CACHE[key] = None
            clf = _CLF_CACHE[key]
    return Identifier(clf, cfg, asynchronous=cfg.asynchronous)
