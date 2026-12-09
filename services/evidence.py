"""Event-based evidence capture.

Normal detection never writes anything to disk. Every processed frame goes into a short
circular buffer IN MEMORY (JPEG-compressed, ~12 s). Only when the action-recognition module
raises a genuine event (release -> fall -> ground) is an evidence package written, built from
frames AROUND the event:

  evidence/<INCIDENT_ID>/
    pre_event.jpg     ~pre_seconds before the release
    release.jpg       the moment the object left the hand
    ground.jpg        the object settled on the ground (annotated)   (= snapshot.jpg)
    frame_raw.jpg     same moment without overlays
    post_event.jpg    ~post_seconds after ground contact (written once those frames exist)
    person.jpg        the tracked person, cropped from the RELEASE frame
    object.jpg        the object, cropped from the ground frame
    clip.mp4          H.264 clip from before the release to after ground contact
    metadata.json     IDs, timestamps, confidence, reasons, state timeline
"""
from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import EVIDENCE_DIR, EvidenceConfig, settings
from services.logger import get_logger

log = get_logger("evidence")


def write_clip(frames: list[np.ndarray], path: Path, fps: float) -> Path:
    """Write an H.264 MP4 (browser-playable) via bundled ffmpeg; fall back to OpenCV mp4v."""
    fps = float(max(2.0, min(fps, 30.0)))
    h, w = frames[0].shape[:2]
    w2, h2 = w - (w % 2), h - (h % 2)  # yuv420p needs even dims
    try:
        import imageio_ffmpeg

        gen = imageio_ffmpeg.write_frames(str(path), (w2, h2), fps=fps, codec="libx264",
                                          pix_fmt_out="yuv420p", macro_block_size=1,
                                          output_params=["-movflags", "+faststart"], quality=None,
                                          ffmpeg_log_level="error")
        gen.send(None)
        for f in frames:
            gen.send(np.ascontiguousarray(cv2.cvtColor(f[:h2, :w2], cv2.COLOR_BGR2RGB)))
        gen.close()
        return path
    except Exception as exc:  # pragma: no cover - fallback path
        log.warning("ffmpeg H.264 writer failed (%s); falling back to OpenCV mp4v", exc)
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            vw.write(f)
        vw.release()
        return path


def _dec(b: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def _crop(img: np.ndarray, bbox, pad: float, min_size: int = 96) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = max((x2 - x1) * (1 + 2 * pad), min_size), max((y2 - y1) * (1 + 2 * pad), min_size)
    a, b = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
    c, d = int(min(w, cx + bw / 2)), int(min(h, cy + bh / 2))
    return img[b:d, a:c].copy()


def _caption(img: np.ndarray, title: str, sub: str) -> np.ndarray:
    scale = max(1.0, 240 / max(1, img.shape[1]))
    if scale > 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    bar = np.full((44, img.shape[1], 3), 25, np.uint8)
    cv2.putText(bar, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, sub, (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def _stamp(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    h = img.shape[0]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (0, h - th - 12), (tw + 12, h), (20, 20, 20), -1)
    cv2.putText(img, text, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


@dataclass
class _Pending:
    incident_id: str
    folder: Path
    t_from: float
    t_post: float
    fps: float
    on_done: object = None
    post: list = field(default_factory=list)        # (t, raw_jpg, ann_jpg) after the event


class EvidenceRecorder:
    """Circular in-memory frame buffer + event evidence packages."""

    def __init__(self, cfg: EvidenceConfig | None = None, root: Path | None = None):
        self.cfg = cfg or settings.evidence
        self.root = Path(root or EVIDENCE_DIR)
        self.buffer: deque = deque()                 # (t, raw_jpg, ann_jpg)
        self.pending: list[_Pending] = []
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------ buffer
    def push(self, frame: np.ndarray, fps: float, t: float | None = None, raw: np.ndarray | None = None) -> None:
        """Add a frame to the in-memory ring buffer (nothing is written to disk here)."""
        import time as _time
        t = _time.time() if t is None else t
        q = [cv2.IMWRITE_JPEG_QUALITY, self.cfg.buffer_jpeg_quality]
        ann = cv2.imencode(".jpg", frame, q)[1].tobytes()
        rawb = cv2.imencode(".jpg", raw, q)[1].tobytes() if raw is not None else ann
        item = (t, rawb, ann)
        self.buffer.append(item)
        while self.buffer and t - self.buffer[0][0] > self.cfg.buffer_seconds:
            self.buffer.popleft()
        for p in list(self.pending):
            p.post.append(item)
            if t >= p.t_post:
                self.pending.remove(p)
                self._finalise(p)

    def _at(self, t: float):
        """Buffered frame closest to time t."""
        if not self.buffer:
            return None
        return min(self.buffer, key=lambda it: abs(it[0] - t))

    # ------------------------------------------------------------ event package
    def capture_event(self, incident_id: str, event: dict, metadata: dict, fps: float, on_done=None) -> dict:
        """Write the evidence package for one genuine event. `event` needs t (ground / decision
        time), t_release (may be None), person_bbox, object_bbox, person_ref, object_ref."""
        folder = self.root / incident_id
        folder.mkdir(parents=True, exist_ok=True)
        q = [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality]
        t_g = event["t"]
        t_r = event.get("t_release") or t_g
        when = lambda tt: datetime.fromtimestamp(tt).strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
        out = {k: None for k in ("pre_event_path", "release_path", "ground_path", "screenshot_path", "frame_path",
                                 "person_photo_path", "object_photo_path")}

        def save(name, item, annotated=True, title=None):
            if item is None:
                return None
            img = _dec(item[2] if annotated else item[1])
            if title:
                img = _stamp(img, f"{incident_id}  {title}  {when(item[0])}")
            path = folder / name
            cv2.imwrite(str(path), img, q)
            return str(path)

        pre, rel, gnd = self._at(t_r - self.cfg.pre_seconds), self._at(t_r), self._at(t_g)
        out["pre_event_path"] = save("pre_event.jpg", pre, title="PRE-EVENT")
        out["release_path"] = save("release.jpg", rel, title="RELEASE")
        out["ground_path"] = out["screenshot_path"] = save("ground.jpg", gnd, title="GROUND CONTACT")
        out["frame_path"] = save("frame_raw.jpg", gnd, annotated=False)
        if rel is not None and event.get("person_bbox"):
            img = _caption(_crop(_dec(rel[1]), event["person_bbox"], 0.08),
                           f"Person {event.get('person_ref') or '?'} (tracking ID - identity unknown)",
                           f"at release {when(rel[0])}")
            cv2.imwrite(str(folder / "person.jpg"), img, q)
            out["person_photo_path"] = str(folder / "person.jpg")
        if gnd is not None and event.get("object_bbox"):
            img = _caption(_crop(_dec(gnd[1]), event["object_bbox"], 0.6),
                           f"Object {event.get('object_ref') or '?'} - {event.get('object_label', '')}",
                           f"on the ground {when(gnd[0])}")
            cv2.imwrite(str(folder / "object.jpg"), img, q)
            out["object_photo_path"] = str(folder / "object.jpg")
        meta_path = folder / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        out["metadata_path"] = str(meta_path)
        out["clip_path"] = str(folder / "clip.mp4")
        out["post_event_path"] = str(folder / "post_event.jpg")
        t_from = t_r - self.cfg.pre_seconds
        p = _Pending(incident_id, folder, t_from, t_g + self.cfg.post_seconds, max(2.0, fps), on_done)
        p.post = [it for it in self.buffer if it[0] >= t_from]
        p.post_needed_from = t_g
        self.pending.append(p)
        log.info("Evidence package started for %s (pre/release/ground saved; post + clip pending)", incident_id)
        return out

    def _finalise(self, p: _Pending) -> None:
        def work():
            frames = sorted({it[0]: it for it in p.post}.values(), key=lambda it: it[0])
            post = frames[-1]
            img = _stamp(_dec(post[2]), f"{p.incident_id}  POST-EVENT  "
                                        f"{datetime.fromtimestamp(post[0]).strftime('%Y-%m-%d %H:%M:%S')}")
            cv2.imwrite(str(p.folder / "post_event.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
            path = write_clip([_dec(it[2]) for it in frames], p.folder / "clip.mp4", p.fps)
            log.info("Evidence clip written for %s (%d frames, %.1f fps)", p.incident_id, len(frames), p.fps)
            if p.on_done:
                p.on_done(p.incident_id, str(path), str(p.folder / "post_event.jpg"))
        th = threading.Thread(target=work, daemon=True)
        th.start()
        self._threads.append(th)

    def flush(self) -> None:
        """Finish packages still waiting for post-event frames (e.g. camera stopped)."""
        for p in list(self.pending):
            self.pending.remove(p)
            if p.post:
                self._finalise(p)
        for th in self._threads:
            th.join(timeout=30)
        self._threads.clear()
