"""End-to-end frame pipeline:

  object recognition (ai/detector.py)  ->  hand detection (ai/hands.py, only when needed)
  ->  action recognition (ai/action_analysis.py)  ->  event evidence (services/evidence.py)
  ->  incident (services/incidents.py, AWAITING admin review)

``Pipeline`` processes frames from any source (webcam or a video file).
``MonitorService`` runs the pipeline on the webcam in a background thread so the
Streamlit UI can start/stop it and poll the latest annotated frame.

Normal detection writes NOTHING to disk: frames only go into the in-memory ring buffer.
Evidence is written only for a genuine event raised by the action-recognition module.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

from ai.action_analysis import INCIDENT_STATES, ActionAnalyzer, EventState
from ai.annotate import crop, draw, label_crop
from ai.detector import Detector
from ai.ground import GroundZone
from camera.stream import Camera, CameraError
from config import settings
from database.db import connect, new_incident_id, now_iso
from services import incidents as inc_svc
from services.evidence import EvidenceRecorder
from services.logger import get_logger

log = get_logger("pipeline")


def _near(box, other, margin=0.15) -> bool:
    x1, y1, x2, y2 = box
    a1, b1, a2, b2 = other
    mw, mh = (a2 - a1) * margin, (b2 - b1) * margin
    return not (x2 < a1 - mw or x1 > a2 + mw or y2 < b1 - mh or y1 > b2 + mh)


class Pipeline:
    def __init__(self, detector: Detector, db_path=None, evidence_root=None, create_incidents: bool = True,
                 hand_tracker=None, ground: GroundZone | None = None, bin_zones: list | None = None):
        self.detector = detector
        self.ground = ground or GroundZone()
        self.analyzer = ActionAnalyzer(ground=self.ground, bin_zones=bin_zones)
        self.hand_tracker = hand_tracker
        self.evidence = EvidenceRecorder(root=evidence_root)
        self.db_path = db_path
        self.create_incidents = create_incidents
        self.session_id: int | None = None
        self._fps_times: deque = deque(maxlen=30)
        self.fps = 0.0
        self.counters = {"frames": 0, "person_detections": 0, "waste_detections": 0}
        self.person_ids: set = set()
        self.waste_ids: set = set()
        self.last_incident_t = -1e9
        self.events: list[dict] = []
        self.incident_ids: list[str] = []
        self.disposal_ids: list[str] = []
        self.status = "Idle"
        # per-frame observations for the AI Test Lab
        self.frame_log: deque = deque(maxlen=20000)
        self.object_log: deque = deque(maxlen=20000)
        self.latencies: deque = deque(maxlen=300)
        self.hand_latencies: deque = deque(maxlen=300)
        self.last_detections: list = []
        self.last_hands: list = []
        self._frame_no = 0
        self._unknown_first: dict[int, float] = {}
        self._unknown_saved: set[int] = set()

    # ------------------------------------------------------------- session
    def start_session(self) -> None:
        self.detector.reset_tracking()
        self.analyzer.reset()
        self.frame_log.clear()
        self.object_log.clear()
        self._unknown_first.clear()
        self._unknown_saved.clear()
        with connect(self.db_path) as conn:
            cur = conn.execute("INSERT INTO monitor_sessions(started_at) VALUES (?)", (now_iso(),))
            self.session_id = cur.lastrowid

    def save_session(self, final: bool = False) -> None:
        if self.session_id is None:
            return
        with connect(self.db_path) as conn:
            conn.execute(
                """UPDATE monitor_sessions SET frames=?, person_detections=?, waste_detections=?,
                   unique_persons=?, unique_waste=?, avg_fps=?, ended_at=COALESCE(?, ended_at) WHERE id=?""",
                (self.counters["frames"], self.counters["person_detections"], self.counters["waste_detections"],
                 len(self.person_ids), len(self.waste_ids), round(self.fps, 2), now_iso() if final else None,
                 self.session_id),
            )

    def end_session(self) -> None:
        self.evidence.flush()
        self.save_session(final=True)

    # ------------------------------------------------------------ hands
    def _need_hands(self, res) -> bool:
        """Run the hand model only when an object is near a person or mid-action (saves CPU)."""
        if self.hand_tracker is None or not getattr(self.hand_tracker, "available", False):
            return False
        busy = {"OBJECT_HELD", "OBJECT_CARRIED", "OBJECT_RELEASED", "OBJECT_FALLING", "AWAITING_ADMIN_REVIEW"}
        if any(o.state.value in busy for o in self.analyzer.objects.values()):
            return True
        objs = [d for d in res.detections if d.category in ("waste", "unknown", "item")]
        return any(_near(o.bbox, p.bbox) for o in objs for p in res.persons)

    # --------------------------------------------------------------- frame
    def process(self, frame: np.ndarray, t: float | None = None) -> np.ndarray:
        t = time.time() if t is None else t
        self._fps_times.append(time.perf_counter())
        if len(self._fps_times) >= 2:
            span = self._fps_times[-1] - self._fps_times[0]
            self.fps = (len(self._fps_times) - 1) / span if span > 0 else 0.0
        self._frame_no += 1
        every = max(1, getattr(getattr(self.detector, "cfg", None), "infer_every", 1) or 1)
        if every > 1 and self._frame_no % every and self.last_detections:
            annotated = draw(frame, self.last_detections, self.analyzer.object_states(), fps=self.fps,
                             status=self.status, ground=self.ground, hands=self.last_hands)
            self.evidence.push(annotated, self.fps or 10.0, t, raw=frame)
            return annotated

        # ---- A. object recognition
        res = self.detector.detect(frame, track=True, t=t)
        self.latencies.append(res.inference_ms)
        persons, waste = res.persons, res.waste
        self.counters["frames"] += 1
        self.counters["person_detections"] += len(persons)
        self.counters["waste_detections"] += len(waste)
        self.person_ids.update(d.track_id for d in persons if d.track_id is not None)
        self.waste_ids.update(d.track_id for d in waste if d.track_id is not None)
        fa = float(frame.shape[0] * frame.shape[1])
        self.frame_log.append((t, [d.name for d in persons], [d.name for d in waste], [d.name for d in res.items]))
        self.object_log.append((t, [(d.name, d.label, d.material, round(d.conf, 3), d.visibility,
                                     round((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) / fa, 3))
                                    for d in res.detections]))
        self.last_detections = res.detections

        # ---- B. action recognition (hands only when an object is near a person)
        hands = None
        if self.hand_tracker is not None and getattr(self.hand_tracker, "available", False):
            hands = self.hand_tracker.detect(frame) if self._need_hands(res) else []
            if hands:
                self.hand_latencies.append(self.hand_tracker.last_latency_ms)
        self.last_hands = hands or []
        events = self.analyzer.update(res.detections, t, frame.shape, hands)
        self._save_unknown_objects(frame, res, t)

        states = self.analyzer.object_states()
        vis_ids = {d.track_id for d in res.detections}
        active = [s["state"] for tid, s in states.items() if tid in vis_ids and s["state"] in
                  ("OBJECT_RELEASED", "OBJECT_FALLING", "AWAITING_ADMIN_REVIEW")]
        held = [s for tid, s in states.items() if tid in vis_ids and s["state"] in ("OBJECT_HELD", "OBJECT_CARRIED")]
        if active:
            self.status = "EVENT: " + ", ".join(sorted(set(active)))
        elif held:
            self.status = f"{held[0]['ref']} {held[0]['state'].replace('OBJECT_', '').lower()} by " \
                          f"{held[0]['carrier'] or 'a hand'} - no incident"
        elif res.detections:
            self.status = (f"{len(persons)} person(s), {len(waste)} waste, {len(res.items)} object(s), "
                           f"{len(res.bins)} bin(s), {len(res.unknown)} unknown")
        else:
            self.status = "NORMAL - nothing detected"

        annotated = draw(frame, res.detections, states, fps=self.fps, status=self.status, ground=self.ground,
                         hands=self.last_hands)
        self.evidence.push(annotated, self.fps or 10.0, t, raw=frame)   # in-memory ring buffer only
        for ev in events:
            self._handle_event(ev, res, t)
        if self.counters["frames"] % 30 == 0:
            self.save_session()
        return annotated

    def _save_unknown_objects(self, frame, res, t) -> None:
        """One review image per UNKNOWN OBJECT that lies somewhere on its own for >= 1 s.
        Never while it is held, near a hand, or overlapping a person (no photos of people holding things)."""
        if not settings.action.save_unknown_images or not res.unknown:
            return
        states = self.analyzer.objects
        for d in res.unknown:
            if d.track_id is None or d.track_id in self._unknown_saved:
                continue
            o = states.get(d.track_id)
            near_person = any(_near(d.bbox, p.bbox, 0.0) for p in res.persons)
            if near_person or (o is not None and o.state.value != "OBJECT_DETECTED") or d.visibility == "LOW":
                self._unknown_first.pop(d.track_id, None)
                continue
            first = self._unknown_first.setdefault(d.track_id, t)
            if t - first < 1.0:
                continue
            self._unknown_saved.add(d.track_id)
            when = datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")
            img = label_crop(crop(frame, d.bbox, pad=0.25, min_size=96), f"{d.name} UNKNOWN OBJECT (not classified)",
                             when)
            inc_svc.save_unknown_object(self.session_id, d, img, frame, self.db_path,
                                        root=self.evidence.root / "unknown")

    def _record_disposal(self, ev, d: dict, t: float) -> None:
        if not self.create_incidents:
            return
        o = self.analyzer.objects.get(ev.object_track_id)
        if o is not None and o.kind == "item":
            return                       # a phone / book going into a bin is not waste disposal
        did = f"DSP-{datetime.now():%Y%m%d-%H%M%S}-{ev.object_ref}"
        metadata = {"disposal_id": did, "event": d, "session_id": self.session_id,
                    "state_timeline": [e for e in list(self.analyzer.log) if e["object"] == ev.object_ref][-40:],
                    "bin_zones": self.analyzer.bin_zones,
                    "note": "Proper waste disposal is a positive event. It is stored separately from incidents "
                            "and can never produce a fine."}
        evid = self.evidence.capture_event(
            f"disposals/{did}", {"t": t, "t_release": ev.t_release or ev.t, "person_bbox": None,
                                 "object_bbox": ev.object_bbox, "person_ref": ev.person_ref,
                                 "object_ref": ev.object_ref, "object_label": ev.object_label},
            metadata, self.fps or 10.0,
            on_done=lambda i, clip, post: inc_svc.set_disposal_clip(did, clip, self.db_path))
        d["object_material"] = ev.material or (o.material if o else "")
        inc_svc.record_disposal(d, evid, self.session_id, self.db_path, disposal_id=did)
        self.disposal_ids.append(did)

    def _handle_event(self, ev, res, t) -> None:
        d = ev.to_dict()
        d["event_time"] = datetime.fromtimestamp(t).isoformat(timespec="seconds")
        self.events.append(d)
        log.info("Action event: %s %s %s", ev.state.value, ev.object_ref, ev.resolution or "")
        if ev.state == EventState.RESOLUTION:
            if ev.incident_id and self.create_incidents:
                inc_svc.set_resolution(ev.incident_id, ev.resolution, ev.reasons, ev.person_ref, self.db_path)
            return
        if ev.state in (EventState.DISPOSED_IN_DUSTBIN, EventState.DISPOSAL_UNVERIFIED):
            self._record_disposal(ev, d, t)  # positive / informational record - never an incident or fine
            return
        if ev.state not in INCIDENT_STATES:
            return
        o = self.analyzer.objects.get(ev.object_track_id)
        kind = o.kind if o is not None else "waste"
        if kind == "item":
            log.info("Non-waste object %s dropped - logged, no incident", ev.object_ref)
            return
        if not self.create_incidents:
            return
        if ev.state != EventState.SUSPECTED_LITTERING and not settings.action.report_uncertain:
            return
        if t - self.last_incident_t < settings.evidence.cooldown_s:
            log.info("Event suppressed by incident cooldown")
            return
        self.last_incident_t = t
        iid = new_incident_id()
        metadata = {
            "incident_id": iid, "event": d, "session_id": self.session_id,
            "detections_at_decision": [x.to_dict() for x in res.detections],
            "state_timeline": [e for e in list(self.analyzer.log) if e["object"] == ev.object_ref][-40:],
            "object_trajectory_bottom_centre": [(round(h.t, 2), round(h.bx), round(h.by)) for h in o.history]
            if o is not None else [],
            "ground_polygon": self.ground.polygon,
            "model": self.detector.describe(), "thresholds": vars(settings.action),
            "disclaimer": "Person track IDs are temporary and anonymous. No facial recognition is used. "
                          "Association with a person is a possibility that requires administrator verification.",
        }
        evid = self.evidence.capture_event(
            iid, {"t": t, "t_release": ev.t_release, "person_bbox": ev.person_bbox, "object_bbox": ev.object_bbox,
                  "person_ref": ev.person_ref, "object_ref": ev.object_ref, "object_label": ev.object_label},
            metadata, self.fps or 10.0,
            on_done=lambda i, clip, post: inc_svc.set_post_evidence(i, clip, post, self.db_path))
        d["observe_until"] = datetime.fromtimestamp(t + settings.action.observe_seconds).isoformat(timespec="seconds") \
            if o is not None and o.observing else None
        d["object_material"] = ev.material or (o.material if o else "OTHER_WASTE")
        inc_svc.create_incident(d, evid, self.session_id, self.db_path, incident_id=iid)
        self.incident_ids.append(iid)
        if o is not None:
            o.incident_id = iid


def load_bin_zones() -> list:
    """Admin-calibrated fixed dustbin zones (normalised x1, y1, x2, y2) from app_settings."""
    import json
    from database.db import get_setting
    try:
        zones = json.loads(get_setting("bin_zones", "[]") or "[]")
        return [tuple(float(v) for v in z) for z in zones if len(z) == 4]
    except (ValueError, TypeError):
        return []


def current_detector_mode() -> str:
    """Detector mode chosen in Admin Console > Settings (falls back to config.ModelConfig.mode)."""
    from config import DETECTOR_MODES
    from database.db import get_setting
    mode = get_setting("detector_mode", settings.model.mode)
    return mode if mode in DETECTOR_MODES else settings.model.mode


class MonitorService:
    """Background webcam monitoring controlled from the Streamlit UI."""

    def __init__(self):
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.latest_jpeg: bytes | None = None
        self.error: str | None = None
        self.running = False
        self.loading = False
        self.detector: Detector | None = None
        self.pipeline: Pipeline | None = None
        self.hands = None

    def start(self) -> None:
        if self.running or self.loading:
            return
        log.info("Monitoring START requested")
        self._stop.clear()
        self.error = None
        self.loading = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="scai-monitor")
        self._thread.start()

    def stop(self) -> None:
        log.info("Monitoring STOP requested")
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)
        self.running = False
        self.loading = False

    def snapshot(self) -> dict:
        p = self.pipeline
        return {
            "running": self.running, "loading": self.loading, "error": self.error,
            "fps": round(p.fps, 1) if p else 0.0, "status": p.status if p else "Idle",
            "counters": dict(p.counters) if p else {}, "unique_persons": len(p.person_ids) if p else 0,
            "objects": p.analyzer.object_states() if p else {},
            "visible": [d.to_dict() for d in p.last_detections] if p else [],
            "unique_waste": len(p.waste_ids) if p else 0, "events": list(p.events[-10:]) if p else [],
            "incidents": list(p.incident_ids) if p else [],
            "disposals": list(p.disposal_ids) if p else [],
            "model": self.detector.describe() if self.detector else None,
            "latency_ms": round(sum(p.latencies) / len(p.latencies), 1) if p and p.latencies else None,
            "hand_latency_ms": round(sum(p.hand_latencies) / len(p.hand_latencies), 1)
            if p and p.hand_latencies else None,
            "hands_available": bool(p and p.hand_tracker and p.hand_tracker.available),
            "hands_in_view": len(p.last_hands) if p else 0,
            "classifier_latency_ms": (round(sum(self.detector.identifier.latencies) /
                                            len(self.detector.identifier.latencies), 1)
                                      if self.detector and getattr(self.detector, "identifier", None)
                                      and self.detector.identifier.latencies else None),
        }

    def _run(self) -> None:
        import cv2

        cam = Camera()
        try:
            mode = current_detector_mode()
            if self.detector is None or self.detector.mode != mode:
                self.detector = None
                self.detector = Detector(mode=mode)   # models are cached: switching back is fast
            if self.detector.identifier is None:
                from ai.identify import build_identifier
                self.detector.identifier = build_identifier(self.detector.taxonomy)   # CLIP loaded once
            cam.open()
            if getattr(self, "hands", None) is None:
                from ai.hands import HandTracker
                self.hands = HandTracker()          # loaded once; None-safe if MediaPipe is missing
            self.pipeline = Pipeline(self.detector, hand_tracker=self.hands, ground=GroundZone.from_settings(),
                                     bin_zones=load_bin_zones())
            self.pipeline.start_session()
            self.running, self.loading = True, False
            while not self._stop.is_set():
                frame = cam.read()
                if frame is None:
                    time.sleep(0.01)
                    continue
                out = self.pipeline.process(frame)
                ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self._lock:
                        self.latest_jpeg = buf.tobytes()
        except CameraError as exc:
            self.error = str(exc)
            log.error("Camera error: %s", exc)
        except Exception as exc:  # keep the UI alive and show the error
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("Monitor crashed")
        finally:
            cam.release()
            if self.pipeline:
                self.pipeline.end_session()
            self.running, self.loading = False, False
