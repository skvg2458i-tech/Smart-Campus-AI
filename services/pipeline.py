"""End-to-end frame pipeline: detect -> track -> analyse -> evidence -> incident.

``Pipeline`` processes frames from any source (webcam or a video file).
``MonitorService`` runs the pipeline on the webcam in a background thread so the
Streamlit UI can start/stop it and poll the latest annotated frame.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

from ai.action_analysis import ActionAnalyzer, EventState
from ai.annotate import crop, draw, label_crop, stamp
from ai.detector import Detector
from camera.stream import Camera, CameraError
from config import settings
from database.db import connect, new_incident_id, now_iso
from services import incidents as inc_svc
from services.evidence import EvidenceRecorder
from services.logger import get_logger

log = get_logger("pipeline")


class Pipeline:
    def __init__(self, detector: Detector, db_path=None, evidence_root=None, create_incidents: bool = True):
        self.detector = detector
        self.analyzer = ActionAnalyzer()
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
        self.status = "Idle"
        # latest raw crops per track, so a person who already walked away still has a photo
        self._person_crops: dict[int, tuple[float, np.ndarray, str]] = {}
        self._object_crops: dict[int, tuple[float, np.ndarray, str]] = {}
        # per-frame observations (t, person refs, waste refs, item refs) for the AI Test Lab
        self.frame_log: deque = deque(maxlen=20000)
        self.object_log: deque = deque(maxlen=20000)
        self.latencies: deque = deque(maxlen=300)
        self.last_detections: list = []
        self._frame_no = 0
        self.save_unknown = True
        self._unknown_first: dict[int, float] = {}
        self._unknown_saved: set[int] = set()

    # ------------------------------------------------------------- session
    def start_session(self) -> None:
        self.detector.reset_tracking()
        self.analyzer.reset()
        self._person_crops.clear()
        self._object_crops.clear()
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

    # --------------------------------------------------------------- frame
    def process(self, frame: np.ndarray, t: float | None = None) -> np.ndarray:
        t = time.time() if t is None else t
        self._fps_times.append(time.perf_counter())
        if len(self._fps_times) >= 2:
            span = self._fps_times[-1] - self._fps_times[0]
            self.fps = (len(self._fps_times) - 1) / span if span > 0 else 0.0
        self._frame_no += 1
        every = max(1, getattr(getattr(self.detector, "cfg", None), "infer_every", 1) or 1)
        if every > 1 and self._frame_no % every and self.last_detections is not None:
            # skipped frame: show the last boxes, no inference / analysis (configurable speed-up)
            annotated = draw(frame, self.last_detections, self.analyzer.object_states(), fps=self.fps,
                             status=self.status, ground_zone=settings.action.ground_zone)
            self.evidence.push(annotated, self.fps or 10.0)
            return annotated

        res = self.detector.detect(frame, track=True)
        self.latencies.append(res.inference_ms)
        persons, waste = res.persons, res.waste
        self.counters["frames"] += 1
        self.counters["person_detections"] += len(persons)
        self.counters["waste_detections"] += len(waste)
        self.person_ids.update(d.track_id for d in persons if d.track_id is not None)
        self.waste_ids.update(d.track_id for d in waste if d.track_id is not None)

        self.frame_log.append((t, [d.name for d in persons], [d.name for d in waste], [d.name for d in res.items]))
        # richer per-frame log for the object-detection checklist: (t, [(ref, label, material, conf)])
        self.object_log.append((t, [(d.name, d.label, d.material, round(d.conf, 3)) for d in res.detections]))
        self.last_detections = res.detections
        self._save_unknown_objects(frame, res, t)
        for d in res.detections:
            if d.track_id is None:
                continue
            if d.category == "person":
                self._person_crops[d.track_id] = (t, crop(frame, d.bbox, pad=0.08), d.name)
            elif d.category == "waste":
                self._object_crops[d.track_id] = (t, crop(frame, d.bbox, pad=0.6, min_size=96), d.name)

        events = self.analyzer.update(res.detections, t, frame.shape)
        states = self.analyzer.object_states()
        visible = {d.track_id for d in waste}
        active = [s["state"] for tid, s in states.items()
                  if tid in visible and s["state"] not in ("OBJECT_DETECTED", "NORMAL")]
        carried = [s for tid, s in states.items() if tid in visible and s["activity"] in ("CARRIED", "PICKED_UP")]
        observing = [s for s in states.values() if s.get("observing")]
        if active:
            self.status = "ALERT: " + ", ".join(sorted(set(active)))
        elif observing:
            self.status = f"Observing {observing[0]['ref']} after suspected drop"
        elif carried:
            self.status = f"{carried[0]['ref']} carried by {carried[0]['carrier']}"
        elif res.detections:
            self.status = (f"{len(persons)} person(s), {len(waste)} waste, {len(res.items)} object(s), "
                           f"{len(res.bins)} bin(s), {len(res.unknown)} unknown")
        else:
            self.status = "NORMAL - nothing detected"

        annotated = draw(frame, res.detections, states, fps=self.fps, status=self.status,
                         ground_zone=settings.action.ground_zone)
        for ev in events:
            self._handle_event(ev, frame, annotated, res, t)
        self.evidence.push(annotated, self.fps or 10.0)
        if self.counters["frames"] % 30 == 0:
            self.save_session()
        return annotated

    def _save_unknown_objects(self, frame, res, t) -> None:
        """Save one review image per UNKNOWN OBJECT track (after it has been seen for 1 s)."""
        if not self.save_unknown or not res.unknown:
            return
        for d in res.unknown:
            if d.track_id is None or d.track_id in self._unknown_saved:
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

    def _handle_event(self, ev, raw, annotated, res, t) -> None:
        d = ev.to_dict()
        d["event_time"] = datetime.fromtimestamp(t).isoformat(timespec="seconds")
        self.events.append(d)
        log.info("Action event: %s", d)
        if ev.state == EventState.RESOLUTION:
            if ev.incident_id and self.create_incidents:
                inc_svc.set_resolution(ev.incident_id, ev.resolution, ev.reasons, ev.person_ref, self.db_path)
            return
        if ev.state == EventState.DISPOSED_IN_BIN:
            return          # proper disposal: logged in events, never an incident
        if not self.create_incidents:
            return
        if ev.state == EventState.UNCERTAIN and not settings.action.report_uncertain:
            return
        if t - self.last_incident_t < settings.evidence.cooldown_s:
            log.info("Event suppressed by incident cooldown")
            return
        self.last_incident_t = t
        iid = new_incident_id()
        metadata = {
            "incident_id": iid, "event": d, "session_id": self.session_id,
            "detections": [x.to_dict() for x in res.detections],
            "object_trajectory": [vars(o) for o in self.analyzer.objects[ev.object_track_id].history]
            if ev.object_track_id in self.analyzer.objects else [],
            "model": self.detector.describe(), "thresholds": vars(settings.action),
            "disclaimer": "Person track IDs are temporary and anonymous. No facial recognition is used. "
                          "Association with a person is a possibility that requires administrator verification.",
        }
        when = datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")
        person_img = object_img = None
        if ev.person_track_id in self._person_crops:
            pt, img, ref = self._person_crops[ev.person_track_id]
            seen = "at event time" if abs(pt - t) < 0.5 else \
                f"last seen {datetime.fromtimestamp(pt).strftime('%H:%M:%S')}"
            person_img = label_crop(img, f"Person {ref} (tracking ID - identity unknown)", f"{when} - {seen}")
        if ev.object_track_id in self._object_crops:
            ot, img, ref = self._object_crops[ev.object_track_id]
            object_img = label_crop(img, f"Object {ref} - {ev.object_label}", when)
        evid = self.evidence.capture(
            iid, stamp(annotated.copy(), f"{iid}  {when}"), raw, metadata, self.fps or 10.0,
            on_clip_done=lambda i, p: inc_svc.set_clip_path(i, p, self.db_path),
            person_img=person_img, object_img=object_img,
        )
        d["observe_until"] = datetime.fromtimestamp(t + settings.action.observe_seconds).isoformat(timespec="seconds")
        d["object_material"] = next((x.material for x in res.detections if x.track_id == ev.object_track_id),
                                    "OTHER_WASTE")
        inc_svc.create_incident(d, evid, self.session_id, self.db_path, incident_id=iid)
        self.incident_ids.append(iid)
        o = self.analyzer.objects.get(ev.object_track_id)
        if o is not None:
            o.incident_id = iid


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
            "model": self.detector.describe() if self.detector else None,
            "latency_ms": round(sum(p.latencies) / len(p.latencies), 1) if p and p.latencies else None,
        }

    def _run(self) -> None:
        import cv2

        cam = Camera()
        try:
            mode = current_detector_mode()
            if self.detector is None or self.detector.mode != mode:
                self.detector = None
                self.detector = Detector(mode=mode)   # models are cached: switching back is fast
            cam.open()
            self.pipeline = Pipeline(self.detector)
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
