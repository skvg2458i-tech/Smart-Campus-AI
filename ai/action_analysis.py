"""Temporal littering-action analysis (rule-based baseline).

This is NOT a learned action-recognition model. It is an explainable baseline
that reasons over ByteTrack trajectories of real detections.

Per-object ACTIVITY (what the object is doing right now)
    STATIONARY            still, nobody carrying it (e.g. a bottle already on the floor)
    MOVING                moving without being carried (rolling, kicked, mis-tracked)
    PICKED_UP             a STATIONARY object starts moving with a person
    CARRIED               moving together with one person
    MOVING_DOWN           falling / being lowered
    SEPARATED             a carried object has left its carrier's vicinity
    STATIONARY_AFTER_MOVE came to rest after being carried

Per-object EVENT STATE (the littering decision)
    OBJECT_DETECTED       a tracked waste object, no littering evidence
    POSSIBLE_DROP         carried, then separated and/or fell while the person did not
    SUSPECTED_LITTERING   ...then stayed still in the ground zone, away from the person
    UNCERTAIN             possible drop that can't be resolved (lost from view, came to rest
                          above the ground zone, several people nearby)
    AWAITING_VERIFICATION an incident was raised; only an administrator can CONFIRM / REJECT it
    DISPOSED_IN_BIN       a carried object was put into / dropped at a dustbin (proper disposal,
                          logged, no incident)

Observation period (ActionConfig.observe_seconds, default 60 s)
    After a suspected drop the object keeps being watched. The incident's resolution becomes
    SELF_CORRECTED (same person picks it up), CLEANED_BY_OTHER (another person picks it up),
    DISPOSED_IN_BIN, OBJECT_LOST (left view, outcome unknown) or UNRESOLVED (still lying there
    when the period ends). Resolutions inform the administrator; they never issue fines.

Unknown person
    A waste object that appears on the ground (after a warm-up, not seen before at that spot)
    without any carrying having been observed raises an UNCERTAIN event with NO person
    association ("person unknown").

Scenario behaviour
    A walk past an existing bottle  -> never carried -> no event
    B pick up a bottle              -> PICKED_UP/CARRIED -> no event
    C carry a bottle                -> CARRIED -> no event
    D drop a bottle                 -> POSSIBLE_DROP -> SUSPECTED / UNCERTAIN
    E drop and walk away            -> as D, plus "person walked away" in the reasons

The carrier's temporary ID (P-xxx) is stored as a *possible association* with a
confidence. Proximity alone never creates an association: the object must
first be seen moving with that person.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from ai.detector import Detection
from config import ActionConfig, settings


class EventState(str, Enum):
    NORMAL = "NORMAL"                        # frame-level: nothing of interest
    OBJECT_DETECTED = "OBJECT_DETECTED"
    POSSIBLE_DROP = "POSSIBLE_DROP"
    SUSPECTED_LITTERING = "SUSPECTED_LITTERING"
    UNCERTAIN = "UNCERTAIN"
    AWAITING_VERIFICATION = "AWAITING_VERIFICATION"
    DISPOSED_IN_BIN = "DISPOSED_IN_BIN"
    RESOLUTION = "RESOLUTION"                # outcome of the observation period of an earlier event
    # Incident outcomes, set by an administrator (stored on the incident, not by the analyser)
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"


class Activity(str, Enum):
    STATIONARY = "STATIONARY"
    MOVING = "MOVING"
    PICKED_UP = "PICKED_UP"
    CARRIED = "CARRIED"
    MOVING_DOWN = "MOVING_DOWN"
    SEPARATED = "SEPARATED"
    STATIONARY_AFTER_MOVE = "STATIONARY_AFTER_MOVE"


@dataclass
class Obs:
    t: float
    cx: float
    cy: float
    bottom: float
    conf: float


@dataclass
class PersonState:
    track_id: int
    ref: str
    bbox: tuple[float, float, float, float]
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=120))  # (t, cx, cy, h)

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])


@dataclass
class ObjectState:
    track_id: int
    ref: str
    label: str
    first_seen: float
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=300))
    state: EventState = EventState.OBJECT_DETECTED
    activity: Activity = Activity.MOVING
    carried: bool = False
    carrier_id: int | None = None
    carry_time: dict = field(default_factory=dict)        # person id -> seconds near+co-moving
    carry_start: dict = field(default_factory=dict)       # person id -> (t, cx, cy) when association started
    prior_stationary: bool = False
    picked_up: bool = False
    picked_up_t: float | None = None
    ever_moved: bool = False
    drop_t: float | None = None
    drop_reasons: list = field(default_factory=list)
    crowded_at_drop: bool = False
    carrier_h_at_drop: float = 1.0
    emitted: bool = False                 # final: nothing more will be reported for this object
    last_bbox: tuple | None = None
    observing: bool = False               # watching the object after a raised event
    observe_until: float = 0.0
    rest_xy: tuple | None = None
    incident_id: str | None = None        # set by the pipeline when an incident is created
    unattributed: bool = False            # appeared on the ground without an observed carrier
    persons_recent: list = field(default_factory=list)
    person_contact: bool = False          # was ever inside a person's box while not carried (held / on lap)

    @property
    def last(self) -> Obs:
        return self.history[-1]


@dataclass
class ActionEvent:
    state: EventState
    object_track_id: int
    object_ref: str
    object_label: str
    person_track_id: int | None
    person_ref: str | None
    association_conf: float
    confidence: float
    reasons: list[str]
    t: float
    object_bbox: tuple | None = None
    walked_away: bool = False
    resolution: str | None = None         # for RESOLUTION events
    incident_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "resolution": self.resolution, "incident_id": self.incident_id,
            "state": self.state.value, "object_track_id": self.object_track_id, "object_ref": self.object_ref,
            "object_label": self.object_label, "person_track_id": self.person_track_id,
            "person_ref": self.person_ref, "association_conf": round(self.association_conf, 2),
            "confidence": round(self.confidence, 2), "reasons": self.reasons, "t": self.t,
            "walked_away": self.walked_away,
        }


def _dist_to_box(px: float, py: float, box, margin: float) -> float:
    x1, y1, x2, y2 = box
    h = y2 - y1
    w = x2 - x1
    x1 -= w * margin; x2 += w * margin; y1 -= h * margin; y2 += h * margin
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


class ActionAnalyzer:
    def __init__(self, cfg: ActionConfig | None = None):
        self.cfg = cfg or settings.action
        self.persons: dict[int, PersonState] = {}
        self.objects: dict[int, ObjectState] = {}
        self._last_t: float | None = None
        self._t0: float | None = None
        self.bins: dict[int, tuple] = {}          # bin track id -> (ref, bbox, last_seen)
        self._graveyard: list[tuple] = []         # recently forgotten objects (t, label, bbox)
        # time-stamped log of activity / state changes (used by the AI Test Lab)
        self.log: deque = deque(maxlen=5000)

    def reset(self) -> None:
        self.persons.clear()
        self.objects.clear()
        self.bins.clear()
        self._graveyard.clear()
        self.log.clear()
        self._last_t = None
        self._t0 = None

    def _near_bin(self, cx: float, cy: float, t: float) -> str | None:
        for ref, (x1, y1, x2, y2), seen in self.bins.values():
            if t - seen > 2.0:
                continue
            mx, my = (x2 - x1) * self.cfg.bin_margin, (y2 - y1) * self.cfg.bin_margin
            if x1 - mx <= cx <= x2 + mx and y1 - my <= cy <= y2 + my:
                return ref
        return None

    def _in_graveyard(self, d: Detection, t: float) -> bool:
        self._graveyard = [g for g in self._graveyard if t - g[0] <= 120]
        x1, y1, x2, y2 = d.bbox
        for _, label, (a1, b1, a2, b2) in self._graveyard:
            if label != d.label:
                continue
            iw, ih = max(0, min(x2, a2) - max(x1, a1)), max(0, min(y2, b2) - max(y1, b1))
            inter = iw * ih
            union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - inter
            if union > 0 and inter / union >= 0.3:
                return True
        return False

    # ------------------------------------------------------------------ util
    def _is_stationary(self, obj: ObjectState, t_now: float, frame_h: float) -> bool:
        win = [o for o in obj.history if t_now - o.t <= self.cfg.stationary_seconds]
        if len(win) < 3 or (win[-1].t - win[0].t) < self.cfg.stationary_seconds * 0.8:
            return False
        tol = self.cfg.stationary_tol * frame_h
        xs = [o.cx for o in win]; ys = [o.cy for o in win]
        return (max(xs) - min(xs)) <= tol * 2 and (max(ys) - min(ys)) <= tol * 2

    def _pref(self, pid: int | None) -> str | None:
        if pid is None:
            return None
        p = self.persons.get(pid)
        return p.ref if p else f"#{pid}"

    def _log(self, t: float, kind: str, o: ObjectState, value: str) -> None:
        self.log.append({"t": t, "kind": kind, "object": o.ref, "label": o.label, "value": value,
                         "person": self._pref(o.carrier_id) if o.carried else None})

    def object_states(self) -> dict[int, dict]:
        """For the overlay / dashboards: track id -> {ref, state, activity, carried, carrier}."""
        return {tid: {"ref": o.ref, "label": o.label, "state": o.state.value, "activity": o.activity.value,
                      "carried": o.carried, "carrier": self._pref(o.carrier_id),
                      "last_seen": o.last_seen, "observing": o.observing}
                for tid, o in list(self.objects.items())}  # list(): safe snapshot for the UI thread

    # ---------------------------------------------------------------- update
    def update(self, detections: list[Detection], t: float, frame_shape) -> list[ActionEvent]:
        """Feed one frame of tracked detections. Returns newly raised events."""
        frame_h = float(frame_shape[0])
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        dt = min(dt, 0.5)  # don't let a stalled frame count as a long carry
        self._last_t = t
        if self._t0 is None:
            self._t0 = t
        cfg = self.cfg
        events: list[ActionEvent] = []
        for d in detections:
            if d.category == "bin" and d.track_id is not None:
                self.bins[d.track_id] = (d.ref or f"#{d.track_id}", d.bbox, t)

        for d in detections:
            if d.category != "person" or d.track_id is None:
                continue
            p = self.persons.get(d.track_id)
            if p is None:
                p = self.persons[d.track_id] = PersonState(d.track_id, d.ref or f"#{d.track_id}", d.bbox, t)
            p.bbox, p.last_seen = d.bbox, t
            cx, cy = d.center
            p.history.append((t, cx, cy, p.height))

        seen_objects = set()
        for d in detections:
            if d.category != "waste" or d.track_id is None:
                continue
            seen_objects.add(d.track_id)
            o = self.objects.get(d.track_id)
            if o is None:
                o = self.objects[d.track_id] = ObjectState(d.track_id, d.ref or f"#{d.track_id}", d.label, t, t)
                inherited = self._inherit_lost_track(o, d, t, frame_h)
                if not inherited:
                    if self._in_graveyard(d, t):
                        o.prior_stationary = True            # same object re-acquired at the same spot
                    elif t - self._t0 >= cfg.warmup_s and cfg.report_unattributed:
                        o.unattributed = True
                        o.persons_recent = sorted({p.ref for p in self.persons.values()
                                                   if t - p.last_seen <= cfg.unattributed_person_window_s})
                self._log(t, "state", o, o.state.value)
            o.last_seen = t
            o.last_bbox = d.bbox
            cx, cy = d.center
            o.history.append(Obs(t, cx, cy, d.bbox[3], d.conf))
            prev_state = o.state
            self._update_object(o, t, dt, frame_h, events, d.bbox)
            if o.state != prev_state:
                self._log(t, "state", o, o.state.value)
            self._update_activity(o, t, frame_h)

        for tid, o in list(self.objects.items()):
            if tid in seen_objects:
                continue
            gone = t - o.last_seen > cfg.lost_timeout_s
            bin_ref = self._near_bin(o.last.cx, o.last.cy, o.last_seen) if o.history else None
            if gone and not o.emitted and bin_ref and (o.carried or o.observing or o.state == EventState.POSSIBLE_DROP):
                events.append(self._disposal(o, bin_ref, t, "object disappeared into / at the dustbin"))
            elif o.observing and gone:
                events.append(self._resolve(o, "OBJECT_LOST", t,
                                            "object left view during the observation period - outcome unknown"))
            elif o.state == EventState.POSSIBLE_DROP and not o.emitted and gone:
                reasons = o.drop_reasons + ["object lost from view after possible drop (left frame or occluded)"]
                events.append(self._event(o, EventState.UNCERTAIN, reasons, t, frame_h, observe=False))
            if t - o.last_seen > cfg.track_forget_s:
                if o.last_bbox is not None and not o.carried:
                    self._graveyard.append((o.last_seen, o.label, o.last_bbox))
                del self.objects[tid]
        for pid, p in list(self.persons.items()):
            if t - p.last_seen > cfg.track_forget_s:
                del self.persons[pid]
        return events

    def _inherit_lost_track(self, new: ObjectState, d: Detection, t: float, frame_h: float) -> None:
        """A falling object often gets a NEW ByteTrack ID (fast motion / blur).
        Hand the carry history of a recently lost, carried object of the same
        label over to the new track so the drop can still be followed."""
        cx, cy = d.center
        best, best_d = None, 0.5 * frame_h
        for tid, o in self.objects.items():
            if o is new or o.emitted or not o.carried or o.label != d.label:
                continue
            if o.last_seen >= t or t - o.last_seen > self.cfg.lost_timeout_s:
                continue
            dist = math.hypot(cx - o.last.cx, cy - o.last.cy)
            if dist < best_d:
                best, best_d = o, dist
        if best is None:
            return False
        for attr in ("carried", "carrier_id", "carry_time", "state", "drop_t", "drop_reasons", "picked_up",
                     "ever_moved", "crowded_at_drop", "carrier_h_at_drop", "first_seen", "ref", "observing",
                     "observe_until", "rest_xy", "incident_id", "unattributed", "persons_recent", "person_contact"):
            setattr(new, attr, getattr(best, attr))
        new.history.extend(best.history)
        new.drop_reasons = list(best.drop_reasons) + [
            f"{best.ref} re-acquired by the tracker (new internal track {new.track_id})"]
        del self.objects[best.track_id]
        return True

    def _update_activity(self, o: ObjectState, t: float, frame_h: float) -> None:
        cur = o.last
        still = self._is_stationary(o, t, frame_h)
        win = [ob for ob in o.history if t - ob.t <= 0.5]
        falling = len(win) >= 2 and (win[-1].bottom - win[0].bottom) >= 0.05 * frame_h
        if not still and len(win) >= 2 and math.hypot(win[-1].cx - win[0].cx, win[-1].cy - win[0].cy) > 0.02 * frame_h:
            o.ever_moved = True
        carrier = self.persons.get(o.carrier_id) if o.carrier_id is not None else None
        near_carrier = carrier is not None and carrier.last_seen == t and \
            _dist_to_box(cur.cx, cur.cy, carrier.bbox, self.cfg.near_margin) <= 1e-6
        if falling:
            act = Activity.MOVING_DOWN
        elif o.state in (EventState.POSSIBLE_DROP,) and not still:
            act = Activity.SEPARATED
        elif still and (o.carried or o.ever_moved) and not near_carrier:
            act = Activity.STATIONARY_AFTER_MOVE
        elif o.carried and near_carrier:
            act = Activity.PICKED_UP if (o.picked_up and o.picked_up_t is not None and t - o.picked_up_t < 2.0) \
                else Activity.CARRIED
        elif still:
            act = Activity.STATIONARY
        else:
            act = Activity.MOVING
        if act != o.activity:
            o.activity = act
            self._log(t, "activity", o, act.value)

    def _update_object(self, o: ObjectState, t: float, dt: float, frame_h: float, events, bbox) -> None:
        cfg = self.cfg
        if o.emitted:
            return
        cur = o.last
        visible = {pid: p for pid, p in self.persons.items() if p.last_seen == t}
        if o.observing:
            self._observe(o, t, frame_h, visible, events)
            return
        # carried object brought to a dustbin and left there = proper disposal
        if o.carried and self._is_stationary(o, t, frame_h):
            bin_ref = self._near_bin(cur.cx, cur.cy, t)
            if bin_ref:
                events.append(self._disposal(o, bin_ref, t, "object placed at the dustbin and left there"))
                return
        # waste object appeared on the ground without anyone seen carrying it.
        # An object inside / touching a person's box is being held or is on their lap (real false
        # positive seen on the webcam: a phone in the hand) - such objects never qualify.
        if not o.carried and any(_dist_to_box(cur.cx, cur.cy, p.bbox, cfg.near_margin) <= 1e-6
                                 for p in visible.values()):
            o.person_contact = True
        if o.unattributed and not o.carried and not o.person_contact and o.state == EventState.OBJECT_DETECTED \
                and t - o.first_seen >= cfg.unattributed_min_age_s and self._is_stationary(o, t, frame_h) \
                and cur.bottom >= cfg.ground_zone * frame_h and not self._near_bin(cur.cx, cur.cy, t):
            reasons = ["object appeared on the ground and stayed there; nobody was seen carrying or dropping it",
                       ("people in view shortly before: " + ", ".join(o.persons_recent)) if o.persons_recent
                       else "nobody was in view shortly before",
                       "person unknown - no association is made"]
            events.append(self._event(o, EventState.UNCERTAIN, reasons, t, frame_h, bbox=o.last_bbox,
                                      unattributed=True))
            return

        # Pre-existing stationary object seen before anyone carried it.
        if not o.carried and o.state == EventState.OBJECT_DETECTED and self._is_stationary(o, t, frame_h):
            o.prior_stationary = True

        # ---------------- carry association (needs proximity AND co-movement)
        near = {pid: p for pid, p in visible.items()
                if _dist_to_box(cur.cx, cur.cy, p.bbox, cfg.near_margin) <= 1e-6}
        for pid, p in near.items():
            if pid not in o.carry_start:
                o.carry_start[pid] = (t, cur.cx, cur.cy)
            t0, x0, y0 = o.carry_start[pid]
            moved = math.hypot(cur.cx - x0, cur.cy - y0) / p.height
            # credit time only once the object has actually moved since association started
            if moved >= cfg.carry_min_motion * 0.5:
                o.carry_time[pid] = o.carry_time.get(pid, 0.0) + dt
            if o.carry_time.get(pid, 0.0) >= cfg.carry_min_seconds and moved >= cfg.carry_min_motion:
                if not o.carried or o.carrier_id != pid:
                    if o.prior_stationary and not o.carried:
                        o.picked_up, o.picked_up_t = True, t
                        self.log.append({"t": t, "kind": "activity", "object": o.ref, "label": o.label,
                                         "value": Activity.PICKED_UP.value, "person": p.ref})
                    o.carried, o.carrier_id = True, pid
                if o.state == EventState.POSSIBLE_DROP:
                    # picked back up -> cancel the possible drop
                    o.state, o.drop_t, o.drop_reasons = EventState.OBJECT_DETECTED, None, []
                o.prior_stationary = False
        for pid in list(o.carry_start):
            if pid not in near:
                o.carry_start.pop(pid, None)

        # ---------------- possible drop
        if o.carried and o.state == EventState.OBJECT_DETECTED:
            carrier = self.persons.get(o.carrier_id)
            carry_desc = f"{o.ref} ({o.label}) observed moving with {carrier.ref if carrier else '?'}" + \
                (" after being picked up" if o.picked_up else "") + \
                f" for {o.carry_time.get(o.carrier_id, 0):.1f}s"
            if carrier is not None and t - carrier.last_seen > 0.5 and self._is_stationary(o, t, frame_h):
                o.state, o.drop_t = EventState.POSSIBLE_DROP, t
                o.carrier_h_at_drop = carrier.height
                o.drop_reasons = [carry_desc, f"{carrier.ref} left view while the object stayed behind"]
            elif carrier is not None:
                h = carrier.height
                reasons = []
                gap = _dist_to_box(cur.cx, cur.cy, carrier.bbox, 0.0) / h
                if gap >= cfg.separation_thr:
                    reasons.append(f"object separated from {carrier.ref} (gap {gap:.2f} x body height)")
                win = [ob for ob in o.history if t - ob.t <= cfg.descent_window_s]
                if len(win) >= 2:
                    descent = (win[-1].bottom - min(ob.bottom for ob in win)) / h
                    pwin = [ph for ph in carrier.history if t - ph[0] <= cfg.descent_window_s]
                    p_desc = (pwin[-1][2] - min(ph[2] for ph in pwin)) / h if len(pwin) >= 2 else 0.0
                    if descent >= cfg.descent_thr and descent - p_desc >= cfg.descent_thr * 0.7:
                        reasons.append(f"object descended {descent:.2f} x body height while {carrier.ref} did not")
                if reasons:
                    o.state = EventState.POSSIBLE_DROP
                    o.drop_t = t
                    o.drop_reasons = [carry_desc] + reasons
                    o.carrier_h_at_drop = h
                    others = [p for pid, p in visible.items() if pid != carrier.track_id and
                              _dist_to_box(cur.cx, cur.cy, p.bbox, 0.0) / p.height <= cfg.crowd_radius]
                    o.crowded_at_drop = bool(others)
                    if others:
                        o.drop_reasons.append(
                            f"{len(others)} other person(s) nearby ({', '.join(p.ref for p in others)}) - "
                            "association ambiguous")

        # ---------------- resolve a possible drop
        if o.state == EventState.POSSIBLE_DROP and self._is_stationary(o, t, frame_h):
            carrier = self.persons.get(o.carrier_id)
            still_held = carrier is not None and carrier.last_seen == t and \
                _dist_to_box(cur.cx, cur.cy, carrier.bbox, 0.0) <= 1e-6 and \
                not any("descended" in r for r in o.drop_reasons)
            if still_held:
                return  # e.g. person stopped while holding it; keep waiting
            bin_ref = self._near_bin(cur.cx, cur.cy, t)
            if bin_ref:
                events.append(self._disposal(o, bin_ref, t, "object came to rest at the dustbin"))
                return
            on_ground = cur.bottom >= cfg.ground_zone * frame_h
            reasons = list(o.drop_reasons)
            reasons.append(f"object stationary for >= {cfg.stationary_seconds:.1f}s after separation")
            if on_ground and not o.crowded_at_drop:
                reasons.append("object at rest inside the ground zone")
                state = EventState.SUSPECTED_LITTERING
            else:
                if not on_ground:
                    reasons.append("object at rest ABOVE the ground zone (may have been placed on a surface)")
                state = EventState.UNCERTAIN
            events.append(self._event(o, state, reasons, t, frame_h, bbox))

    def _walked_away(self, o: ObjectState, t: float) -> tuple[bool, str | None]:
        carrier = self.persons.get(o.carrier_id)
        if carrier is None or t - carrier.last_seen > 0.5:
            return True, f"{self._pref(o.carrier_id)} is no longer in view (walked away)"
        gap = _dist_to_box(o.last.cx, o.last.cy, carrier.bbox, 0.0) / carrier.height
        if gap >= self.cfg.separation_thr * 1.5:
            return True, f"{carrier.ref} moved away from the object (gap {gap:.2f} x body height)"
        return False, None

    def _observe(self, o: ObjectState, t: float, frame_h: float, visible: dict, events: list) -> None:
        """Watch an object after a raised event until it is resolved or the period ends."""
        cur = o.last
        bin_ref = self._near_bin(cur.cx, cur.cy, t)
        rx, ry = o.rest_xy or (cur.cx, cur.cy)
        for pid, p in visible.items():
            near = _dist_to_box(cur.cx, cur.cy, p.bbox, self.cfg.near_margin) <= 1e-6
            moved = math.hypot(cur.cx - rx, cur.cy - ry) / p.height
            if near and moved >= self.cfg.carry_min_motion:
                if bin_ref:
                    break   # being put into the bin - handled below / when it disappears
                if o.carrier_id is None:
                    # nobody was seen dropping it, so "self-corrected" vs "cleaned by another" is unknowable
                    events.append(self._resolve(o, "PICKED_UP", t, f"{p.ref} picked the object up (dropper unknown)",
                                  person=pid))
                elif pid == o.carrier_id:
                    events.append(self._resolve(o, "SELF_CORRECTED", t, f"{p.ref} picked the object back up",
                                  person=pid))
                else:
                    events.append(self._resolve(o, "CLEANED_BY_OTHER", t,
                                  f"{p.ref} (a different tracked person) picked the object up", person=pid))
                return
        if bin_ref and self._is_stationary(o, t, frame_h) and math.hypot(cur.cx - rx, cur.cy - ry) > 0.02 * frame_h:
            events.append(self._resolve(o, "DISPOSED_IN_BIN", t, f"object moved to dustbin {bin_ref}"))
            return
        if t >= o.observe_until:
            events.append(self._resolve(o, "UNRESOLVED", t,
                          f"object still lying there after the {self.cfg.observe_seconds:.0f}s observation period"))

    def _resolve(self, o: ObjectState, resolution: str, t: float, why: str, person: int | None = None) -> ActionEvent:
        o.observing = False
        o.emitted = True
        self._log(t, "resolution", o, resolution)
        return ActionEvent(EventState.RESOLUTION, o.track_id, o.ref, o.label, person, self._pref(person), 0.0, 0.0,
                           [why], t, o.last_bbox, False, resolution, o.incident_id)

    def _disposal(self, o: ObjectState, bin_ref: str, t: float, why: str) -> ActionEvent:
        was_observing = o.observing
        o.observing = False
        o.emitted = True
        self._log(t, "event", o, EventState.DISPOSED_IN_BIN.value)
        reasons = [why, f"dustbin {bin_ref}", "proper disposal - no incident"]
        if was_observing:
            return ActionEvent(EventState.RESOLUTION, o.track_id, o.ref, o.label, o.carrier_id,
                               self._pref(o.carrier_id), 0.0, 0.0, reasons, t, o.last_bbox, False,
                               "DISPOSED_IN_BIN", o.incident_id)
        return ActionEvent(EventState.DISPOSED_IN_BIN, o.track_id, o.ref, o.label, o.carrier_id,
                           self._pref(o.carrier_id), 0.0, 0.0, reasons, t, o.last_bbox)

    def _event(self, o: ObjectState, state: EventState, reasons, t, frame_h, bbox=None, observe: bool = True,
               unattributed: bool = False) -> ActionEvent:
        if unattributed:
            confs = [ob.conf for ob in o.history]
            conf = (sum(confs) / len(confs) if confs else 0.0) * 0.5
            self._log(t, "event", o, state.value)
            o.state = EventState.AWAITING_VERIFICATION
            o.observing, o.observe_until, o.rest_xy = True, t + self.cfg.observe_seconds, (o.last.cx, o.last.cy)
            return ActionEvent(state, o.track_id, o.ref, o.label, None, None, 0.0, conf, list(reasons), t, bbox)
        total = sum(o.carry_time.values()) or 1.0
        carrier_time = o.carry_time.get(o.carrier_id, 0.0)
        dominance = carrier_time / total
        assoc = dominance * min(1.0, carrier_time / (2 * self.cfg.carry_min_seconds))
        if o.crowded_at_drop:
            assoc *= 0.5
        confs = [ob.conf for ob in o.history]
        det_conf = sum(confs) / len(confs) if confs else 0.0
        evidence_terms = 0.6
        if any("separated" in r or "left view" in r for r in reasons):
            evidence_terms += 0.2
        if any("descended" in r for r in reasons):
            evidence_terms += 0.2
        conf = det_conf * evidence_terms
        if state == EventState.UNCERTAIN:
            conf *= 0.6
        walked, why = self._walked_away(o, t)
        reasons = list(reasons)
        if walked and why:
            reasons.append(why)
        if observe:
            o.observing, o.observe_until, o.rest_xy = True, t + self.cfg.observe_seconds, (o.last.cx, o.last.cy)
        else:
            o.emitted = True
        self._log(t, "event", o, state.value)
        o.state = EventState.AWAITING_VERIFICATION if (state == EventState.SUSPECTED_LITTERING or
                                                       self.cfg.report_uncertain) else state
        person = o.carrier_id if assoc > 0 else None
        if o.crowded_at_drop:
            reasons.append("AMBIGUOUS person-object association (other people nearby)")
        reasons.append("person ID is a temporary, anonymous tracking ID - a POSSIBLE association, "
                       "not an identification")
        return ActionEvent(state, o.track_id, o.ref, o.label, person, self._pref(person), assoc, conf,
                           reasons, t, bbox, walked)
