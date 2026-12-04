"""Action recognition (module B): what a person is DOING with an object.

Object recognition (ai/detector.py) says what an object is. This module decides, over
consecutive frames, whether it is being held, carried, released, falling, lying on the
ground, picked up or put in a dustbin. A waste-type category alone never makes litter.

Per-object states
    OBJECT_DETECTED    tracked, no hand contact
    OBJECT_HELD        in a detected hand (MediaPipe) for >= held_min_s
    OBJECT_CARRIED     held and moving with the hand / person
    OBJECT_RELEASED    left the hand: out of every hand for >= release_min_s AND >= release_gap
                       hand sizes from the hand that held it (being *near* a hand is never enough)
    OBJECT_FALLING     released and its bottom-centre moves down >= fall_speed (H/s)
    OBJECT_ON_GROUND   bottom-centre inside the calibrated ground polygon and settled
    AWAITING_ADMIN_REVIEW  an incident was raised; the object is watched for observe_seconds

Events (one per release -> ground cycle; a new cycle needs a new pick-up + release)
    SUSPECTED_LITTERING  all six pieces of evidence: tracked person + object, prior HAND
                         association, separation, downward fall, ground region, settled
    UNCERTAIN            part of the evidence is missing or weak (hand not visible at release,
                         association only by person box, no fall motion, ground contact not
                         seen, several people nearby, unknown-category object, low visibility,
                         or a fall without any observed hand contact = possible accident)
    UNKNOWN_PERSON       an object fell and landed while no person was visible
    DISPOSED_IN_DUSTBIN  VERIFIED entry into a dustbin -> PROPER_WASTE_DISPOSAL record, never an
                         incident or fine. Verified = the object disappears through the bin's OPENING
                         (top band) while moving down and does not reappear within disposal_confirm_s,
                         or it comes to rest INSIDE the bin. Passing near / in front of a bin is never
                         disposal.
    DISPOSAL_UNVERIFIED  the object vanished at the bin's FRONT / side (occlusion, camera limits):
                         neither proper disposal nor littering - recorded for information only
Resolutions after an incident
    SELF_CORRECTED, CLEANED_BY_OTHER_PERSON, OBJECT_PICKED_UP (dropper unknown),
    DISPOSED_IN_DUSTBIN, OBJECT_LOST, UNRESOLVED   - informative only, never fines.

Holding, carrying, waving an object near the camera, putting it on a table, or lowering it
in the hand produce NO event and NO evidence.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from ai.detector import Detection
from ai.ground import GroundZone
from ai.hands import Hand
from config import ActionConfig, settings


class EventState(str, Enum):
    NORMAL = "NORMAL"
    OBJECT_DETECTED = "OBJECT_DETECTED"
    OBJECT_HELD = "OBJECT_HELD"
    OBJECT_CARRIED = "OBJECT_CARRIED"
    OBJECT_RELEASED = "OBJECT_RELEASED"
    OBJECT_FALLING = "OBJECT_FALLING"
    OBJECT_ON_GROUND = "OBJECT_ON_GROUND"
    SUSPECTED_LITTERING = "SUSPECTED_LITTERING"
    UNKNOWN_PERSON = "UNKNOWN_PERSON"
    UNCERTAIN = "UNCERTAIN"
    AWAITING_ADMIN_REVIEW = "AWAITING_ADMIN_REVIEW"
    DISPOSED_IN_DUSTBIN = "DISPOSED_IN_DUSTBIN"
    PROPER_WASTE_DISPOSAL = "PROPER_WASTE_DISPOSAL"     # classification of a verified disposal record
    DISPOSAL_PENDING = "DISPOSAL_PENDING"               # vanished through the bin opening, confirming
    DISPOSAL_UNVERIFIED = "DISPOSAL_UNVERIFIED"         # vanished at the bin front/side: not confirmed
    OBJECT_PICKED_UP = "OBJECT_PICKED_UP"
    SELF_CORRECTED = "SELF_CORRECTED"
    CLEANED_BY_OTHER_PERSON = "CLEANED_BY_OTHER_PERSON"
    RESOLUTION = "RESOLUTION"          # event wrapper for a resolution of an earlier incident
    CONFIRMED = "CONFIRMED"            # set by an administrator
    REJECTED = "REJECTED"              # set by an administrator


S = EventState
INCIDENT_STATES = (S.SUSPECTED_LITTERING, S.UNCERTAIN, S.UNKNOWN_PERSON)
ANALYSED_KINDS = ("waste", "unknown", "item")


@dataclass
class Obs:
    t: float
    bx: float          # bottom-centre x
    by: float          # bottom-centre y
    cx: float
    cy: float
    conf: float
    low_vis: bool


@dataclass
class PersonState:
    track_id: int
    ref: str
    bbox: tuple
    last_seen: float
    boxes: deque = field(default_factory=lambda: deque(maxlen=200))   # (t, bbox)

    def bbox_at(self, t: float):
        best = self.bbox
        for tt, b in self.boxes:
            if tt <= t:
                best = b
        return best


@dataclass
class ObjectState:
    track_id: int
    ref: str
    label: str
    material: str
    kind: str
    first_seen: float
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=300))
    state: EventState = S.OBJECT_DETECTED
    last_bbox: tuple | None = None
    # hand association
    in_hand_since: float | None = None
    last_in_hand: float | None = None
    holder: int | None = None             # person track id
    holder_hand: Hand | None = None
    assoc: str = ""                       # "HAND" | ""
    hand_scores: list = field(default_factory=list)
    held_time: float = 0.0
    # release cycle
    release_t: float | None = None
    release_by: float | None = None
    release_hand_visible: bool = False
    crowded: bool = False
    fall_seen: bool = False
    fall_drop: float = 0.0
    low_vis_frames: int = 0
    cycle_event: bool = False             # an event was raised in this release cycle
    # observation after an incident
    observing: bool = False
    observe_until: float = 0.0
    rest_by: float | None = None
    incident_id: str | None = None
    dropper: int | None = None
    # dustbin disposal verification
    prev_state: EventState | None = None
    pending_since: float | None = None
    pending_bin: str | None = None
    pending_method: str = ""
    approaching_bin: bool = False

    @property
    def last(self) -> Obs:
        return self.history[-1]

    @property
    def carried(self) -> bool:
        return self.state in (S.OBJECT_HELD, S.OBJECT_CARRIED)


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
    resolution: str | None = None
    incident_id: str | None = None
    t_release: float | None = None
    person_bbox: tuple | None = None
    material: str = ""
    association: str = ""
    bin_ref: str | None = None
    method: str = ""                       # ENTERED_BIN_OPENING | RESTING_IN_BIN | VANISHED_AT_BIN_FRONT
    verified: bool = False
    is_cleanup: bool = False               # disposed by someone other than the original dropper

    def to_dict(self) -> dict:
        return {
            "bin_ref": self.bin_ref, "method": self.method, "verified": self.verified,
            "is_cleanup": self.is_cleanup,
            "state": self.state.value, "resolution": self.resolution, "incident_id": self.incident_id,
            "object_track_id": self.object_track_id, "object_ref": self.object_ref,
            "object_label": self.object_label, "object_material": self.material,
            "person_track_id": self.person_track_id, "person_ref": self.person_ref,
            "association": self.association, "association_conf": round(self.association_conf, 2),
            "confidence": round(self.confidence, 2), "reasons": self.reasons, "t": self.t,
            "t_release": self.t_release, "walked_away": self.walked_away,
        }


def _dist_to_box(px, py, box, margin=0.0) -> float:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 -= w * margin; x2 += w * margin; y1 -= h * margin; y2 += h * margin
    return math.hypot(max(x1 - px, 0.0, px - x2), max(y1 - py, 0.0, py - y2))


class ActionAnalyzer:
    def __init__(self, cfg: ActionConfig | None = None, ground: GroundZone | None = None,
                 bin_zones: list | None = None):
        self.cfg = cfg or settings.action
        # admin-calibrated fixed dustbin zones (normalised x1, y1, x2, y2) - work even when the
        # detector misses the bin or a person stands in front of it
        self.bin_zones = [tuple(z) for z in (bin_zones or [])]
        self.ground = ground or GroundZone([(0, self.cfg.ground_zone), (1, self.cfg.ground_zone), (1, 1), (0, 1)])
        self.persons: dict[int, PersonState] = {}
        self.objects: dict[int, ObjectState] = {}
        self.bins: dict[int, tuple] = {}
        self.hands: list[Hand] = []
        self.hands_available = False
        self._last_person_t = -1e9
        self.log: deque = deque(maxlen=5000)
        self._w = self._h = 1.0

    def reset(self) -> None:
        self.persons.clear()
        self.objects.clear()
        self.bins.clear()
        self.hands = []
        self.log.clear()
        self._last_person_t = -1e9

    # ------------------------------------------------------------- helpers
    def _pref(self, pid):
        if pid is None:
            return None
        p = self.persons.get(pid)
        return p.ref if p else f"#{pid}"

    def _log(self, t, kind, o: ObjectState, value, person=None):
        self.log.append({"t": t, "kind": kind, "object": o.ref, "label": o.label, "value": value,
                         "person": person if person is not None else self._pref(o.holder)})

    def _set(self, o: ObjectState, state: EventState, t: float) -> None:
        if o.state != state:
            o.state = state
            self._log(t, "state", o, state.value)

    def _still(self, o: ObjectState, t: float, seconds: float) -> bool:
        win = [h for h in o.history if t - h.t <= seconds]
        if len(win) < 3 or win[-1].t - win[0].t < seconds * 0.8:
            return False
        tol = self.cfg.stationary_tol * self._h
        return (max(h.bx for h in win) - min(h.bx for h in win) <= 2 * tol and
                max(h.by for h in win) - min(h.by for h in win) <= 2 * tol)

    def _descent_speed(self, o: ObjectState, t: float, window: float = 0.4) -> float:
        win = [h for h in o.history if t - h.t <= window]
        if len(win) < 2 or win[-1].t - win[0].t <= 0:
            return 0.0
        return (win[-1].by - win[0].by) / (win[-1].t - win[0].t) / self._h

    def _active_bins(self, t: float) -> list[tuple[str, tuple]]:
        out = [(ref, bbox) for ref, bbox, seen in self.bins.values() if t - seen <= self.cfg.bin_memory_s]
        out += [(f"BZ-{i + 1}", (x1 * self._w, y1 * self._h, x2 * self._w, y2 * self._h))
                for i, (x1, y1, x2, y2) in enumerate(self.bin_zones)]
        return out

    def _bin_at(self, x: float, y: float, t: float, region: str) -> str | None:
        """region: 'opening' (top band where things go IN), 'interior' (inside the bin, inset),
        'box' (anywhere on the bin's image, e.g. its front)."""
        cfg = self.cfg
        for ref, (x1, y1, x2, y2) in self._active_bins(t):
            w, h = x2 - x1, y2 - y1
            if region == "opening":
                inside = x1 + 0.05 * w <= x <= x2 - 0.05 * w and \
                    y1 - cfg.bin_opening_above * h <= y <= y1 + cfg.bin_opening_below * h
            elif region == "interior":
                inside = x1 + cfg.bin_inset * w <= x <= x2 - cfg.bin_inset * w and \
                    y1 + cfg.bin_inset * h <= y <= y2 - cfg.bin_inset * h
            else:
                inside = x1 <= x <= x2 and y1 <= y <= y2
            if inside:
                return ref
        return None

    def _near_bin(self, x, y, t) -> str | None:     # kept for compatibility: strict interior test
        return self._bin_at(x, y, t, "interior")

    def _on_ground(self, o: ObjectState) -> bool:
        return self.ground.contains(o.last.bx, o.last.by, self._w, self._h, margin_px=4)

    def _hand_for(self, o: ObjectState) -> tuple[Hand | None, float]:
        """Nearest hand to the object, distance in hand sizes."""
        best, best_d = None, 1e9
        for hd in self.hands:
            d = _dist_to_box(hd.x, hd.y, o.last_bbox) / hd.size
            if d < best_d:
                best, best_d = hd, d
        return best, best_d

    def object_states(self) -> dict[int, dict]:
        return {tid: {"ref": o.ref, "label": o.label, "state": o.state.value, "activity": o.state.value,
                      "carried": o.carried, "carrier": self._pref(o.holder) if o.carried else None,
                      "association": o.assoc, "last_seen": o.last_seen, "observing": o.observing}
                for tid, o in list(self.objects.items())}

    # -------------------------------------------------------------- update
    def update(self, detections: list[Detection], t: float, frame_shape, hands: list[Hand] | None = None
               ) -> list[ActionEvent]:
        self._h, self._w = float(frame_shape[0]), float(frame_shape[1])
        self.hands_available = hands is not None
        self.hands = list(hands or [])
        events: list[ActionEvent] = []

        for d in detections:
            if d.track_id is None:
                continue
            if d.category == "person":
                p = self.persons.get(d.track_id)
                if p is None:
                    p = self.persons[d.track_id] = PersonState(d.track_id, d.ref or f"#{d.track_id}", d.bbox, t)
                p.bbox, p.last_seen, p.ref = d.bbox, t, d.ref or p.ref
                p.boxes.append((t, d.bbox))
                self._last_person_t = t
            elif d.category == "bin":
                self.bins[d.track_id] = (d.ref or f"#{d.track_id}", d.bbox, t)
        visible = {pid: p for pid, p in self.persons.items() if p.last_seen == t}
        for hd in self.hands:                          # attach each hand to the person whose box contains it
            owners = [p for p in visible.values() if _dist_to_box(hd.x, hd.y, p.bbox, 0.10) <= 1e-6]
            if not owners:
                # an outstretched arm (e.g. towards a dustbin) can put the hand just outside the body box
                reach = [p for p in visible.values()
                         if _dist_to_box(hd.x, hd.y, p.bbox) <= 0.35 * (p.bbox[3] - p.bbox[1])]
                owners = sorted(reach, key=lambda p: _dist_to_box(hd.x, hd.y, p.bbox))[:1]
            hd.person_tid = (min(owners, key=lambda p: abs((p.bbox[0] + p.bbox[2]) / 2 - hd.x)).track_id
                             if owners else None)

        seen = set()
        for d in detections:
            if d.category not in ANALYSED_KINDS or d.track_id is None:
                continue
            seen.add(d.track_id)
            o = self.objects.get(d.track_id)
            if o is None:
                o = self.objects[d.track_id] = ObjectState(d.track_id, d.ref or f"#{d.track_id}", d.label,
                                                           d.material, d.category, t, t)
                self._inherit(o, d, t)
                self._log(t, "state", o, o.state.value)
            o.ref, o.label, o.material, o.kind = d.ref or o.ref, d.label, d.material, d.category
            if o.state == S.DISPOSAL_PENDING:          # it came back out / was only hidden: not disposed
                self._log(t, "activity", o, "DISPOSAL_CANCELLED")
                o.state, o.pending_since = o.prev_state or S.OBJECT_DETECTED, None
            o.last_seen, o.last_bbox = t, d.bbox
            bx, by = d.bottom_center
            cx, cy = d.center
            o.history.append(Obs(t, bx, by, cx, cy, d.conf, d.visibility == "LOW"))
            self._step(o, t, visible, events)

        for tid, o in list(self.objects.items()):
            if tid not in seen:
                self._lost(o, t, events)
                if t - o.last_seen > self.cfg.track_forget_s:
                    del self.objects[tid]
        for pid, p in list(self.persons.items()):
            if t - p.last_seen > self.cfg.track_forget_s:
                del self.persons[pid]
        return events

    def _inherit(self, new: ObjectState, d: Detection, t: float) -> None:
        """A falling object often gets a new tracker ID: continue the release cycle of a
        recently lost, released/falling/held object of the same label nearby."""
        bx, by = d.bottom_center
        best, best_d = None, 0.5 * self._h
        for o in self.objects.values():
            if o is new or o.last_seen >= t or t - o.last_seen > self.cfg.lost_timeout_s:
                continue
            if o.state not in (S.OBJECT_RELEASED, S.OBJECT_FALLING, S.OBJECT_HELD, S.OBJECT_CARRIED,
                               S.DISPOSAL_PENDING) or o.label != d.label:
                continue
            dist = math.hypot(bx - o.last.bx, by - o.last.by)
            if dist < best_d:
                best, best_d = o, dist
        if best is None:
            return
        for attr in ("state", "holder", "holder_hand", "assoc", "hand_scores", "held_time", "release_t", "release_by",
                     "release_hand_visible", "crowded", "fall_seen", "fall_drop", "cycle_event", "first_seen", "ref",
                     "last_in_hand", "in_hand_since", "low_vis_frames", "prev_state", "incident_id", "dropper"):
            setattr(new, attr, getattr(best, attr))
        if new.state == S.DISPOSAL_PENDING:
            self._log(t, "activity", new, "DISPOSAL_CANCELLED")
            new.state, new.pending_since = new.prev_state or S.OBJECT_DETECTED, None
        new.history.extend(best.history)
        del self.objects[best.track_id]

    # ------------------------------------------------------------ the state machine
    def _step(self, o: ObjectState, t: float, visible: dict, events: list) -> None:
        cfg = self.cfg
        hand, hd_dist = self._hand_for(o)
        in_hand = hand is not None and hd_dist <= cfg.hand_near
        if o.last.low_vis:
            o.low_vis_frames += 1

        if o.observing:
            self._observe(o, t, hand, in_hand, events)
            return

        if in_hand:
            o.last_in_hand = t
            if o.in_hand_since is None:
                o.in_hand_since = t
            # picking up an object that lay on the ground (cleanup without an incident)
            if o.state in (S.OBJECT_ON_GROUND, S.OBJECT_DETECTED, S.OBJECT_PICKED_UP) and o.rest_by is not None \
                    and o.rest_by - o.last.by >= cfg.pickup_lift * self._h:
                self._log(t, "activity", o, S.OBJECT_PICKED_UP.value, self._pref(hand.person_tid))
                o.rest_by = None
            if t - o.in_hand_since >= cfg.held_min_s and o.state not in (S.OBJECT_HELD, S.OBJECT_CARRIED):
                # (re)grabbed: a new cycle starts - a new event needs a new release + ground contact
                o.holder, o.assoc, o.cycle_event = hand.person_tid, "HAND", False
                o.release_t, o.fall_seen, o.fall_drop, o.crowded, o.hand_scores = None, False, 0.0, False, []
                o.held_time = 0.0
                self._set(o, S.OBJECT_HELD, t)
            if o.state in (S.OBJECT_HELD, S.OBJECT_CARRIED):
                o.holder_hand = hand
                if hand.person_tid is not None:
                    o.holder = hand.person_tid
                o.hand_scores.append(hand.score)
                o.held_time = t - o.in_hand_since
                win = [h for h in o.history if t - h.t <= 1.0]
                moved = math.hypot(win[-1].bx - win[0].bx, win[-1].by - win[0].by) / self._h if len(win) > 1 else 0
                self._set(o, S.OBJECT_CARRIED if moved >= cfg.carry_motion else S.OBJECT_HELD, t)
                near = self._bin_at(o.last.cx, o.last.cy, t, "opening") or self._bin_at(o.last.cx, o.last.cy, t, "box")
                if near and not o.approaching_bin:
                    o.approaching_bin = True
                    self._log(t, "activity", o, f"MOVING_TO_BIN {near}")
            return

        o.in_hand_since = None
        if o.state in (S.OBJECT_HELD, S.OBJECT_CARRIED):
            self._maybe_release(o, t, visible)
            return
        if o.state in (S.OBJECT_DETECTED, S.OBJECT_PICKED_UP, S.OBJECT_ON_GROUND):
            if o.state == S.OBJECT_PICKED_UP:
                self._set(o, S.OBJECT_DETECTED, t)
            # never held by an observed hand: only a real fall can start an (uncertain) cycle
            if self._descent_speed(o, t) >= cfg.fall_speed and not o.cycle_event:
                past = [h for h in o.history if t - h.t <= 0.4]
                o.release_t, o.release_by, o.holder, o.assoc = t, past[0].by, None, ""
                o.fall_seen, o.release_hand_visible = True, False
                self._set(o, S.OBJECT_FALLING, t)
            elif self._still(o, t, cfg.settle_s) and self._on_ground(o) and o.rest_by is None:
                o.rest_by = o.last.by
            return
        if o.state in (S.OBJECT_RELEASED, S.OBJECT_FALLING):
            descent = (o.last.by - (o.release_by if o.release_by is not None else o.last.by)) / self._h
            o.fall_drop = max(o.fall_drop, descent)
            if self._descent_speed(o, t) >= cfg.fall_speed and descent >= cfg.fall_min:
                o.fall_seen = True
                self._set(o, S.OBJECT_FALLING, t)
            if self._still(o, t, cfg.settle_s):
                self._settled(o, t, visible, events)

    def _maybe_release(self, o: ObjectState, t: float, visible: dict) -> None:
        cfg = self.cfg
        holder_hands = [h for h in self.hands if h.person_tid == o.holder] or self.hands
        gone_for = t - (o.last_in_hand or t)
        if holder_hands:
            gap = min(_dist_to_box(h.x, h.y, o.last_bbox) / h.size for h in holder_hands)
            falling_away = gap >= cfg.release_gap and self._descent_speed(o, t) >= cfg.fall_speed
            if (gone_for >= cfg.release_min_s and gap >= cfg.release_gap) or falling_away:
                # falling_away: at ~7 FPS a dropped object can leave the frame within 2-3 frames,
                # before the timer runs out - clear separation + independent fall is enough.
                self._release(o, t, hand_visible=True, visible=visible)
                if falling_away:
                    o.fall_seen = True
                    self._set(o, S.OBJECT_FALLING, t)
            return
        # no hand visible at all: release only if the object visibly moves on its own (falls)
        if self._descent_speed(o, t) >= cfg.fall_speed and gone_for >= cfg.release_min_s:
            self._release(o, t, hand_visible=False, visible=visible)
            o.fall_seen = True
            self._set(o, S.OBJECT_FALLING, t)
        elif gone_for >= cfg.hand_lost_timeout_s and self._still(o, t, cfg.settle_s):
            self._log(t, "activity", o, "PUT_DOWN_UNSEEN")     # hand left view, object resting: no event
            self._set(o, S.OBJECT_DETECTED, t)

    def _release(self, o: ObjectState, t: float, hand_visible: bool, visible: dict) -> None:
        o.release_t = o.last_in_hand or t
        past = [h for h in o.history if h.t <= o.release_t]
        o.release_by = past[-1].by if past else o.last.by
        o.release_hand_visible = hand_visible
        o.fall_seen, o.fall_drop = False, 0.0
        others = [h for h in self.hands if h.person_tid not in (None, o.holder) and
                  _dist_to_box(h.x, h.y, o.last_bbox) / h.size <= self.cfg.crowd_hand_gap]
        o.crowded = bool(others)
        self._set(o, S.OBJECT_RELEASED, t)

    def _settled(self, o: ObjectState, t: float, visible: dict, events: list) -> None:
        bin_ref = self._bin_at(o.last.cx, o.last.cy, t, "interior") and \
            self._bin_at(o.last.bx, o.last.by - 1, t, "interior")
        if bin_ref:
            events.append(self._disposal(o, bin_ref, t, "object came to rest INSIDE the dustbin", "RESTING_IN_BIN"))
            return
        if not self._on_ground(o):
            # put on a table / shelf - not the calibrated ground: no event
            self._log(t, "activity", o, "PLACED_ON_SURFACE")
            self._set(o, S.OBJECT_DETECTED, t)
            return
        self._set(o, S.OBJECT_ON_GROUND, t)
        o.rest_by = o.last.by
        if not o.cycle_event:
            events.append(self._raise(o, t, landed=True))

    def _lost(self, o: ObjectState, t: float, events: list) -> None:
        cfg = self.cfg
        if not o.history or o.state in (S.DISPOSED_IN_DUSTBIN, S.DISPOSAL_UNVERIFIED):
            return
        if o.state == S.DISPOSAL_PENDING:
            if t - o.pending_since >= cfg.disposal_confirm_s:
                events.append(self._disposal(o, o.pending_bin, t, "object went in through the dustbin opening and "
                                             "did not reappear", "ENTERED_BIN_OPENING"))
            return
        if t - o.last_seen <= cfg.lost_timeout_s * 0.5:
            return
        active = o.state in (S.OBJECT_HELD, S.OBJECT_CARRIED, S.OBJECT_RELEASED, S.OBJECT_FALLING) or o.observing
        if active:
            ls = o.last_seen
            opening = self._bin_at(o.last.cx, o.last.cy, ls, "opening")
            moving_in = self._descent_speed(o, ls, 0.6) > 0 or o.state in (S.OBJECT_RELEASED, S.OBJECT_FALLING) \
                or o.carried
            if opening and moving_in:
                o.prev_state, o.pending_since, o.pending_bin = o.state, o.last_seen, opening
                self._set(o, S.DISPOSAL_PENDING, t)
                return
            front = self._bin_at(o.last.cx, o.last.cy, ls, "box")
            if front:
                events.append(self._unverified(o, front, t))
                return
        if t - o.last_seen <= cfg.lost_timeout_s:
            return
        if o.observing:
            events.append(self._resolve(o, "OBJECT_LOST", t, "object left view during the observation period"))
            return
        if o.state == S.OBJECT_FALLING and not o.cycle_event and cfg.report_lost_falls:
            events.append(self._raise(o, t, landed=False))
            self._set(o, S.OBJECT_DETECTED, t)
        elif o.state in (S.OBJECT_RELEASED, S.OBJECT_FALLING):
            self._set(o, S.OBJECT_DETECTED, t)

    # ------------------------------------------------------------- events
    def _raise(self, o: ObjectState, t: float, landed: bool) -> ActionEvent:
        cfg = self.cfg
        reasons = []
        holder = o.holder
        start = o.release_t if o.release_t is not None else t
        person_recent = any(p.last_seen >= start - cfg.unknown_person_window_s for p in self.persons.values())
        if holder is not None:
            reasons.append(f"{o.ref} ({o.label}) was held in a detected hand by {self._pref(holder)} "
                           f"for {o.held_time:.1f}s")
            reasons.append("object separated from the hand" if o.release_hand_visible
                           else "object left the hand area while the hand was NOT visible")
        reasons.append(f"downward fall observed ({o.fall_drop:.2f} of frame height)" if o.fall_seen
                       else "no falling motion observed (object may have been placed)")
        reasons.append("object settled inside the calibrated ground zone" if landed
                       else "object fell out of view - ground contact NOT observed")
        weak = []
        if holder is None:
            weak.append("no hand / person association before the fall (possible accident)")
        elif o.assoc != "HAND" or not o.release_hand_visible:
            weak.append("hand association uncertain")
        if not o.fall_seen:
            weak.append("no drop motion")
        if not landed:
            weak.append("ground contact not seen")
        if o.crowded:
            weak.append("AMBIGUOUS: another person's hand near the object at release")
        if o.kind == "unknown":
            weak.append("object category unknown")
        if o.low_vis_frames > 0.5 * max(1, len(o.history)):
            weak.append("low visibility during most of the event")
        if holder is None and not person_recent:
            state = S.UNKNOWN_PERSON
            reasons.append("no person was visible during the event - UNKNOWN PERSON")
        elif weak:
            state = S.UNCERTAIN
            reasons.append("UNCERTAIN: " + "; ".join(weak))
        else:
            state = S.SUSPECTED_LITTERING
        if o.kind == "item":
            reasons.append("object is a NON-WASTE item (e.g. phone, book) - logged, no incident")
        confs = [h.conf for h in o.history]
        det = sum(confs) / len(confs) if confs else 0.0
        conf = det * (0.25 + 0.2 * (o.assoc == "HAND") + 0.2 * o.fall_seen + 0.2 * landed +
                      0.15 * o.release_hand_visible)
        assoc = 0.0
        if holder is not None:
            hs = sum(o.hand_scores) / len(o.hand_scores) if o.hand_scores else 0.4
            assoc = min(1.0, o.held_time / 1.0) * hs
            if o.crowded:
                assoc *= 0.5
        reasons.append("person ID is a temporary, anonymous tracking ID - a POSSIBLE association, "
                       "not an identification")
        walked = holder is not None and (holder not in self.persons or t - self.persons[holder].last_seen > 0.5)
        if walked:
            reasons.append(f"{self._pref(holder)} is no longer in view (walked away)")
        o.cycle_event = True
        o.dropper = holder
        self._log(t, "event", o, state.value)
        if landed:
            o.observing, o.observe_until, o.rest_by = True, t + cfg.observe_seconds, o.last.by
            self._set(o, S.AWAITING_ADMIN_REVIEW, t)
        p_bbox = self.persons[holder].bbox_at(start) if holder in self.persons else None
        return ActionEvent(state, o.track_id, o.ref, o.label, holder if assoc > 0 else None,
                           self._pref(holder) if assoc > 0 else None, assoc, conf, reasons, t, o.last_bbox, walked,
                           None, None, o.release_t, p_bbox, o.material, o.assoc)

    def _observe(self, o: ObjectState, t: float, hand: Hand | None, in_hand: bool, events: list) -> None:
        bin_ref = self._bin_at(o.last.cx, o.last.cy, t, "interior")
        lifted = o.rest_by is not None and o.rest_by - o.last.by >= self.cfg.pickup_lift * self._h
        if in_hand and lifted:
            pid = hand.person_tid
            if o.dropper is None:
                res, why = "OBJECT_PICKED_UP", f"{self._pref(pid)} picked the object up (dropper unknown)"
            elif pid == o.dropper:
                res, why = "SELF_CORRECTED", f"{self._pref(pid)} picked their object back up"
            else:
                res, why = "CLEANED_BY_OTHER_PERSON", f"{self._pref(pid)} (a different person) picked the object up"
            events.append(self._resolve(o, res, t, why, pid))
            o.rest_by = None
            return
        if bin_ref and self._still(o, t, self.cfg.settle_s):
            events.append(self._disposal(o, bin_ref, t, "object moved INTO the dustbin", "RESTING_IN_BIN"))
            return
        if t >= o.observe_until:
            events.append(self._resolve(o, "UNRESOLVED", t,
                                        f"object still on the ground after {self.cfg.observe_seconds:.0f}s"))
            self._set(o, S.OBJECT_ON_GROUND, t)

    def _resolve(self, o: ObjectState, res: str, t: float, why: str, pid: int | None = None) -> ActionEvent:
        o.observing = False
        self._log(t, "resolution", o, res, self._pref(pid))
        if res in ("SELF_CORRECTED", "CLEANED_BY_OTHER_PERSON", "OBJECT_PICKED_UP"):
            self._set(o, S.OBJECT_PICKED_UP, t)
        return ActionEvent(S.RESOLUTION, o.track_id, o.ref, o.label, pid, self._pref(pid), 0.0, 0.0, [why], t,
                           o.last_bbox, False, res, o.incident_id, material=o.material)

    def _disposal(self, o: ObjectState, bin_ref: str, t: float, why: str, method: str) -> ActionEvent:
        """VERIFIED proper disposal. Never an incident, never a fine. If the object belonged to an
        earlier littering incident, the event links to it (cleanup / self-correction)."""
        o.observing, o.cycle_event, o.pending_since = False, True, None
        disposer = o.holder
        cleanup = o.incident_id is not None or (o.dropper is not None and disposer is not None and disposer != o.dropper)
        self._log(t, "event", o, S.DISPOSED_IN_DUSTBIN.value, self._pref(disposer))
        self._set(o, S.DISPOSED_IN_DUSTBIN, t)
        reasons = [why, f"dustbin {bin_ref}", "PROPER WASTE DISPOSAL - no incident, no fine"]
        if cleanup:
            reasons.append("the object belonged to an earlier suspected-littering event - recorded as cleanup")
        assoc = "HAND" if o.assoc == "HAND" and disposer is not None else ""
        return ActionEvent(S.DISPOSED_IN_DUSTBIN, o.track_id, o.ref, o.label, disposer if assoc else None,
                           self._pref(disposer) if assoc else None, 1.0 if assoc else 0.0, 0.0, reasons, t,
                           o.last_bbox, False, "DISPOSED_IN_DUSTBIN", o.incident_id, o.release_t, None, o.material,
                           assoc, bin_ref, method, True, cleanup)

    def _unverified(self, o: ObjectState, bin_ref: str, t: float) -> ActionEvent:
        """The object vanished at the bin's front / side: it may be behind the bin or occluded.
        NOT a confirmed disposal and NOT littering."""
        o.observing, o.cycle_event = False, True
        self._log(t, "event", o, S.DISPOSAL_UNVERIFIED.value)
        self._set(o, S.DISPOSAL_UNVERIFIED, t)
        reasons = ["object disappeared at the front/side of the dustbin, not through its opening",
                   "possibly hidden behind the bin or occluded - disposal NOT confirmed (UNCERTAIN)"]
        return ActionEvent(S.DISPOSAL_UNVERIFIED, o.track_id, o.ref, o.label, None, None, 0.0, 0.0, reasons, t,
                           o.last_bbox, False, "DISPOSAL_UNVERIFIED", o.incident_id, o.release_t, None, o.material,
                           "", bin_ref, "VANISHED_AT_BIN_FRONT", False, False)
