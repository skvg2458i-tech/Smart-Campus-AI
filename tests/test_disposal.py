"""Proper dustbin disposal vs littering, and the backend rule that disposal is never fined.

Trajectories are hand-written test inputs for the rules (not AI detections).
Frame 1280x720 at 15 FPS. Dustbin box (700, 450, 860, 700): opening band y 363-537, x 708-852.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from ai.action_analysis import ActionAnalyzer, EventState as S
from ai.detector import Detection, FrameResult
from database.db import connect, init_db
from database.seed import seed
from services import incidents as svc
from tests.test_action_analysis import FPS, H, W, _drop_sequence, _held, hand, obj, person

BIN = (700, 450, 860, 700)


def dustbin():
    return Detection("bin", "dustbin", 0.6, BIN, 50, ref="B-001", material="DUSTBIN")


def run(frames, **kw):
    a = ActionAnalyzer(**kw)
    ev = []
    for i, (dets, hands) in enumerate(frames):
        ev += a.update(dets, i / FPS, (H, W, 3), hands)
    return a, ev


def incidents(ev):
    return [e for e in ev if e.state in (S.SUSPECTED_LITTERING, S.UNCERTAIN, S.UNKNOWN_PERSON)]


def disposals(ev):
    return [e for e in ev if e.state == S.DISPOSED_IN_DUSTBIN]


def _throw_into_bin(label="plastic bottle", material="PLASTIC_WASTE", with_bin=True):
    def o(cx, by):
        return obj(1, cx, by, label=label, material=material)
    extra = [dustbin()] if with_bin else []
    frames = [([person(1, 400), o(600, 340)] + extra, [hand(600, 320)]) for _ in range(22)]   # held 1.5 s
    for cx, by in ((650, 330), (700, 340), (740, 380), (770, 440), (780, 480)):             # arc into the bin
        frames.append(([person(1, 400), o(cx, by)] + extra, [hand(600, 320)]))
    frames += [([person(1, 400)] + extra, [hand(600, 320)])] * 60                            # gone inside
    return frames


# ------------------------------------------------------------------ 1-3 proper disposal
def test_bottle_thrown_inside_bin_is_proper_disposal():
    _, ev = run(_throw_into_bin())
    d = disposals(ev)
    assert len(d) == 1 and d[0].verified and d[0].method == "ENTERED_BIN_OPENING" and incidents(ev) == []


def test_paper_placed_inside_bin_by_hand_is_proper_disposal():
    def paper(cx, by):
        return obj(1, cx, by, label="paper sheet", material="PAPER_WASTE")
    frames = [([person(1, 400), paper(600, 340), dustbin()], [hand(600, 320)]) for _ in range(22)]
    for i in range(1, 9):                                        # carried in the hand to above the bin
        frames.append(([person(1, 400), paper(600 + 22 * i, 340 + 14 * i), dustbin()], [hand(600 + 22 * i, 320 + 14 * i)]))
    frames += [([person(1, 400), dustbin()], [hand(776, 440)])] * 10   # hand inside the opening, paper gone
    frames += [([person(1, 400), dustbin()], [hand(600, 320)])] * 40   # hand comes back empty
    _, ev = run(frames)
    d = disposals(ev)
    assert len(d) == 1 and d[0].verified and incidents(ev) == []


def test_wrapper_thrown_inside_bin_is_proper_disposal():
    _, ev = run(_throw_into_bin("plastic wrapper"))
    assert len(disposals(ev)) == 1 and incidents(ev) == []


# ------------------------------------------------------------------ 4 / near-miss = littering
def test_waste_dropped_outside_bin_goes_to_admin_review():
    frames = [(dets + [dustbin()], hands) for dets, hands in _drop_sequence()]   # lands at x=520, bin at 700+
    _, ev = run(frames)
    assert [e.state for e in incidents(ev)] == [S.SUSPECTED_LITTERING] and disposals(ev) == []


def test_thrown_near_bin_but_landing_outside_is_littering():
    frames = [(dets + [dustbin()], hands) for dets, hands in _drop_sequence(ox=690)]   # 10 px left of the bin
    _, ev = run(frames)
    assert [e.state for e in incidents(ev)] == [S.SUSPECTED_LITTERING] and disposals(ev) == []


# ------------------------------------------------------------------ 5 / 6 no incident
def test_person_carrying_bottle_past_bin_no_incident():
    frames = _held(20) + [([person(1, 400 + 6 * i), obj(1, 520 + 6 * i, 340), dustbin()],
                           [hand(520 + 6 * i, 320)]) for i in range(60)]
    _, ev = run(frames)
    assert ev == []


def test_person_holding_paper_no_incident():
    frames = [([person(1, 400), obj(1, 520, 340, label="paper sheet", material="PAPER_WASTE"), dustbin()],
               [hand(520, 320)]) for _ in range(150)]
    _, ev = run(frames)
    assert ev == []


# ------------------------------------------------------------------ 7 / 8 not confirmed
def test_object_passing_in_front_of_bin_is_not_disposal():
    frames = _held(20, oy=600)
    for i in range(60):                                          # carried low, right across the bin's front
        x = 520 + 8 * i
        frames.append(([person(1, 400 + 8 * i), obj(1, x, 620), dustbin()], [hand(x, 600)]))
    _, ev = run(frames)
    assert disposals(ev) == [] and ev == []


def test_object_hidden_behind_bin_is_uncertain_not_disposal():
    frames = _held(20, oy=620)
    for i in range(1, 12):                                       # carried towards the bin's lower front
        x = 520 + 24 * i
        frames.append(([person(1, 400 + 10 * i), obj(1, x, 620), dustbin()], [hand(x, 600)]))
    frames += [([person(1, 510), dustbin()], [hand(900, 600)])] * 40   # object vanished behind the bin
    _, ev = run(frames)
    assert disposals(ev) == [] and incidents(ev) == []
    unv = [e for e in ev if e.state == S.DISPOSAL_UNVERIFIED]
    assert len(unv) == 1 and not unv[0].verified


def test_object_reappearing_after_entering_opening_is_not_disposal():
    frames = _throw_into_bin()[:27]                              # into the opening ...
    frames += [([person(1, 400), dustbin()], [hand(600, 320)])] * 12   # gone 0.8 s
    frames += [([person(1, 400), obj(1, 780, 480), dustbin()], [hand(600, 320)])] * 30   # ... back on the rim
    _, ev = run(frames)
    assert disposals(ev) == []


# ------------------------------------------------------------------ 9 cleanup
def test_another_person_cleans_up_litter_into_bin():
    frames = [(dets + [dustbin()], hands) for dets, hands in _drop_sequence()]          # P1 litters at x=520
    for i in range(1, 15):                                       # P2 lifts it ...
        frames.append(([person(1, 100), person(2, 450), obj(1, 520, 650 - 22 * i), dustbin()],
                       [hand(520, 630 - 22 * i)]))
    frames += [([person(1, 100), person(2, 450), obj(1, 520, 342), dustbin()], [hand(520, 322)])] * 8
    for i in range(1, 9):                                        # ... carries it to the bin opening ...
        x, y = 520 + 32 * i, 342 + 18 * i
        frames.append(([person(1, 100), person(2, 450), obj(1, x, y), dustbin()], [hand(x, y - 20)]))
    frames += [([person(1, 100), person(2, 450), dustbin()], [hand(776, 470)])] * 40   # ... and it goes in
    _, ev = run(frames)
    assert [e.state for e in incidents(ev)] == [S.SUSPECTED_LITTERING]
    assert [e.resolution for e in ev if e.state == S.RESOLUTION] == ["CLEANED_BY_OTHER_PERSON"]
    d = disposals(ev)
    assert len(d) == 1 and d[0].is_cleanup


# ------------------------------------------------------------------ robustness
def test_bin_hidden_by_person_is_remembered():
    frames = _throw_into_bin(with_bin=False)
    frames = [([dustbin()], [])] * 10 + [([], [])] * 60 + frames  # bin seen once, then hidden for 4.7 s
    _, ev = run(frames)
    assert len(disposals(ev)) == 1 and incidents(ev) == []


def test_admin_bin_zone_works_without_detection():
    zone = (700 / W, 450 / H, 860 / W, 700 / H)
    _, ev = run(_throw_into_bin(with_bin=False), bin_zones=[zone])
    assert len(disposals(ev)) == 1 and disposals(ev)[0].bin_ref == "BZ-1"


def test_without_any_bin_a_disappearing_throw_is_not_disposal():
    _, ev = run(_throw_into_bin(with_bin=False))
    assert disposals(ev) == []


# ------------------------------------------------------------------ 10 backend: never fined
@pytest.fixture()
def db(tmp_path, monkeypatch):
    p = tmp_path / "d.db"
    monkeypatch.setattr("services.receipts.RECEIPTS_DIR", tmp_path / "receipts")
    seed(p)
    return p


def _incident(db, state="SUSPECTED_LITTERING"):
    return svc.create_incident({"state": state, "object_label": "plastic bottle", "confidence": 0.6,
                                "reasons": ["test fixture"], "observe_until": "2099-01-01T00:00:00"}, {}, db_path=db)


def test_admin_cannot_fine_a_disposal_record(db):
    did = svc.record_disposal({"verified": True, "method": "ENTERED_BIN_OPENING", "object_label": "plastic bottle",
                               "object_ref": "W-001", "reasons": ["test fixture"]}, {}, db_path=db)
    with pytest.raises(svc.AccessDenied):
        svc.issue_fine(did, 200, "admin", db)
    with pytest.raises(sqlite3.IntegrityError):                  # direct SQL bypassing the service layer
        with connect(db) as c:
            c.execute("INSERT INTO fines(receipt_no,incident_id,student_id,amount,currency,issued_by,issued_at)"
                      " VALUES ('X',?,1,100,'INR','admin','now')", (did,))
    assert svc.list_fines(db_path=db) == []


def test_incident_later_put_in_bin_can_never_be_fined(db):
    iid = _incident(db)
    svc.confirm_incident(iid, "admin", "", db)
    svc.associate_student(iid, 1, "admin", db)
    svc.record_disposal({"verified": True, "method": "ENTERED_BIN_OPENING", "object_label": "plastic bottle",
                         "object_ref": "W-001", "incident_id": iid, "is_cleanup": True, "reasons": ["fixture"]},
                        {}, db_path=db)
    assert svc.get_incident(iid, db)["resolution"] == "DISPOSED_IN_DUSTBIN"
    with pytest.raises(svc.AccessDenied):
        svc.issue_fine(iid, 200, "admin", db)
    with pytest.raises(sqlite3.IntegrityError):
        with connect(db) as c:
            c.execute("INSERT INTO fines(receipt_no,incident_id,student_id,amount,currency,issued_by,issued_at)"
                      " VALUES ('Y',?,1,100,'INR','admin','now')", (iid,))


@pytest.mark.parametrize("res", ["CLEANED_BY_OTHER_PERSON", "SELF_CORRECTED", "OBJECT_PICKED_UP"])
def test_cleanup_or_pickup_resolutions_block_fines(db, res):
    iid = _incident(db)
    svc.set_resolution(iid, res, ["fixture"], None, db)
    svc.confirm_incident(iid, "admin", "", db)
    svc.associate_student(iid, 1, "admin", db)
    with pytest.raises(svc.AccessDenied):
        svc.issue_fine(iid, 200, "admin", db)


@pytest.mark.parametrize("state", ["UNCERTAIN", "UNKNOWN_PERSON"])
def test_uncertain_events_can_never_be_fined(db, state):
    iid = _incident(db, state)
    svc.confirm_incident(iid, "admin", "", db)
    svc.associate_student(iid, 1, "admin", db)
    with pytest.raises(svc.AccessDenied):
        svc.issue_fine(iid, 200, "admin", db)


def test_disposal_can_never_be_stored_as_an_incident(db):
    with pytest.raises(sqlite3.IntegrityError):
        svc.create_incident({"state": "DISPOSED_IN_DUSTBIN", "object_label": "plastic bottle", "confidence": 0.6},
                            {}, db_path=db)


def test_genuine_confirmed_littering_can_still_be_fined(db):
    iid = _incident(db)
    svc.confirm_incident(iid, "admin", "", db)
    svc.associate_student(iid, 1, "admin", db)
    assert svc.issue_fine(iid, 200, "admin", db)["incident_id"] == iid


def test_duplicate_disposal_records_are_ignored(db):
    ev = {"verified": True, "method": "RESTING_IN_BIN", "object_label": "paper sheet", "object_ref": "W-002",
          "event_time": "2026-11-27T10:00:00", "reasons": ["fixture"]}
    svc.record_disposal(ev, {}, session_id=None, db_path=db, disposal_id="DSP-A")
    svc.record_disposal(ev, {}, session_id=None, db_path=db, disposal_id="DSP-A")
    assert len(svc.list_disposals(db_path=db)) == 1


# ------------------------------------------------------------------ end to end through the pipeline
class _Scripted:
    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, frame, track=True, t=None):
        return FrameResult(next(self.frames))

    def reset_tracking(self):
        pass

    def describe(self):
        return {"test_double": True}


class _Hands:
    available, last_latency_ms = True, 1.0

    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, frame):
        return next(self.frames)


def test_pipeline_records_disposal_and_creates_no_incident_or_fine(tmp_path, monkeypatch):
    from services.pipeline import Pipeline
    db = tmp_path / "p.db"
    init_db(db)
    monkeypatch.setattr("database.db.DB_PATH", db)
    frames = _throw_into_bin()
    pipe = Pipeline(_Scripted([d for d, _ in frames]), db_path=db, evidence_root=tmp_path / "ev",
                    hand_tracker=_Hands([h for _, h in frames]))
    pipe.start_session()
    img = np.full((720, 1280, 3), 120, np.uint8)
    for i in range(len(frames)):
        pipe.process(img, t=2000 + i / FPS)
    pipe.end_session()
    assert pipe.incident_ids == [] and svc.list_incidents(db_path=db) == []
    rows = svc.list_disposals(db_path=db)
    assert len(rows) == 1 and rows[0]["status"] == "VERIFIED" and rows[0]["classification"] == "PROPER_WASTE_DISPOSAL"
    assert rows[0]["clip_path"] and Path(rows[0]["clip_path"]).exists()
    assert svc.list_fines(db_path=db) == []
