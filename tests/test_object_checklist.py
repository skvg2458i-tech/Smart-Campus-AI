"""Object checklist scoring, report generation and the new admin outcomes.

The pipeline/detector here are tiny test doubles that hold a pre-filled object log; the
live system scores what the real model logged during the window.
"""
import sqlite3
from types import SimpleNamespace

import pytest

from database.db import connect
from database.seed import seed
from services import incidents as svc
from services import object_tests as ot


class FakeDet:
    def __init__(self, mode="world", vocab=("plastic bottle", "book", "aluminum can", "paper sheet")):
        self.mode, self._v = mode, set(vocab)
        self.model_name = f"test-{mode}"
        self.cfg = SimpleNamespace(unknown_enabled=True)

    def supports(self, name):
        return name in self._v


def _pipe(frames):
    return SimpleNamespace(object_log=[(100 + i * 0.1, dets) for i, dets in enumerate(frames)])


def test_pass_when_expected_label_seen_often_enough():
    frames = [[("W-001", "aluminum can", "METAL_WASTE", 0.41)]] * 12 + [[]] * 8
    r = ot.evaluate("Aluminum can", _pipe(frames), FakeDet(), 0, 1e9)
    assert r["verdict"] == "PASS" and r["hit_frames"] == 12 and r["best_conf"] == 0.41


def test_fail_lists_what_was_seen_instead():
    frames = [[("O-001", "book", "NON_WASTE", 0.5)]] * 20
    r = ot.evaluate("Paper sheet", _pipe(frames), FakeDet(), 0, 1e9)
    assert r["verdict"] == "FAIL" and "book" in r["reason"]


def test_unsupported_in_coco_mode():
    r = ot.evaluate("Cardboard", _pipe([[]] * 20), FakeDet("coco", ("plastic bottle",)), 0, 1e9)
    assert r["verdict"] == "UNSUPPORTED"


def test_unknown_item_passes_only_without_a_waste_name():
    ok = [[("U-001", "unknown object", "UNKNOWN", 0.2)]] * 15
    assert ot.evaluate(ot.UNKNOWN_ITEM, _pipe(ok), FakeDet(), 0, 1e9)["verdict"] == "PASS"
    wrong = [[("W-001", "aluminum can", "METAL_WASTE", 0.35)]] * 15
    r = ot.evaluate(ot.UNKNOWN_ITEM, _pipe(wrong), FakeDet(), 0, 1e9)
    assert r["verdict"] == "FAIL" and "aluminum can" in r["reason"]


def test_report_marks_untested_items(tmp_path, monkeypatch):
    p = tmp_path / "r.db"
    monkeypatch.setattr("database.db.DB_PATH", p)
    seed()
    run = ot.evaluate("Book", _pipe([[("O-001", "book", "NON_WASTE", 0.6)]] * 10), FakeDet(), 0, 1e9)
    svc.save_object_test(run)
    md, data = ot.build_report(svc.list_object_tests(), {"world": {"model": "m", "fps": 5.9, "latency_ms": 169}})
    assert "| 13 | Book | book | **PASS**" in md
    assert "**NOT TESTED**" in md and data["summary"]["world"]["PASS"] == 1


@pytest.fixture()
def db(tmp_path, monkeypatch):
    p = tmp_path / "t.db"
    monkeypatch.setattr("services.receipts.RECEIPTS_DIR", tmp_path / "receipts")
    seed(p)
    return p


def _incident(db):
    ev = {"state": "SUSPECTED_LITTERING", "object_label": "plastic bottle", "confidence": 0.6,
          "observe_until": "2099-01-01T00:00:00", "object_material": "PLASTIC_WASTE", "reasons": ["test fixture"]}
    return svc.create_incident(ev, {}, db_path=db)


def test_self_corrected_and_cleaned_close_without_fine(db):
    a, b = _incident(db), _incident(db)
    assert svc.get_incident(a, db)["resolution"] == "OBSERVING"
    svc.mark_self_corrected(a, "admin", "picked it up", db)
    svc.mark_cleaned_by_other(b, "admin", "", db)
    for iid in (a, b):
        with pytest.raises(svc.AccessDenied):
            svc.associate_student(iid, 1, "admin", db)
        with pytest.raises(svc.AccessDenied):
            svc.issue_fine(iid, 200, "admin", db)
        with pytest.raises(sqlite3.IntegrityError):          # DB trigger, bypassing the service layer
            with connect(db) as c:
                c.execute("INSERT INTO fines(receipt_no,incident_id,student_id,amount,currency,issued_by,issued_at)"
                          " VALUES (?,?,1,100,'INR','admin','now')", (f"X{iid}", iid))
    assert {i["id"] for i in svc.list_incidents("CLOSED_NO_FINE", db)} == {a, b}


def test_ai_resolution_is_informative_only(db):
    iid = _incident(db)
    svc.set_resolution(iid, "SELF_CORRECTED", ["P-001 picked the object back up"], "P-001", db)
    inc = svc.get_incident(iid, db)
    assert inc["resolution"] == "SELF_CORRECTED" and inc["status"] == "AWAITING_VERIFICATION"
