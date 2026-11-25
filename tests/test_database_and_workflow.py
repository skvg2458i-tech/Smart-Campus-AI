"""Database relationships, access control, receipts and evidence writing."""
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from database.db import connect, init_db
from database.seed import seed
from services import incidents as svc
from services.evidence import EvidenceRecorder, write_clip


@pytest.fixture()
def db(tmp_path, monkeypatch):
    p = tmp_path / "t.db"
    monkeypatch.setattr("services.receipts.RECEIPTS_DIR", tmp_path / "receipts")
    seed(p)
    return p


def _incident(db, tmp_path):
    ev = {"state": "SUSPECTED_LITTERING", "object_label": "plastic_bottle", "object_track_id": 7,
          "person_track_id": 1, "association_conf": 0.8, "confidence": 0.6, "reasons": ["test"]}
    return svc.create_incident(ev, {"screenshot_path": str(tmp_path / "s.jpg")}, db_path=db)


def test_seed_creates_fictional_students_and_admin(db):
    students = svc.list_students(db)
    assert len(students) == 6
    assert all(s["usn"].startswith("1XX") for s in students)
    assert svc.authenticate_admin("admin", "admin@123", db)
    assert not svc.authenticate_admin("admin", "wrong", db)
    assert svc.authenticate_student("1xx22ai001", "1234", db)["name"] == "Aarav Demo"
    assert svc.authenticate_student("1XX22AI001", "0000", db) is None


def test_fine_requires_confirmed_incident(db, tmp_path):
    iid = _incident(db, tmp_path)
    with pytest.raises(svc.AccessDenied):
        svc.issue_fine(iid, 200, "admin", db)
    # the DB trigger also blocks a direct insert that bypasses the service layer
    with pytest.raises(sqlite3.IntegrityError):
        with connect(db) as c:
            c.execute("INSERT INTO fines(receipt_no,incident_id,student_id,amount,currency,issued_by,issued_at)"
                      " VALUES ('X',?,1,100,'INR','admin','now')", (iid,))


def test_rejected_incident_cannot_be_fined_or_reconfirmed(db, tmp_path):
    iid = _incident(db, tmp_path)
    svc.reject_incident(iid, "admin", "false positive", db)
    with pytest.raises(ValueError):
        svc.confirm_incident(iid, "admin", db_path=db)
    with pytest.raises(svc.AccessDenied):
        svc.issue_fine(iid, 200, "admin", db)


def test_full_review_flow_and_student_access_control(db, tmp_path):
    iid = _incident(db, tmp_path)
    s1, s2 = svc.list_students(db)[:2]
    svc.confirm_incident(iid, "admin", "verified on clip", db)
    assert svc.student_display(svc.get_incident(iid, db)) == ("Unknown Student", "Not available")
    with pytest.raises(svc.AccessDenied):          # confirmed but no student yet -> no fine
        svc.issue_fine(iid, 250, "admin", db)
    svc.associate_student(iid, s1["id"], "admin", db)
    fine = svc.issue_fine(iid, 250, "admin", db)
    pdf = Path(fine["receipt_path"])
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
    assert svc.list_fines(s1["id"], db)[0]["receipt_no"] == fine["receipt_no"]
    assert svc.list_fines(s2["id"], db) == []
    with pytest.raises(svc.AccessDenied):
        svc.student_fine_for(s2["id"], fine["receipt_no"], db)
    with pytest.raises(svc.AccessDenied):
        svc.simulate_payment(s2["id"], fine["receipt_no"], db)
    svc.simulate_payment(s1["id"], fine["receipt_no"], db)
    assert svc.get_fine(fine["receipt_no"], db)["status"] == "PAID_SIMULATED"
    # one fine per incident, and a fined incident is locked
    with pytest.raises(sqlite3.IntegrityError):
        svc.issue_fine(iid, 100, "admin", db)
    with pytest.raises(sqlite3.IntegrityError):
        with connect(db) as c:
            c.execute("UPDATE incidents SET assigned_student_id=? WHERE id=?", (s2["id"], iid))
    st = svc.stats(db)
    assert st["confirmed"] == 1 and st["fines"] == 1 and st["fines_paid"] == 1


def test_fine_amount_limits(db, tmp_path):
    iid = _incident(db, tmp_path)
    svc.confirm_incident(iid, "admin", db_path=db)
    svc.associate_student(iid, 1, "admin", db)
    with pytest.raises(ValueError):
        svc.issue_fine(iid, 1_000_000, "admin", db)


def test_receipt_is_labelled_demonstration_only(db, tmp_path):
    iid = _incident(db, tmp_path)
    svc.confirm_incident(iid, "admin", db_path=db)
    svc.associate_student(iid, 1, "admin", db)
    fine = svc.issue_fine(iid, 200, "admin", db)
    from pypdf import PdfReader
    text = PdfReader(fine["receipt_path"]).pages[0].extract_text()
    assert "DEMONSTRATION ONLY" in text and "1XX22AI001" in text
    assert f"evidence/{iid}/" in text            # evidence reference on the receipt


def test_evidence_clip_contains_pre_and_post_frames(tmp_path):
    rec = EvidenceRecorder(root=tmp_path)
    done = {}
    for i in range(40):                      # pre-event frames
        rec.push(np.full((240, 320, 3), i * 5, np.uint8), fps=10)
    out = rec.capture("INC-TEST", np.zeros((240, 320, 3), np.uint8), np.zeros((240, 320, 3), np.uint8),
                      {"k": 1}, fps=10, on_clip_done=lambda i, p: done.setdefault(i, p))
    for i in range(30):                      # post-event frames
        rec.push(np.full((240, 320, 3), 200, np.uint8), fps=10)
    rec.flush()
    assert Path(out["screenshot_path"]).exists() and Path(out["metadata_path"]).exists()
    assert "INC-TEST" in done
    cap = cv2.VideoCapture(done["INC-TEST"])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n >= 50   # ~3 s pre + 3 s post at 10 fps


def test_write_clip_is_h264(tmp_path):
    p = write_clip([np.zeros((120, 160, 3), np.uint8)] * 10, tmp_path / "c.mp4", 10)
    data = p.read_bytes()
    assert b"avc1" in data[:4096] or b"avc1" in data   # H.264 -> plays in browsers


def test_student_cannot_be_associated_before_confirmation(db, tmp_path):
    iid = _incident(db, tmp_path)
    with pytest.raises(svc.AccessDenied):
        svc.associate_student(iid, 1, "admin", db)
    # and the DB trigger blocks it even if the service layer is bypassed
    with pytest.raises(sqlite3.IntegrityError):
        with connect(db) as c:
            c.execute("UPDATE incidents SET assigned_student_id=1 WHERE id=?", (iid,))
    assert svc.get_incident(iid, db)["assigned_student_id"] is None


def test_unassigned_confirmed_incidents_are_listed_separately(db, tmp_path):
    a, b = _incident(db, tmp_path), _incident(db, tmp_path)
    svc.confirm_incident(a, "admin", db_path=db)
    svc.confirm_incident(b, "admin", db_path=db)
    svc.associate_student(b, 2, "admin", db)
    assert [i["id"] for i in svc.list_incidents("CONFIRMED_UNASSIGNED", db)] == [a]
    assert [i["id"] for i in svc.list_incidents("CONFIRMED_ASSIGNED", db)] == [b]
    assert svc.stats(db)["confirmed_unassigned"] == 1


def test_migration_from_v1_keeps_data(tmp_path):
    """Build a v1-schema database (old CHECK constraint), migrate it, check nothing was lost."""
    import database.db as dbm
    p = tmp_path / "old.db"
    v1 = dbm.SCHEMA.replace("    session_id           INTEGER REFERENCES monitor_sessions(id)\n);",
                            "    session_id           INTEGER REFERENCES monitor_sessions(id),\n"
                            "    CHECK (status != 'CONFIRMED' OR assigned_student_id IS NOT NULL)\n);")
    for col in ("object_ref", "person_ref", "activity", "frame_path", "person_photo_path", "object_photo_path",
                "student_assigned_by", "student_assigned_at"):
        v1 = "\n".join(l for l in v1.splitlines() if not l.strip().startswith(col + " "))
    c = sqlite3.connect(p)
    c.executescript(v1)
    c.execute("INSERT INTO incidents(id,created_at,event_time,detection_category,object_category,confidence)"
              " VALUES ('INC-V1','t','t','UNCERTAIN','plastic_bottle',0.4)")
    c.commit(); c.close()
    dbm.init_db(p)
    with connect(p) as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == 3
        assert c.execute("SELECT id FROM incidents").fetchall()[0][0] == "INC-V1"
        c.execute("UPDATE incidents SET status='CONFIRMED' WHERE id='INC-V1'")   # allowed without a student now
    assert list((tmp_path / "backups").glob("old_*_pre_v3.db"))
