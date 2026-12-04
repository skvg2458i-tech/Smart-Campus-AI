"""Incident, fine and student business logic (all access-controlled operations live here)."""
from __future__ import annotations

import json
import secrets
from datetime import datetime
from pathlib import Path

from config import settings
from database.db import audit, connect, get_setting, new_incident_id, now_iso, rows, verify_secret
from services.logger import get_logger

log = get_logger("incidents")


class AccessDenied(PermissionError):
    pass


# ------------------------------------------------------------------ auth
def authenticate_admin(username: str, password: str, db_path=None) -> bool:
    with connect(db_path) as conn:
        r = conn.execute("SELECT password_hash FROM admins WHERE username=?", (username,)).fetchone()
        ok = bool(r) and verify_secret(password, r["password_hash"])
        audit(conn, username or "?", "ADMIN_LOGIN_OK" if ok else "ADMIN_LOGIN_FAIL")
    return ok


def authenticate_student(usn: str, pin: str, db_path=None) -> dict | None:
    usn = (usn or "").strip().upper()
    with connect(db_path) as conn:
        r = conn.execute("SELECT * FROM students WHERE usn=?", (usn,)).fetchone()
        ok = bool(r) and verify_secret(pin, r["pin_hash"])
        audit(conn, usn or "?", "STUDENT_LOGIN_OK" if ok else "STUDENT_LOGIN_FAIL")
    if not ok:
        return None
    s = dict(r)
    s.pop("pin_hash", None)
    return s


# ------------------------------------------------------------- incidents
def create_incident(event: dict, evidence: dict, session_id: int | None = None, db_path=None,
                    incident_id: str | None = None) -> str:
    iid = incident_id or new_incident_id()
    with connect(db_path) as conn:
        conn.execute(
            """INSERT INTO incidents(id, created_at, event_time, detection_category, object_category,
                   object_track_id, object_ref, person_track_id, person_ref, association_conf, confidence,
                   activity, reasons, screenshot_path, frame_path, person_photo_path, object_photo_path,
                   clip_path, metadata_path, session_id, object_material, observe_until, resolution,
                   pre_event_path, release_path, ground_path)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (iid, now_iso(), event.get("event_time", now_iso()), event["state"], event["object_label"],
             event.get("object_track_id"), event.get("object_ref"), event.get("person_track_id"),
             event.get("person_ref"), event.get("association_conf"), event["confidence"],
             describe_activity(event), json.dumps(event.get("reasons", [])),
             evidence.get("screenshot_path"), evidence.get("frame_path"), evidence.get("person_photo_path"),
             evidence.get("object_photo_path"), None, evidence.get("metadata_path"), session_id,
             event.get("object_material"), event.get("observe_until"),
             "OBSERVING" if event.get("observe_until") else None,
             evidence.get("pre_event_path"), evidence.get("release_path"), evidence.get("ground_path")),
        )
        if session_id:
            conn.execute("UPDATE monitor_sessions SET incidents = incidents + 1 WHERE id=?", (session_id,))
        audit(conn, "ai-pipeline", "INCIDENT_CREATED", iid, {"state": event["state"]})
    log.info("Incident %s created (%s, conf %.2f)", iid, event["state"], event["confidence"])
    return iid


def describe_activity(event: dict) -> str:
    """Short human-readable action classification stored with the incident."""
    st = event.get("state")
    if st == "SUSPECTED_LITTERING":
        base = "Suspected littering: held, released, fell, settled on the ground"
    elif st == "UNKNOWN_PERSON":
        base = "Object fell and landed - UNKNOWN PERSON (nobody visible)"
    elif st == "UNCERTAIN":
        weak = next((r for r in event.get("reasons", []) if r.startswith("UNCERTAIN:")), "")
        base = "Uncertain drop - " + (weak[len("UNCERTAIN: "):] if weak else "evidence insufficient")
    else:
        base = str(st)
    if event.get("walked_away"):
        base += " - person walked away"
    if not event.get("person_ref") and st == "UNCERTAIN" and any(
            "person unknown" in r for r in event.get("reasons", [])):
        base = "Uncertain: object appeared on the ground - person unknown"
    if any("AMBIGUOUS" in r for r in event.get("reasons", [])):
        base += " - ambiguous person-object association"
    return base


RESOLUTION_TEXT = {
    "OBSERVING": "Observing (AI still watching the object)",
    "UNRESOLVED": "Unresolved - object still lying there",
    "SELF_CORRECTED": "Self-corrected - same person picked it up",
    "CLEANED_BY_OTHER": "Cleaned up by another person",
    "DISPOSED_IN_BIN": "Disposed in dustbin",
    "OBJECT_LOST": "Object left view - outcome unknown",
    "PICKED_UP": "Picked up by a tracked person (who dropped it is unknown)",
    "OBJECT_PICKED_UP": "Picked up by a tracked person (who dropped it is unknown)",
    "CLEANED_BY_OTHER_PERSON": "Cleaned up by another person",
    "DISPOSED_IN_DUSTBIN": "Disposed in dustbin",
    None: "-",
}


def set_resolution(incident_id: str, resolution: str, reasons: list, person_ref: str | None = None,
                   db_path=None) -> None:
    """AI observation outcome after a suspected drop. Informative only - never changes the
    verification status and never creates a fine."""
    notes = "; ".join(reasons) + (f" (person {person_ref})" if person_ref else "")
    with connect(db_path) as conn:
        conn.execute("UPDATE incidents SET resolution=?, resolution_at=?, resolution_notes=? WHERE id=?",
                     (resolution, now_iso(), notes, incident_id))
        audit(conn, "ai-pipeline", "INCIDENT_RESOLUTION", incident_id, {"resolution": resolution, "notes": notes})
    log.info("Incident %s resolution: %s", incident_id, resolution)


def student_display(inc: dict) -> tuple[str, str]:
    """(name, USN) shown for an incident. Unknown until an admin associates a student."""
    if inc.get("assigned_student_id"):
        return inc.get("student_name") or "?", inc.get("student_usn") or "?"
    return "Unknown Student", "Not available"


def set_post_evidence(incident_id: str, clip_path: str, post_path: str, db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE incidents SET clip_path=?, post_event_path=? WHERE id=?",
                     (clip_path, post_path, incident_id))


def set_clip_path(incident_id: str, clip_path: str, db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE incidents SET clip_path=? WHERE id=?", (clip_path, incident_id))


VIEWS = {
    "AWAITING_VERIFICATION": "i.status='AWAITING_VERIFICATION'",
    "CONFIRMED_UNASSIGNED": "i.status='CONFIRMED' AND i.assigned_student_id IS NULL",
    "CONFIRMED_ASSIGNED": "i.status='CONFIRMED' AND i.assigned_student_id IS NOT NULL",
    "CONFIRMED": "i.status='CONFIRMED'",
    "REJECTED": "i.status='REJECTED'",
    "SELF_CORRECTED": "i.status='SELF_CORRECTED'",
    "CLEANED_BY_OTHER": "i.status='CLEANED_BY_OTHER'",
    "CLOSED_NO_FINE": "i.status IN ('REJECTED','SELF_CORRECTED','CLEANED_BY_OTHER')",
}


def list_incidents(status: str | None = None, db_path=None) -> list[dict]:
    """status: None (all), a raw status, or a view key from VIEWS (e.g. CONFIRMED_UNASSIGNED)."""
    sql = """SELECT i.*, s.usn AS student_usn, s.name AS student_name, f.receipt_no, f.amount AS fine_amount,
                    f.status AS fine_status
             FROM incidents i
             LEFT JOIN students s ON s.id = i.assigned_student_id
             LEFT JOIN fines f ON f.incident_id = i.id"""
    params: tuple = ()
    if status:
        if status not in VIEWS:
            raise ValueError(f"Unknown incident view {status}")
        sql += " WHERE " + VIEWS[status]
    sql += " ORDER BY i.created_at DESC"
    with connect(db_path) as conn:
        return rows(conn, sql, params)


def get_incident(incident_id: str, db_path=None) -> dict | None:
    with connect(db_path) as conn:
        r = rows(conn, """SELECT i.*, s.usn AS student_usn, s.name AS student_name,
                                 f.receipt_no, f.amount AS fine_amount, f.status AS fine_status
                          FROM incidents i LEFT JOIN students s ON s.id=i.assigned_student_id
                          LEFT JOIN fines f ON f.incident_id = i.id
                          WHERE i.id=?""", (incident_id,))
    return r[0] if r else None


def confirm_incident(incident_id: str, admin: str, notes: str = "", db_path=None) -> None:
    """Admin confirms the littering action from the evidence. The person stays 'Unknown Student'."""
    with connect(db_path) as conn:
        inc = conn.execute("SELECT status FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if not inc:
            raise ValueError("Incident not found")
        if inc["status"] != "AWAITING_VERIFICATION":
            raise ValueError(f"Incident is already {inc['status']}")
        conn.execute(
            "UPDATE incidents SET status='CONFIRMED', reviewed_by=?, reviewed_at=?, review_notes=? WHERE id=?",
            (admin, now_iso(), notes, incident_id),
        )
        audit(conn, admin, "INCIDENT_CONFIRMED", incident_id, {"notes": notes})


def associate_student(incident_id: str, student_id: int | None, admin: str, db_path=None) -> None:
    """MANUAL step: an admin links a confirmed incident to a (fictional) student record after
    identifying the person themselves. Pass None to clear the link. Never done automatically."""
    with connect(db_path) as conn:
        inc = conn.execute("SELECT status FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if not inc:
            raise ValueError("Incident not found")
        if inc["status"] != "CONFIRMED":
            raise AccessDenied("Confirm the incident before associating a student")
        if conn.execute("SELECT 1 FROM fines WHERE incident_id=?", (incident_id,)).fetchone():
            raise ValueError("A fine was already issued; the student can no longer be changed")
        if student_id is not None and not conn.execute("SELECT 1 FROM students WHERE id=?", (student_id,)).fetchone():
            raise ValueError("Student not found")
        conn.execute(
            "UPDATE incidents SET assigned_student_id=?, student_assigned_by=?, student_assigned_at=? WHERE id=?",
            (student_id, admin if student_id else None, now_iso() if student_id else None, incident_id),
        )
        audit(conn, admin, "STUDENT_ASSOCIATED" if student_id else "STUDENT_CLEARED", incident_id,
              {"student_id": student_id})


def _close_incident(incident_id: str, status: str, admin: str, notes: str, db_path=None) -> None:
    with connect(db_path) as conn:
        inc = conn.execute("SELECT status FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if not inc:
            raise ValueError("Incident not found")
        if inc["status"] != "AWAITING_VERIFICATION":
            raise ValueError(f"Incident is already {inc['status']}")
        conn.execute(
            "UPDATE incidents SET status=?, reviewed_by=?, reviewed_at=?, review_notes=? WHERE id=?",
            (status, admin, now_iso(), notes, incident_id),
        )
        audit(conn, admin, f"INCIDENT_{status}", incident_id, {"notes": notes})


def reject_incident(incident_id: str, admin: str, notes: str = "", db_path=None) -> None:
    _close_incident(incident_id, "REJECTED", admin, notes, db_path)


def mark_self_corrected(incident_id: str, admin: str, notes: str = "", db_path=None) -> None:
    """Admin: the person picked their own litter back up. Closed, no fine possible."""
    _close_incident(incident_id, "SELF_CORRECTED", admin, notes, db_path)


def mark_cleaned_by_other(incident_id: str, admin: str, notes: str = "", db_path=None) -> None:
    """Admin: someone else cleaned it up; the original dropper is not established. Closed, no fine."""
    _close_incident(incident_id, "CLEANED_BY_OTHER", admin, notes, db_path)


# ----------------------------------------------------------------- fines
NO_FINE_RESOLUTIONS = {
    "DISPOSED_IN_DUSTBIN": "the AI saw the object being put into a dustbin (proper disposal)",
    "PROPER_WASTE_DISPOSAL": "the AI saw the object being put into a dustbin (proper disposal)",
    "CLEANED_BY_OTHER_PERSON": "the AI saw another person clean it up",
    "CLEANED_BY_OTHER": "the AI saw another person clean it up",
    "SELF_CORRECTED": "the AI saw the person pick their own object back up",
    "OBJECT_PICKED_UP": "the AI saw the object being picked up",
    "PICKED_UP": "the AI saw the object being picked up",
}


def fine_block_reason(inc: dict) -> str | None:
    """Backend rule deciding whether an incident may EVER be fined (mirrored by a DB trigger).
    Returns None when a fine is allowed, else the reason it is refused."""
    if inc.get("status") != "CONFIRMED":
        return "Only administrator-confirmed incidents can generate fines"
    if inc.get("detection_category") != "SUSPECTED_LITTERING":
        return (f"No fine for a {inc.get('detection_category')} event - only incidents the AI classified as "
                "SUSPECTED_LITTERING (complete drop evidence) can be fined")
    if inc.get("resolution") in NO_FINE_RESOLUTIONS:
        return "No fine: " + NO_FINE_RESOLUTIONS[inc["resolution"]]
    if not inc.get("assigned_student_id"):
        return "Associate a student with this incident before issuing a fine"
    return None


def is_disposal_id(any_id: str, db_path=None) -> bool:
    with connect(db_path) as conn:
        return conn.execute("SELECT 1 FROM disposal_events WHERE id=?", (any_id,)).fetchone() is not None


# ------------------------------------------------------- proper disposal (positive events)
def record_disposal(ev: dict, evidence: dict, session_id=None, db_path=None, disposal_id: str | None = None) -> str:
    """Store a dustbin-disposal event in its OWN table. Never creates an incident or a fine."""
    did = disposal_id or f"DSP-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3).upper()}"
    verified = bool(ev.get("verified"))
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT OR IGNORE INTO disposal_events(id, created_at, event_time, status, classification, method,
                   object_category, object_material, object_ref, person_ref, bin_ref, is_cleanup,
                   related_incident_id, reasons, screenshot_path, release_path, clip_path, metadata_path, session_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (did, now_iso(), ev.get("event_time", now_iso()), "VERIFIED" if verified else "UNVERIFIED",
             "PROPER_WASTE_DISPOSAL" if verified else "DISPOSAL_UNVERIFIED", ev.get("method"),
             ev.get("object_label"), ev.get("object_material"), ev.get("object_ref"), ev.get("person_ref"),
             ev.get("bin_ref"), int(bool(ev.get("is_cleanup"))), ev.get("incident_id"),
             json.dumps(ev.get("reasons", [])), evidence.get("screenshot_path"), evidence.get("release_path"),
             evidence.get("clip_path"), evidence.get("metadata_path"), session_id))
        if cur.rowcount == 0:
            return did                     # duplicate - already recorded
        audit(conn, "ai-pipeline", "DISPOSAL_RECORDED", did,
              {"verified": verified, "related_incident": ev.get("incident_id")})
        if verified and ev.get("incident_id"):
            # the littered object ended up in a bin: the incident can no longer be fined
            r = conn.execute("SELECT resolution FROM incidents WHERE id=?", (ev["incident_id"],)).fetchone()
            if r and r["resolution"] not in ("SELF_CORRECTED", "CLEANED_BY_OTHER_PERSON", "CLEANED_BY_OTHER"):
                conn.execute("UPDATE incidents SET resolution='DISPOSED_IN_DUSTBIN', resolution_at=?, "
                             "resolution_notes=? WHERE id=?",
                             (now_iso(), f"object later put into the dustbin ({did})", ev["incident_id"]))
    log.info("Disposal %s recorded (%s)", did, "VERIFIED" if verified else "UNVERIFIED")
    return did


def set_disposal_clip(disposal_id: str, clip_path: str, db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE disposal_events SET clip_path=? WHERE id=?", (clip_path, disposal_id))


def list_disposals(status: str | None = None, db_path=None) -> list[dict]:
    sql = "SELECT * FROM disposal_events"
    params: tuple = ()
    if status:
        sql += " WHERE status=?"
        params = (status,)
    with connect(db_path) as conn:
        return rows(conn, sql + " ORDER BY event_time DESC", params)

def current_fine_amount(db_path=None) -> float:
    return float(get_setting("fine_amount", str(settings.fine.default_amount), db_path))


def issue_fine(incident_id: str, amount: float, admin: str, db_path=None) -> dict:
    """Create a DEMONSTRATION fine + PDF receipt. Only CONFIRMED incidents qualify (also enforced by a DB trigger)."""
    from services.receipts import generate_receipt

    fc = settings.fine
    if not (fc.min_amount <= amount <= fc.max_amount):
        raise ValueError(f"Fine must be between {fc.min_amount:.0f} and {fc.max_amount:.0f} {fc.currency}")
    if is_disposal_id(incident_id, db_path):
        raise AccessDenied("Proper waste disposal events can never be fined")
    inc = get_incident(incident_id, db_path)
    if not inc:
        raise ValueError("Incident not found")
    reason = fine_block_reason(inc)
    if reason:
        raise AccessDenied(reason)
    receipt_no = f"DEMO-RCPT-{datetime.now():%Y%m%d}-{secrets.token_hex(3).upper()}"
    with connect(db_path) as conn:
        conn.execute(
            """INSERT INTO fines(receipt_no, incident_id, student_id, amount, currency, issued_by, issued_at)
               VALUES (?,?,?,?,?,?,?)""",
            (receipt_no, incident_id, inc["assigned_student_id"], amount, fc.currency, admin, now_iso()),
        )
        audit(conn, admin, "FINE_ISSUED", incident_id, {"receipt_no": receipt_no, "amount": amount})
    fine = get_fine(receipt_no, db_path)
    path = generate_receipt(fine)
    with connect(db_path) as conn:
        conn.execute("UPDATE fines SET receipt_path=? WHERE receipt_no=?", (str(path), receipt_no))
    fine["receipt_path"] = str(path)
    return fine


def get_fine(receipt_no: str, db_path=None) -> dict | None:
    with connect(db_path) as conn:
        r = rows(conn, """SELECT f.*, s.usn, s.name AS student_name, s.department, s.semester,
                                 i.event_time, i.object_category, i.detection_category, i.confidence,
                                 i.reviewed_by, i.reviewed_at, i.person_ref, i.object_ref, i.activity,
                                 i.screenshot_path, i.person_photo_path, i.object_photo_path, i.clip_path,
                                 i.student_assigned_by, i.student_assigned_at
                          FROM fines f JOIN students s ON s.id=f.student_id JOIN incidents i ON i.id=f.incident_id
                          WHERE f.receipt_no=?""", (receipt_no,))
    return r[0] if r else None


def list_fines(student_id: int | None = None, db_path=None) -> list[dict]:
    sql = """SELECT f.*, s.usn, s.name AS student_name, s.department, i.event_time, i.object_category,
                    i.detection_category, i.screenshot_path, i.review_notes
             FROM fines f JOIN students s ON s.id=f.student_id JOIN incidents i ON i.id=f.incident_id"""
    params: tuple = ()
    if student_id is not None:
        sql += " WHERE f.student_id=?"
        params = (student_id,)
    sql += " ORDER BY f.issued_at DESC"
    with connect(db_path) as conn:
        return rows(conn, sql, params)


def student_fine_for(student_id: int, receipt_no: str, db_path=None) -> dict:
    """Access control: a student may only open their own fine/receipt."""
    fine = get_fine(receipt_no, db_path)
    if not fine or fine["student_id"] != student_id:
        raise AccessDenied("This receipt does not belong to the logged-in student")
    return fine


def simulate_payment(student_id: int, receipt_no: str, db_path=None) -> None:
    fine = student_fine_for(student_id, receipt_no, db_path)
    if fine["status"] == "PAID_SIMULATED":
        return
    with connect(db_path) as conn:
        conn.execute("UPDATE fines SET status='PAID_SIMULATED', paid_at=? WHERE receipt_no=?", (now_iso(), receipt_no))
        audit(conn, fine["usn"], "PAYMENT_SIMULATED", receipt_no)
    from services.receipts import generate_receipt
    generate_receipt(get_fine(receipt_no, db_path))  # refresh PDF with paid status


def list_students(db_path=None) -> list[dict]:
    with connect(db_path) as conn:
        return rows(conn, "SELECT id, usn, name, department, semester, email FROM students ORDER BY usn")


# ----------------------------------------------------------------- stats
def stats(db_path=None) -> dict:
    with connect(db_path) as conn:
        q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "frames": q("SELECT COALESCE(SUM(frames),0) FROM monitor_sessions"),
            "person_detections": q("SELECT COALESCE(SUM(person_detections),0) FROM monitor_sessions"),
            "waste_detections": q("SELECT COALESCE(SUM(waste_detections),0) FROM monitor_sessions"),
            "unique_persons": q("SELECT COALESCE(SUM(unique_persons),0) FROM monitor_sessions"),
            "unique_waste": q("SELECT COALESCE(SUM(unique_waste),0) FROM monitor_sessions"),
            "sessions": q("SELECT COUNT(*) FROM monitor_sessions"),
            "incidents": q("SELECT COUNT(*) FROM incidents"),
            "awaiting": q("SELECT COUNT(*) FROM incidents WHERE status='AWAITING_VERIFICATION'"),
            "confirmed": q("SELECT COUNT(*) FROM incidents WHERE status='CONFIRMED'"),
            "confirmed_unassigned": q("SELECT COUNT(*) FROM incidents WHERE status='CONFIRMED' "
                                      "AND assigned_student_id IS NULL"),
            "rejected": q("SELECT COUNT(*) FROM incidents WHERE status='REJECTED'"),
            "self_corrected": q("SELECT COUNT(*) FROM incidents WHERE status='SELF_CORRECTED'"),
            "cleaned_by_other": q("SELECT COUNT(*) FROM incidents WHERE status='CLEANED_BY_OTHER'"),
            "unknown_objects": q("SELECT COUNT(*) FROM unknown_objects"),
            "disposals_verified": q("SELECT COUNT(*) FROM disposal_events WHERE status='VERIFIED'"),
            "disposals_unverified": q("SELECT COUNT(*) FROM disposal_events WHERE status='UNVERIFIED'"),
            "disposals_cleanup": q("SELECT COUNT(*) FROM disposal_events WHERE status='VERIFIED' AND is_cleanup=1"),
            "fines": q("SELECT COUNT(*) FROM fines"),
            "fines_total": q("SELECT COALESCE(SUM(amount),0) FROM fines"),
            "fines_paid": q("SELECT COUNT(*) FROM fines WHERE status='PAID_SIMULATED'"),
        }


def evidence_exists(path: str | None) -> bool:
    return bool(path) and Path(path).exists()


# ------------------------------------------------------------- test lab
def save_test_run(run: dict, db_path=None) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO test_runs(scenario, started_at, ended_at, expected, observed, verdict, reason,
                   operator, notes) VALUES (?,?,?,?,?,?,?,?,?)""",
            (run["scenario"], run["started_at"], run["ended_at"], run["expected"],
             json.dumps(run["observed"], default=str), run["verdict"], run.get("reason"),
             run.get("operator"), run.get("notes")),
        )
        audit(conn, run.get("operator") or "?", "TEST_RUN", run["scenario"], {"verdict": run["verdict"]})
        return cur.lastrowid


def list_test_runs(db_path=None) -> list[dict]:
    with connect(db_path) as conn:
        return rows(conn, "SELECT * FROM test_runs ORDER BY id DESC")


# -------------------------------------------------------- unknown objects
def save_unknown_object(session_id, det, crop_img, frame, db_path=None, root=None) -> int:
    import cv2
    from config import EVIDENCE_DIR
    folder = Path(root or (EVIDENCE_DIR / "unknown")) / datetime.now().strftime("%Y%m%d")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%H%M%S}_s{session_id or 0}_{det.name}"
    img_path, frame_path = folder / f"{stem}.jpg", folder / f"{stem}_frame.jpg"
    cv2.imwrite(str(img_path), crop_img)
    cv2.imwrite(str(frame_path), frame)
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO unknown_objects(session_id, ref, seen_at, confidence, model_guess, bbox, image_path,
                   frame_path) VALUES (?,?,?,?,?,?,?,?)""",
            (session_id, det.name, now_iso(), round(det.conf, 3), det.raw_label,
             json.dumps([round(v, 1) for v in det.bbox]), str(img_path), str(frame_path)))
        return cur.lastrowid


def list_unknown_objects(limit: int = 60, db_path=None) -> list[dict]:
    with connect(db_path) as conn:
        return rows(conn, "SELECT * FROM unknown_objects ORDER BY id DESC LIMIT ?", (limit,))


def review_unknown_object(obj_id: int, label: str, admin: str, db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE unknown_objects SET review_label=?, reviewed_by=? WHERE id=?", (label, admin, obj_id))


def set_unknown_mask(obj_id: int, mask_path: str, db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE unknown_objects SET mask_path=? WHERE id=?", (mask_path, obj_id))


# ------------------------------------------------------- object tests
def save_object_test(run: dict, db_path=None) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO object_tests(item, expected, mode, model, started_at, ended_at, frames, hit_frames,
                   best_conf, observed, verdict, reason, operator, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run["item"], run["expected"], run["mode"], run["model"], run["started_at"], run["ended_at"],
             run["frames"], run["hit_frames"], run.get("best_conf"), json.dumps(run["observed"]), run["verdict"],
             run.get("reason"), run.get("operator"), run.get("notes")))
        return cur.lastrowid


def list_object_tests(db_path=None) -> list[dict]:
    with connect(db_path) as conn:
        return rows(conn, "SELECT * FROM object_tests ORDER BY id DESC")
