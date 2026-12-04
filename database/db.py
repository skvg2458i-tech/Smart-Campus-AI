"""SQLite persistence layer.

Relationships
-------------
students 1---* incidents (assigned_student_id: set MANUALLY by an admin, only after confirmation;
                          NULL = "Unknown Student")
incidents 1---1 fines (fines.incident_id UNIQUE)
students 1---* fines
monitor_sessions: aggregated detection counters per camera session
test_runs: AI Test Lab scenario results

Integrity rules enforced *inside SQLite* (not just the UI):
* a student can only be associated with a CONFIRMED incident
* a fine can only be inserted for a CONFIRMED incident that has an associated student,
  and the fine's student must be that student
* once fined, an incident's status and student can no longer change
* fines only for AI-classified SUSPECTED_LITTERING (never UNCERTAIN / UNKNOWN_PERSON), never after the
  AI observed proper disposal, cleanup or self-correction of that object
* proper-disposal events live in their own table (disposal_events) and can never be an incident or a fine

Schema version is kept in PRAGMA user_version (current: 5). ``init_db`` migrates
older databases in place after writing a backup copy to data/backups/.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH, ensure_dirs

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS admins (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS students (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    usn         TEXT NOT NULL UNIQUE,
    name        TEXT NOT NULL,
    department  TEXT NOT NULL,
    semester    INTEGER NOT NULL,
    email       TEXT NOT NULL,
    pin_hash    TEXT NOT NULL,
    is_fictional INTEGER NOT NULL DEFAULT 1 CHECK (is_fictional = 1),
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id                   TEXT PRIMARY KEY,
    created_at           TEXT NOT NULL,
    event_time           TEXT NOT NULL,
    detection_category   TEXT NOT NULL,          -- SUSPECTED_LITTERING | UNCERTAIN
    object_category      TEXT NOT NULL,
    object_material      TEXT,                   -- PLASTIC_WASTE | PAPER_WASTE | ... | OTHER_WASTE
    object_track_id      INTEGER,
    object_ref           TEXT,                   -- display ID, e.g. W-001
    person_track_id      INTEGER,                -- temporary ByteTrack ID: a *possible* association only
    person_ref           TEXT,                   -- display ID, e.g. P-001
    association_conf     REAL,
    confidence           REAL NOT NULL,
    activity             TEXT,                   -- e.g. "drop + walked away"
    reasons              TEXT,                   -- JSON list of analysis reasons
    screenshot_path      TEXT,                   -- annotated full frame at ground contact
    pre_event_path       TEXT,                   -- frame ~2 s before the release
    release_path         TEXT,                   -- frame when the object left the hand
    ground_path          TEXT,                   -- frame when the object settled on the ground
    post_event_path      TEXT,                   -- frame ~3 s after ground contact
    frame_path           TEXT,                   -- raw full frame
    person_photo_path    TEXT,
    object_photo_path    TEXT,
    clip_path            TEXT,
    metadata_path        TEXT,
    observe_until        TEXT,                   -- end of the post-event observation period
    resolution           TEXT DEFAULT 'OBSERVING', -- OBSERVING | UNRESOLVED | SELF_CORRECTED | CLEANED_BY_OTHER |
                                                   -- DISPOSED_IN_BIN | OBJECT_LOST (set by the AI, informative)
    resolution_at        TEXT,
    resolution_notes     TEXT,
    status               TEXT NOT NULL DEFAULT 'AWAITING_VERIFICATION'
                          CHECK (status IN ('AWAITING_VERIFICATION','CONFIRMED','REJECTED',
                                            'SELF_CORRECTED','CLEANED_BY_OTHER')),
    assigned_student_id  INTEGER REFERENCES students(id) ON DELETE RESTRICT,   -- NULL = Unknown Student
    student_assigned_by  TEXT,
    student_assigned_at  TEXT,
    reviewed_by          TEXT,
    reviewed_at          TEXT,
    review_notes         TEXT,
    session_id           INTEGER REFERENCES monitor_sessions(id)
);

CREATE TABLE IF NOT EXISTS fines (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_no   TEXT NOT NULL UNIQUE,
    incident_id  TEXT NOT NULL UNIQUE REFERENCES incidents(id) ON DELETE RESTRICT,
    student_id   INTEGER NOT NULL REFERENCES students(id) ON DELETE RESTRICT,
    amount       REAL NOT NULL CHECK (amount > 0),
    currency     TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'UNPAID' CHECK (status IN ('UNPAID','PAID_SIMULATED')),
    issued_by    TEXT NOT NULL,
    issued_at    TEXT NOT NULL,
    paid_at      TEXT,
    receipt_path TEXT
);

CREATE TRIGGER IF NOT EXISTS fines_require_confirmed
BEFORE INSERT ON fines
FOR EACH ROW
WHEN (SELECT status FROM incidents WHERE id = NEW.incident_id) IS NOT 'CONFIRMED'
  OR (SELECT assigned_student_id FROM incidents WHERE id = NEW.incident_id) IS NOT NEW.student_id
  OR (SELECT detection_category FROM incidents WHERE id = NEW.incident_id) IS NOT 'SUSPECTED_LITTERING'
  OR COALESCE((SELECT resolution FROM incidents WHERE id = NEW.incident_id), '') IN
     ('DISPOSED_IN_DUSTBIN', 'PROPER_WASTE_DISPOSAL', 'CLEANED_BY_OTHER_PERSON', 'CLEANED_BY_OTHER',
      'SELF_CORRECTED', 'OBJECT_PICKED_UP', 'PICKED_UP')
  OR EXISTS (SELECT 1 FROM disposal_events WHERE id = NEW.incident_id)
BEGIN
    SELECT RAISE(ABORT, 'Fine refused: only an administrator-CONFIRMED SUSPECTED_LITTERING incident, assigned to this student and not followed by proper disposal / cleanup, can be fined');
END;

CREATE TRIGGER IF NOT EXISTS incidents_lock_after_fine
BEFORE UPDATE OF status, assigned_student_id ON incidents
FOR EACH ROW
WHEN EXISTS (SELECT 1 FROM fines WHERE incident_id = OLD.id)
BEGIN
    SELECT RAISE(ABORT, 'Incident already has a fine; it can no longer be changed');
END;

CREATE TRIGGER IF NOT EXISTS incidents_student_requires_confirmed
BEFORE UPDATE OF assigned_student_id ON incidents
FOR EACH ROW
WHEN NEW.assigned_student_id IS NOT NULL AND NEW.status IS NOT 'CONFIRMED'
BEGIN
    SELECT RAISE(ABORT, 'A student can only be associated with an administrator-CONFIRMED incident');
END;

CREATE TABLE IF NOT EXISTS test_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario     TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    ended_at     TEXT NOT NULL,
    expected     TEXT NOT NULL,
    observed     TEXT NOT NULL,          -- JSON of what the pipeline actually observed
    verdict      TEXT NOT NULL CHECK (verdict IN ('PASS','FAIL')),
    reason       TEXT,
    operator     TEXT,
    notes        TEXT
);

-- Positive events: proper waste disposal. Deliberately NOT related to fines in any way.
CREATE TABLE IF NOT EXISTS disposal_events (
    id                  TEXT PRIMARY KEY,           -- DSP-...
    created_at          TEXT NOT NULL,
    event_time          TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('VERIFIED', 'UNVERIFIED')),
    classification      TEXT NOT NULL CHECK (classification IN ('PROPER_WASTE_DISPOSAL', 'DISPOSAL_UNVERIFIED')),
    method              TEXT,                       -- ENTERED_BIN_OPENING | RESTING_IN_BIN | VANISHED_AT_BIN_FRONT
    object_category     TEXT,
    object_material     TEXT,
    object_ref          TEXT,
    person_ref          TEXT,                       -- only when reliably hand-associated
    bin_ref             TEXT,
    is_cleanup          INTEGER NOT NULL DEFAULT 0, -- someone disposed of earlier litter
    related_incident_id TEXT REFERENCES incidents(id),
    reasons             TEXT,
    screenshot_path     TEXT,
    release_path        TEXT,
    clip_path           TEXT,
    metadata_path       TEXT,
    session_id          INTEGER REFERENCES monitor_sessions(id),
    UNIQUE (session_id, object_ref, event_time)     -- one record per disposal
);

CREATE TRIGGER IF NOT EXISTS disposal_never_incident
BEFORE INSERT ON incidents
FOR EACH ROW
WHEN NEW.detection_category IN ('DISPOSED_IN_DUSTBIN', 'PROPER_WASTE_DISPOSAL', 'DISPOSAL_UNVERIFIED')
BEGIN
    SELECT RAISE(ABORT, 'A dustbin disposal can never be stored as a littering incident');
END;

CREATE TABLE IF NOT EXISTS unknown_objects (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER REFERENCES monitor_sessions(id),
    ref          TEXT NOT NULL,                 -- U-001 ...
    seen_at      TEXT NOT NULL,
    confidence   REAL,
    model_guess  TEXT,                          -- the low-confidence name the model hinted at (not trusted)
    bbox         TEXT,
    image_path   TEXT NOT NULL,
    frame_path   TEXT,
    mask_path    TEXT,                          -- optional SAM 2 boundary (on demand)
    review_label TEXT,                          -- what an admin says it actually is
    reviewed_by  TEXT
);

CREATE TABLE IF NOT EXISTS object_tests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    item          TEXT NOT NULL,                -- checklist item, e.g. "Aluminum can"
    expected      TEXT NOT NULL,                -- taxonomy entry name(s) that count as correct
    mode          TEXT NOT NULL,
    model         TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    ended_at      TEXT NOT NULL,
    frames        INTEGER NOT NULL,
    hit_frames    INTEGER NOT NULL,
    best_conf     REAL,
    observed      TEXT NOT NULL,                -- JSON: label -> frames
    verdict       TEXT NOT NULL CHECK (verdict IN ('PASS','FAIL','UNSUPPORTED')),
    reason        TEXT,
    operator      TEXT,
    notes         TEXT
);

CREATE TABLE IF NOT EXISTS monitor_sessions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at        TEXT NOT NULL,
    ended_at          TEXT,
    frames            INTEGER NOT NULL DEFAULT 0,
    person_detections INTEGER NOT NULL DEFAULT 0,
    waste_detections  INTEGER NOT NULL DEFAULT 0,
    unique_persons    INTEGER NOT NULL DEFAULT 0,
    unique_waste      INTEGER NOT NULL DEFAULT 0,
    incidents         INTEGER NOT NULL DEFAULT 0,
    avg_fps           REAL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    at         TEXT NOT NULL,
    actor      TEXT NOT NULL,
    action     TEXT NOT NULL,
    target     TEXT,
    details    TEXT
);

CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status);
CREATE INDEX IF NOT EXISTS idx_fines_student ON fines(student_id);
"""

SCHEMA_VERSION = 5

# v1 incidents columns, in order (used to copy data during the v1 -> v2 migration)
_V1_INCIDENT_COLS = ["id", "created_at", "event_time", "detection_category", "object_category",
                     "object_track_id", "person_track_id", "association_conf", "confidence", "reasons",
                     "screenshot_path", "clip_path", "metadata_path", "status", "assigned_student_id",
                     "reviewed_by", "reviewed_at", "review_notes", "session_id"]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- passwords
def hash_secret(secret: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, 120_000)
    return f"{salt.hex()}${digest.hex()}"


def verify_secret(secret: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split("$", 1)
    except ValueError:
        return False
    test = hashlib.pbkdf2_hmac("sha256", secret.encode(), bytes.fromhex(salt_hex), 120_000)
    return hmac.compare_digest(test.hex(), digest_hex)


# ---------------------------------------------------------------- connection
@contextmanager
def connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _backup(path: Path) -> Path | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    dest_dir = path.parent / "backups"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}_pre_v{SCHEMA_VERSION}.db"
    src = sqlite3.connect(path)
    dst = sqlite3.connect(dest)
    with dst:
        src.backup(dst)
    src.close()
    dst.close()
    return dest


def _migrate_rebuild_incidents(conn: sqlite3.Connection) -> None:
    """Rebuild `incidents` with the current definition (new columns / CHECK constraints).
    Every existing row and every column that still exists is copied; nothing is deleted."""
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE incidents RENAME TO incidents_v1")
        for trig in ("fines_require_confirmed", "incidents_lock_after_fine"):
            conn.execute(f"DROP TRIGGER IF EXISTS {trig}")
        conn.execute("DROP INDEX IF EXISTS idx_incidents_status")
        create = SCHEMA[SCHEMA.index("CREATE TABLE IF NOT EXISTS incidents ("):]
        create = create[:create.index(");") + 2]
        conn.execute(create)
        old_cols = [r[1] for r in conn.execute("PRAGMA table_info(incidents_v1)")]
        new_cols = {r[1] for r in conn.execute("PRAGMA table_info(incidents)")}
        cols = ", ".join(c for c in old_cols if c in new_cols)
        conn.execute(f"INSERT INTO incidents ({cols}) SELECT {cols} FROM incidents_v1")
        if "resolution" in new_cols and "resolution" not in old_cols:
            conn.execute("UPDATE incidents SET resolution = NULL")   # pre-v3 incidents were never observed
        n_old = conn.execute("SELECT COUNT(*) FROM incidents_v1").fetchone()[0]
        n_new = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        if n_old != n_new:
            raise RuntimeError(f"migration copied {n_new} of {n_old} incidents - aborting")
        conn.execute("DROP TABLE incidents_v1")
        if conn.execute("PRAGMA foreign_key_check").fetchall():
            raise RuntimeError("foreign key check failed after migration - aborting")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def init_db(db_path: Path | str | None = None) -> Path:
    """Create the schema, or migrate an older database in place (after a backup)."""
    ensure_dirs()
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        has_incidents = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='incidents'").fetchone()
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if has_incidents and version < SCHEMA_VERSION:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(incidents)")}
            if "person_photo_path" not in cols or "resolution" not in cols:
                conn.close()
                backup = _backup(path)
                conn = sqlite3.connect(path, timeout=10, isolation_level=None)
                _migrate_rebuild_incidents(conn)
                from services.logger import get_logger
                get_logger("db").info("Database migrated to schema v%d (backup: %s)", SCHEMA_VERSION, backup)
        # v5: the fines trigger gained stricter rules - always (re)create it from SCHEMA
        conn.execute("DROP TRIGGER IF EXISTS fines_require_confirmed")
        conn.executescript(SCHEMA)
        # v4: additive columns only (no rebuild needed; existing rows keep their data)
        have = {r[1] for r in conn.execute("PRAGMA table_info(incidents)")}
        for col in ("pre_event_path", "release_path", "ground_path", "post_event_path"):
            if col not in have:
                conn.execute(f"ALTER TABLE incidents ADD COLUMN {col} TEXT")
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    finally:
        conn.close()
    return path


def rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def audit(conn: sqlite3.Connection, actor: str, action: str, target: str | None = None, details: dict | None = None) -> None:
    conn.execute(
        "INSERT INTO audit_log(at, actor, action, target, details) VALUES (?,?,?,?,?)",
        (now_iso(), actor, action, target, json.dumps(details or {})),
    )


def new_incident_id() -> str:
    return f"INC-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6].upper()}"


# ---------------------------------------------------------------- settings
def get_setting(key: str, default: str | None = None, db_path=None) -> str | None:
    with connect(db_path) as conn:
        r = conn.execute("SELECT value FROM app_settings WHERE key=?", (key,)).fetchone()
    return r["value"] if r else default


def set_setting(key: str, value: str, actor: str = "system", db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO app_settings(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        audit(conn, actor, "SET_SETTING", key, {"value": value})
