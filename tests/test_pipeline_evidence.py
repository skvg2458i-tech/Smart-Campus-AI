"""Pipeline + evidence + detector-threshold tests.

The pipeline test uses a TEST DOUBLE in place of YOLO that replays a scripted
trajectory, so the evidence/DB path can be checked without a camera. It is a
test fixture only; the live system always uses the real YOLO model.
"""
from pathlib import Path

import numpy as np

from ai.detector import Detection, Detector, FrameResult
from config import ModelConfig
from database.db import init_db
from services import incidents as svc
from services.pipeline import Pipeline


def _bare_detector(mode="coco") -> Detector:
    """Detector without model weights - only threshold / labelling logic is exercised."""
    from ai.detector import _TrackLabels
    from ai.taxonomy import load_taxonomy
    d = object.__new__(Detector)
    d.cfg = ModelConfig()
    d.mode = mode
    d.taxonomy = load_taxonomy()
    d.thr = dict(d.cfg.thresholds[mode])
    d._labels, d._confirmed, d._refs, d._counters = _TrackLabels(), set(), {}, {}
    d.person_model = d.world_model = d.waste_model = None
    return d


def test_new_tracks_need_confidence_but_confirmed_tracks_survive_weak_frames():
    d = _bare_detector("coco")                               # person 0.40, waste 0.25
    assert not d._accept("waste", 0.15, 5, track=True)      # weak box cannot START a bottle track
    assert d._accept("waste", 0.30, 5, track=True)          # confident box confirms it
    assert d._accept("waste", 0.12, 5, track=True)          # hand occlusion: weak box keeps it
    assert not d._accept("waste", 0.05, 5, track=True)
    assert d._accept("person", 0.50, 9, track=True)
    assert not d._accept("person", 0.19, 9, track=True)     # no lingering ghost person boxes
    assert d._accept("person", 0.30, 9, track=True)


def test_display_ids_are_sequential_per_kind():
    d = _bare_detector()
    assert [d._ref_for("person", 4), d._ref_for("waste", 7), d._ref_for("person", 11), d._ref_for("person", 4),
            d._ref_for("item", 3), d._ref_for("bin", 8), d._ref_for("unknown", 9)] \
        == ["P-001", "W-001", "P-002", "P-001", "O-001", "B-001", "U-001"]
    d.reset_tracking()
    assert d._ref_for("waste", 99) == "W-001"


def test_world_low_confidence_names_become_unknown_not_waste():
    """Real case seen on the webcam: headphones scored 'drink can' 0.26 -> must not be called a can."""
    d = _bare_detector("world")                              # waste names need >= 0.30
    can = d.taxonomy.by_name("aluminum can")
    box = (100, 100, 300, 300)
    assert d._classify(can, 0.26, 1, True, 960 * 540, box) == (None, "unknown")
    # the same track later scores confidently -> it gets the name
    ent, kind = d._classify(can, 0.45, 1, True, 960 * 540, box)
    assert ent.name == "aluminum can" and kind == "waste"


def test_world_label_voting_keeps_the_stronger_name():
    d = _bare_detector("world")
    book, paper = d.taxonomy.by_name("book"), d.taxonomy.by_name("paper sheet")
    box = (100, 100, 300, 300)
    for c in (0.5, 0.45, 0.5):
        d._classify(book, c, 2, True, 960 * 540, box)
    ent, kind = d._classify(paper, 0.35, 2, True, 960 * 540, box)   # one-frame flicker to "paper"
    assert ent.name == "book" and kind == "item"


def test_generic_prompt_and_tiny_boxes():
    d = _bare_detector("world")
    assert d._classify(None, 0.4, 3, True, 960 * 540, (0, 0, 200, 200)) == (None, "unknown")   # "object" prompt
    assert d._classify(None, 0.4, 4, True, 960 * 540, (0, 0, 10, 10)) is None                 # too small
    person = d.taxonomy.by_name("person")
    assert d._classify(person, 0.1, 5, True, 960 * 540, (0, 0, 200, 400)) is None             # never unknown


def test_coco_mode_has_no_unknown_objects():
    d = _bare_detector("coco")
    assert d._classify(None, 0.9, 1, True, 960 * 540, (0, 0, 200, 200)) is None


class ScriptedDetector:
    """Test double: returns pre-scripted detections frame by frame."""

    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, frame, track=True):
        return FrameResult(next(self.frames))

    def reset_tracking(self):
        pass

    def describe(self):
        return {"test_double": True}


def _p(x):
    return Detection("person", "person", 0.9, (x, 150, x + 160, 570), 1, ref="P-001")


def _b(cx, cy):
    return Detection("waste", "plastic_bottle", 0.7, (cx - 10, cy - 20, cx + 10, cy + 20), 7, ref="W-001")


def test_suspected_incident_saves_person_object_frame_video_and_db_row(tmp_path, monkeypatch):
    db = tmp_path / "p.db"
    init_db(db)
    monkeypatch.setattr("database.db.DB_PATH", db)
    script, px = [], 100
    for _ in range(30):
        px += 8
        script.append([_p(px), _b(px + 150, 380)])
    by = 380
    for i in range(8):
        px += 8; by += 35
        script.append([_p(px), _b(px - 8 * i + 150, by)])
    bx = px - 56 + 150
    for _ in range(40):
        px += 12
        script.append([_p(px), _b(bx, by)])
    pipe = Pipeline(ScriptedDetector(script), db_path=db, evidence_root=tmp_path / "ev")
    pipe.start_session()
    frame = np.full((720, 1280, 3), 120, np.uint8)
    for i in range(len(script)):
        pipe.process(frame, t=1000 + i / 15)
    pipe.end_session()

    assert len(pipe.incident_ids) == 1
    inc = svc.get_incident(pipe.incident_ids[0], db)
    assert inc["detection_category"] == "SUSPECTED_LITTERING"
    assert inc["status"] == "AWAITING_VERIFICATION" and inc["assigned_student_id"] is None
    assert inc["person_ref"] == "P-001" and inc["object_ref"] == "W-001"
    for key in ("person_photo_path", "object_photo_path", "screenshot_path", "frame_path", "metadata_path",
                "clip_path"):
        assert inc[key] and Path(inc[key]).exists(), key
    assert svc.student_display(inc) == ("Unknown Student", "Not available")
