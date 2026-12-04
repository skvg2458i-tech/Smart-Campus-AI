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

    def detect(self, frame, track=True, t=None):
        return FrameResult(next(self.frames))

    def reset_tracking(self):
        pass

    def describe(self):
        return {"test_double": True}


class ScriptedHands:
    """Test double for the MediaPipe hand tracker."""
    available = True
    last_latency_ms = 1.0

    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, frame):
        return next(self.frames)


def _p(x=400):
    return Detection("person", "person", 0.9, (x, 100, x + 260, 700), 1, ref="P-001")


def _b(cx, by):
    return Detection("waste", "plastic bottle", 0.7, (cx - 10, by - 40, cx + 10, by), 7, ref="W-001",
                     material="PLASTIC_WASTE")


def _hand(x, y):
    from ai.hands import Hand
    return Hand(x, y, (x - 30, y - 30, x + 30, y + 30), 0.9)


def test_holding_writes_nothing_and_a_real_drop_writes_one_evidence_package(tmp_path, monkeypatch):
    db = tmp_path / "p.db"
    init_db(db)
    monkeypatch.setattr("database.db.DB_PATH", db)
    dets, hands = [], []
    for _ in range(150):                                  # 10 s holding the bottle still
        dets.append([_p(), _b(520, 340)]); hands.append([_hand(520, 320)])
    hold_frames = len(dets)
    y = 340
    while y < 650:                                        # released: falls while the hand stays up
        y = min(650, y + 45)
        dets.append([_p(), _b(520, y)]); hands.append([_hand(520, 320)])
    for _ in range(80):                                   # settles; observation continues
        dets.append([_p(), _b(520, 650)]); hands.append([_hand(520, 320)])
    ev_root = tmp_path / "ev"
    pipe = Pipeline(ScriptedDetector(dets), db_path=db, evidence_root=ev_root, hand_tracker=ScriptedHands(hands))
    pipe.start_session()
    frame = np.full((720, 1280, 3), 120, np.uint8)
    for i in range(len(dets)):
        pipe.process(frame, t=1000 + i / 15)
        if i == hold_frames - 1:
            assert not ev_root.exists() or not any(ev_root.rglob("*")), "holding must not write evidence"
            assert pipe.incident_ids == []
    pipe.end_session()

    assert len(pipe.incident_ids) == 1                    # one drop -> one incident
    inc = svc.get_incident(pipe.incident_ids[0], db)
    assert inc["detection_category"] == "SUSPECTED_LITTERING"
    assert inc["status"] == "AWAITING_VERIFICATION" and inc["assigned_student_id"] is None
    assert inc["person_ref"] == "P-001" and inc["object_ref"] == "W-001"
    for key in ("pre_event_path", "release_path", "ground_path", "post_event_path", "person_photo_path",
                "object_photo_path", "screenshot_path", "frame_path", "metadata_path", "clip_path"):
        assert inc[key] and Path(inc[key]).exists(), key
    assert svc.student_display(inc) == ("Unknown Student", "Not available")


# ------------------------------------------------------- object recognition: visibility & fair naming
def test_visibility_flags_cut_off_close_and_blurred_objects():
    from ai.detector import assess_visibility
    cfg = ModelConfig()
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (540, 960, 3), dtype=np.uint8)          # high-detail texture
    assert assess_visibility(sharp, (300, 200, 400, 300), cfg) == []
    assert "cut off by the frame edge" in assess_visibility(sharp, (0, 200, 100, 300), cfg)
    assert "very close to the camera" in assess_visibility(sharp, (100, 50, 800, 500), cfg)
    flat = np.full((540, 960, 3), 128, np.uint8)                          # no detail = blurred
    assert "blurred" in assess_visibility(flat, (300, 200, 400, 300), cfg)


def test_box_size_never_changes_the_category():
    d = _bare_detector("world")
    bottle = d.taxonomy.by_name("plastic bottle")
    small = d._classify(bottle, 0.5, 1, True, 960 * 540, (400, 200, 440, 280))
    huge = d._classify(bottle, 0.5, 2, True, 960 * 540, (50, 20, 900, 530))
    assert small[0].name == huge[0].name == "plastic bottle" and small[1] == huge[1] == "waste"


def test_low_visibility_frames_cannot_establish_a_name():
    d = _bare_detector("world")
    box = (0, 0, 900, 530)
    item = d.taxonomy.by_name("box")
    for _ in range(10):                                  # close-up, cut-off view keeps saying "box"
        r = d._classify(item, 0.6, 3, True, 960 * 540, box, low_vis=True)
    assert r == (None, "unknown")                        # never confirmed from poor views alone


def test_ambiguous_waste_vs_non_waste_is_not_named():
    d = _bare_detector("world")
    bottle, phone = d.taxonomy.by_name("plastic bottle"), d.taxonomy.by_name("mobile phone")
    box = (300, 100, 500, 400)
    for i in range(6):                                   # alternates bottle / phone with similar scores
        r = d._classify(bottle if i % 2 else phone, 0.5, 4, True, 960 * 540, box)
    assert r == (None, "unknown")


def test_equal_naming_threshold_for_waste_and_non_waste():
    cfg = ModelConfig()
    assert cfg.thresholds["world"]["waste"] == cfg.thresholds["world"]["item"]
