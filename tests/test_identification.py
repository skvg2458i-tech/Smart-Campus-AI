"""Stage-2 object identification (ai/identify.py) and its integration in the detector.

Most tests use a TEST DOUBLE classifier that returns scripted scores, so the decision rules
(thresholds, margins, background, visibility, track fusion) are tested exactly. The tests at
the end run the REAL local CLIP model on real webcam crops saved earlier on this laptop; they
are skipped when the weights or those local evidence files are not present.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai.detector import Detection, Detector
from ai.identify import LOW, NAMED, UNKNOWN, CropResult, Identifier, Observation, TrackIdentity, crop_quality, \
    decide_crop
from ai.taxonomy import load_taxonomy
from config import BASE_DIR, IdentifyConfig, ModelConfig

TAX = load_taxonomy()
E = TAX.by_name
CFG = IdentifyConfig(asynchronous=False)


def res(name, p, alt=None, alt_p=0.0, bg=0.0):
    return CropResult(E(name) if name else None, p, E(alt) if alt else None, alt_p, bg,
                      top_is_background=name is None)


def sharp_frame(h=540, w=960, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


# ------------------------------------------------------------------ single-crop decisions
@pytest.mark.parametrize("winner,loser,status", [
    ("plastic bottle", "mobile phone", NAMED),
    ("mobile phone", "plastic bottle", NAMED),
])
def test_bottle_vs_phone(winner, loser, status):
    ob = decide_crop(res(winner, 0.72, loser, 0.15), [], CFG)
    assert ob.status == status and ob.entry.name == winner


def test_can_vs_headphones_clear_and_ambiguous():
    assert decide_crop(res("headphones", 0.66, "aluminum can", 0.14), [], CFG).entry.name == "headphones"
    amb = decide_crop(res("aluminum can", 0.41, "headphones", 0.33), [], CFG)
    assert amb.status == UNKNOWN and "ambiguous" in amb.reason          # never forced to "can"


def test_paper_vs_book():
    assert decide_crop(res("paper sheet", 0.70, "book", 0.12), [], CFG).entry.name == "paper sheet"
    assert decide_crop(res("book", 0.62, "paper sheet", 0.20), [], CFG).entry.name == "book"
    assert decide_crop(res("paper sheet", 0.44, "book", 0.38), [], CFG).status == UNKNOWN


def test_wrapper_vs_background():
    assert decide_crop(res("plastic wrapper", 0.68, "paper sheet", 0.1), [], CFG).entry.name == "plastic wrapper"
    bg = decide_crop(res(None, 0.10, "plastic wrapper", 0.08, bg=0.75), [], CFG)
    assert bg.status == UNKNOWN and bg.entry is None


def test_low_confidence_is_unknown_not_nearest_label():
    ob = decide_crop(res("glass bottle", 0.25, "plastic bottle", 0.09), [], CFG)
    assert ob.status == UNKNOWN and ob.entry is None


def test_ambiguous_crop_returns_unknown():
    ob = decide_crop(res("plastic cup", 0.45, "paper cup", 0.40), [], CFG)
    assert ob.status == UNKNOWN


# ------------------------------------------------------------------ crop quality
def test_close_but_sharp_and_fully_visible_object_is_not_low_visibility():
    f = sharp_frame()
    assert crop_quality(f, (100, 40, 860, 500), CFG) == []        # covers ~70 % of the frame, still OK


def test_blurred_cut_off_and_tiny_crops_are_low_visibility():
    f = sharp_frame()
    flat = np.full((540, 960, 3), 128, np.uint8)
    assert "blurred" in crop_quality(flat, (300, 200, 420, 330), CFG)
    assert "cut off by the frame edge" in crop_quality(f, (0, 200, 120, 330), CFG)
    assert "too small" in crop_quality(f, (300, 200, 315, 214), CFG)
    assert decide_crop(res("plastic bottle", 0.9), ["blurred"], CFG).status == LOW


# ------------------------------------------------------------------ track fusion
def test_track_label_stabilises_on_repeated_clear_observations():
    ti = TrackIdentity(CFG)
    ti.add(1, decide_crop(res("plastic bottle", 0.80, "mobile phone", 0.1), [], CFG, 0.0))
    assert ti.decide(1, 0.1).status == UNKNOWN                   # one view is not enough
    ti.add(1, decide_crop(res("plastic bottle", 0.78, "mobile phone", 0.1), [], CFG, 0.6))
    ob = ti.decide(1, 0.7)
    assert ob.status == NAMED and ob.entry.name == "plastic bottle"


def test_track_recovers_from_an_early_wrong_label():
    ti = TrackIdentity(CFG)
    for t in (0.0, 0.6):                                          # early wrong views: "aluminum can"
        ti.add(1, decide_crop(res("aluminum can", 0.70, "mobile phone", 0.2), [], CFG, t))
    assert ti.decide(1, 0.7).entry.name == "aluminum can"
    for t in (1.2, 1.8, 2.4, 3.0, 3.6):                           # later clear views: phone
        ti.add(1, decide_crop(res("mobile phone", 0.80, "aluminum can", 0.1), [], CFG, t))
    ob = ti.decide(1, 3.7)
    assert ob.status == NAMED and ob.entry.name == "mobile phone"


def test_conflicting_recent_views_are_unknown():
    ti = TrackIdentity(CFG)
    for i, name in enumerate(["plastic bottle", "mobile phone", "plastic bottle", "mobile phone"]):
        ti.add(1, decide_crop(res(name, 0.7, "remote", 0.1), [], CFG, i * 0.6))
    assert ti.decide(1, 1.9).status == UNKNOWN


def test_hand_occlusion_keeps_a_recently_supported_label_then_lets_it_expire():
    ti = TrackIdentity(CFG)
    for t in (0.0, 0.6, 1.2):
        ti.add(1, decide_crop(res("plastic bottle", 0.8, "plastic cup", 0.1), [], CFG, t))
    for t in (1.8, 2.4):                                          # hand covers it: crop looks like a hand
        ti.add(1, decide_crop(res(None, 0.1, "plastic bottle", 0.1, bg=0.8), [], CFG, t))
    assert ti.decide(1, 2.5).entry.name == "plastic bottle"       # recent clear views still support it
    for t in (3.0, 3.6, 4.2, 4.8):
        ti.add(1, decide_crop(res(None, 0.1, "plastic bottle", 0.1, bg=0.8), [], CFG, t))
    assert ti.decide(1, 4.9).status == UNKNOWN                     # no clear view in the last 3 s


# ------------------------------------------------------------------ detector integration
class FakeClassifier:
    """Test double: returns the scripted CropResult for each crop in order."""

    def __init__(self, script):
        self.script = list(script)
        self.entries = TAX.enabled()
        self.device = "cpu"
        self.last_latency_ms = 1.0

    def classify(self, crops):
        return [self.script.pop(0) for _ in crops]


def _bare_detector():
    from ai.detector import _TrackLabels
    d = object.__new__(Detector)
    d.cfg, d.mode, d.taxonomy = ModelConfig(), "world", TAX
    d.thr = dict(d.cfg.thresholds["world"])
    d._labels, d._confirmed, d._refs, d._counters = _TrackLabels(), set(), {}, {}
    d.person_model = d.world_model = d.waste_model = None
    return d


def test_detector_raw_label_is_kept_but_classifier_decides_the_name():
    d = _bare_detector()
    d.identifier = Identifier(FakeClassifier([res("mobile phone", 0.8, "aluminum can", 0.1)] * 4),
                              IdentifyConfig(asynchronous=False, classify_every_s=0.0))
    f = sharp_frame()
    can = E("aluminum can")
    out = []
    for i in range(3):                                            # YOLO-World keeps saying "drink can"
        out = d._identify(f, [((300, 150, 420, 330), 0.45, can, 7, "drink can", "world")], f.shape[0] * f.shape[1],
                          t=i * 0.6)
    det = out[0]
    assert det.raw_label == "drink can" and det.classifier_label == "mobile phone"
    assert det.label == "mobile phone" and det.category == "item" and det.material == "NON_WASTE"
    assert det.ref.startswith("O-")


def test_unclassifiable_object_stays_unknown_object():
    d = _bare_detector()
    d.identifier = Identifier(FakeClassifier([res(None, 0.1, "plastic wrapper", 0.1, bg=0.7)] * 4),
                              IdentifyConfig(asynchronous=False, classify_every_s=0.0))
    f = sharp_frame()
    out = []
    for i in range(3):
        out = d._identify(f, [((300, 150, 420, 330), 0.3, E("plastic wrapper"), 8, "chips packet", "world")],
                          f.shape[0] * f.shape[1], t=i * 0.6)
    assert out[0].label == "unknown object" and out[0].category == "unknown" and out[0].waste_status == "UNCERTAIN"


def test_waste_status_is_separate_from_identity():
    bottle = Detection("waste", "plastic bottle", 0.7, (0, 0, 10, 10), 1, material="PLASTIC_WASTE")
    assert bottle.waste_status == "WASTE_TYPE"
    low = Detection("waste", "plastic bottle", 0.7, (0, 0, 10, 10), 1, material="PLASTIC_WASTE", visibility="LOW")
    assert low.label == "plastic bottle" and low.waste_status == "UNCERTAIN"    # certainty changes, not the name
    phone = Detection("item", "mobile phone", 0.7, (0, 0, 10, 10), 2, material="NON_WASTE")
    assert phone.waste_status == "NON_WASTE"


def test_fallback_without_classifier_uses_detector_labels_with_the_same_rules():
    d = _bare_detector()
    d.identifier = Identifier(None, IdentifyConfig())
    f = sharp_frame()
    out = []
    for i in range(3):
        out = d._identify(f, [((300, 150, 420, 330), 0.50, E("book"), 9, "book", "world")], f.shape[0] * f.shape[1],
                          t=i * 0.6)
    assert out[0].label == "book" and out[0].identity == NAMED


# ------------------------------------------------------------------ REAL model on real local crops
WEIGHTS = Path(IdentifyConfig().weights)
BOTTLE = BASE_DIR / "evidence" / "INC-20261125-213423-30552B" / "object.jpg"
PHONE_INC = BASE_DIR / "evidence" / "INC-20261126-011027-ED3434"


@pytest.fixture(scope="module")
def clip_clf():
    if not WEIGHTS.exists():
        pytest.skip("CLIP weights not present")
    from ai.identify import CropClassifier
    from config import MODELS_DIR
    return CropClassifier(TAX, IdentifyConfig(), MODELS_DIR / "cache")


@pytest.mark.skipif(not BOTTLE.exists(), reason="local webcam evidence not present")
def test_real_clip_names_the_real_hand_held_bottle(clip_clf):
    crop = cv2.imread(str(BOTTLE))[44:]                          # strip the caption bar (no text hints)
    ob = decide_crop(clip_clf.classify([crop])[0], [], IdentifyConfig())
    assert ob.status == NAMED and ob.entry.name == "plastic bottle"


@pytest.mark.skipif(not PHONE_INC.exists(), reason="local webcam evidence not present")
def test_real_clip_does_not_name_a_blank_wall(clip_clf):
    raw = cv2.imread(str(PHONE_INC / "frame_raw.jpg"))
    ob = decide_crop(clip_clf.classify([raw[20:120, 600:760]])[0], [], IdentifyConfig())
    assert ob.status == UNKNOWN
