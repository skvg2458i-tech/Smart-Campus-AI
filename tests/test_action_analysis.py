"""Action recognition state machine (ai/action_analysis.py).

Hand-written trajectories (person boxes, object boxes, MediaPipe-style hand points) test the
RULES only; they are not AI detections. Real behaviour is checked in the AI Test Lab.
Frame 1280x720, 15 FPS, default ground zone = bottom 45 % of the frame (y >= 396).
"""
from ai.action_analysis import ActionAnalyzer, EventState as S
from ai.detector import Detection
from ai.hands import Hand
from config import ActionConfig

H, W, FPS = 720, 1280, 15


def person(tid, x, y=100, w=260, h=600, ref=None):
    return Detection("person", "person", 0.9, (x, y, x + w, y + h), tid, ref=ref or f"P-{tid:03d}")


def obj(tid, cx, by, label="plastic bottle", cat="waste", material="PLASTIC_WASTE", size=40, ref=None):
    """object box by centre-x and BOTTOM y"""
    return Detection(cat, label, 0.6, (cx - size / 4, by - size, cx + size / 4, by), tid, ref=ref or f"W-{tid:03d}",
                     material=material)


def hand(x, y, size=60):
    return Hand(x, y, (x - size / 2, y - size / 2, x + size / 2, y + size / 2), 0.9)


def run(frames, cfg=None):
    """frames: list of (detections, hands-or-None)"""
    a = ActionAnalyzer(cfg or ActionConfig())
    ev = []
    for i, (dets, hands) in enumerate(frames):
        ev += a.update(dets, i / FPS, (H, W, 3), hands)
    return a, ev


def states(a, ref="W-001"):
    return [e["value"] for e in a.log if e["object"] == ref and e["kind"] == "state"]


def incidents(ev):
    return [e for e in ev if e.state in (S.SUSPECTED_LITTERING, S.UNCERTAIN, S.UNKNOWN_PERSON)]


def _held(n, px=400, ox=520, oy=340, dy=0.0, dx=0.0):
    out = []
    for i in range(n):
        x, y = ox + dx * i, oy + dy * i
        out.append(([person(1, px + dx * i), obj(1, x, y)], [hand(x, y - 20)]))
    return out


def _drop_sequence(px=400, ox=520, oy=340, land_y=650, hand_stays=True):
    """held 1.5 s, then the hand stays up while the object falls and settles"""
    frames = _held(22, px, ox, oy)
    y = oy
    while y < land_y:
        y = min(land_y, y + 45)
        frames.append(([person(1, px), obj(1, ox, y)], [hand(ox, oy - 20)] if hand_stays else []))
    for _ in range(20):
        frames.append(([person(1, px), obj(1, ox, land_y)], [hand(ox, oy - 20)] if hand_stays else []))
    return frames


# ---------------------------------------------------------------- TEST 1 / 2 / 9 analogues
def test_holding_still_is_held_and_never_an_incident():
    a, ev = run(_held(150))                                   # 10 s in the hand
    assert ev == [] and S.OBJECT_HELD.value in states(a)


def test_lowering_a_held_object_is_not_a_drop():
    """Regression: the old logic called 'object descended while person did not' a possible drop."""
    frames = _held(20) + _held(30, oy=340, dy=10)             # hand and object move down together
    a, ev = run(frames)
    assert ev == [] and S.OBJECT_RELEASED.value not in states(a)


def test_object_moved_close_to_camera_in_hand_is_not_an_incident():
    frames = []
    for i in range(60):                                       # object grows (closer) while in the hand
        size = 40 + 8 * i
        frames.append(([person(1, 300), obj(1, 600, 300 + size / 2, size=size)], [hand(600, 300)]))
    _, ev = run(frames)
    assert ev == []


def test_label_flip_while_held_does_not_look_like_a_lost_object():
    """Regression: a phone relabelled 'aluminum can' -> 'mobile phone' produced an incident."""
    frames = _held(20)
    for _ in range(40):
        frames.append(([person(1, 400), obj(1, 520, 340, label="mobile phone", cat="item", material="NON_WASTE",
                                            ref="O-001")], [hand(520, 320)]))
    _, ev = run(frames)
    assert ev == []


# ---------------------------------------------------------------- TEST 3
def test_walking_with_object_is_carried_no_incident():
    a, ev = run(_held(20) + _held(60, px=400, ox=520, dx=10))
    assert ev == [] and S.OBJECT_CARRIED.value in states(a)


# ---------------------------------------------------------------- TEST 4 / 8
def test_real_drop_creates_exactly_one_suspected_incident():
    a, ev = run(_drop_sequence())
    inc = incidents(ev)
    assert len(inc) == 1 and inc[0].state == S.SUSPECTED_LITTERING
    st = states(a)
    for needed in ("OBJECT_HELD", "OBJECT_RELEASED", "OBJECT_FALLING", "OBJECT_ON_GROUND", "AWAITING_ADMIN_REVIEW"):
        assert needed in st
    assert inc[0].person_track_id == 1 and inc[0].association == "HAND" and inc[0].t_release is not None


def test_paper_drop_follows_the_same_logic():
    frames = [([d if d.category == "person" else obj(1, *d.bottom_center, label="paper sheet",
                                                       material="PAPER_WASTE") for d in dets], hands)
              for dets, hands in _drop_sequence()]
    _, ev = run(frames)
    assert [e.state for e in incidents(ev)] == [S.SUSPECTED_LITTERING]


def test_one_drop_one_incident_even_if_object_stays_long():
    frames = _drop_sequence() + [([person(1, 400), obj(1, 520, 650)], [hand(520, 320)])] * 200
    _, ev = run(frames, ActionConfig(observe_seconds=30))
    assert len(incidents(ev)) == 1


def test_placing_on_a_table_above_the_ground_zone_is_not_littering():
    frames = _held(22)
    frames += [([person(1, 400), obj(1, 520, 380)], [hand(520, 360)])] * 5        # set down at y=380 (< 396)
    frames += [([person(1, 400), obj(1, 520, 380)], [hand(560 + 30 * i, 300)]) for i in range(30)]  # hand leaves
    a, ev = run(frames)
    assert incidents(ev) == [] and "PLACED_ON_SURFACE" in [e["value"] for e in a.log]


def test_drop_without_visible_hand_at_release_is_uncertain():
    frames = _held(22)
    y = 340
    while y < 650:
        y = min(650, y + 45)
        frames.append(([person(1, 400), obj(1, 520, y)], []))  # hand left view
    frames += [([person(1, 400), obj(1, 520, 650)], [])] * 20
    _, ev = run(frames)
    assert [e.state for e in incidents(ev)] == [S.UNCERTAIN]


def test_without_hand_tracking_no_suspected_littering():
    """hands=None (MediaPipe unavailable): association can never be confirmed."""
    frames = [(dets, None) for dets, _ in _drop_sequence()]
    _, ev = run(frames)
    assert all(e.state != S.SUSPECTED_LITTERING for e in ev)


def test_fall_with_nobody_in_view_is_unknown_person():
    frames = [([obj(1, 520, 200)], []) for _ in range(40)]     # object on a high shelf, nobody around
    y = 200
    while y < 650:
        y = min(650, y + 45)
        frames.append(([obj(1, 520, y)], []))
    frames += [([obj(1, 520, 650)], [])] * 20
    _, ev = run(frames)
    assert [e.state for e in incidents(ev)] == [S.UNKNOWN_PERSON]


def test_fall_out_of_view_is_uncertain_ground_not_seen():
    frames = _held(22)
    for y in (385, 430, 475, 520):
        frames.append(([person(1, 400), obj(1, 520, y)], [hand(520, 320)]))
    frames += [([person(1, 400)], [hand(520, 320)])] * 40      # object gone below the frame
    _, ev = run(frames)
    inc = incidents(ev)
    assert len(inc) == 1 and inc[0].state == S.UNCERTAIN
    assert any("ground contact NOT observed" in r for r in inc[0].reasons)


# ---------------------------------------------------------------- TEST 5
def test_self_correction_after_drop():
    frames = _drop_sequence()
    for i in range(1, 15):                                    # same person's hand lifts it
        frames.append(([person(1, 400), obj(1, 520, 650 - 15 * i)], [hand(520, 630 - 15 * i)]))
    _, ev = run(frames, ActionConfig(observe_seconds=30))
    assert [e.resolution for e in ev if e.state == S.RESOLUTION] == ["SELF_CORRECTED"]


def test_cleanup_by_another_person():
    frames = _drop_sequence()
    for i in range(1, 15):                                    # person 2 (right) lifts it; person 1 moved left
        frames.append(([person(1, 100), person(2, 450), obj(1, 520, 650 - 15 * i)], [hand(520, 630 - 15 * i)]))
    _, ev = run(frames, ActionConfig(observe_seconds=30))
    res = [e for e in ev if e.state == S.RESOLUTION]
    assert [e.resolution for e in res] == ["CLEANED_BY_OTHER_PERSON"] and res[0].person_track_id == 2


def test_pick_up_then_drop_again_is_a_second_incident():
    frames = _drop_sequence()
    for i in range(1, 15):                                    # picked back up to y = 342
        frames.append(([person(1, 400), obj(1, 520, 650 - 22 * i)], [hand(520, 630 - 22 * i)]))
    frames += _held(22, oy=342)
    y = 342
    while y < 650:
        y = min(650, y + 45)
        frames.append(([person(1, 400), obj(1, 520, y)], [hand(520, 322)]))
    frames += [([person(1, 400), obj(1, 520, 650)], [hand(520, 322)])] * 20
    _, ev = run(frames, ActionConfig(observe_seconds=60))
    assert len(incidents(ev)) == 2


# ---------------------------------------------------------------- TEST 6
def test_dustbin_disposal_is_not_littering():
    def binbox():
        return Detection("bin", "dustbin", 0.6, (480, 520, 620, 700), 50, ref="B-001", material="DUSTBIN")
    frames = [(dets + [binbox()], hands) for dets, hands in _drop_sequence(land_y=640)]
    _, ev = run(frames)
    assert incidents(ev) == [] and [e.state for e in ev] == [S.DISPOSED_IN_DUSTBIN]


def test_object_near_a_hand_but_never_held_is_not_an_incident():
    frames = [([person(1, 400), obj(1, 520, 650)], [hand(560, 600)]) for _ in range(3)]   # brief touch
    frames += [([person(1, 400), obj(1, 520, 650)], [hand(900, 300)]) for _ in range(60)]
    _, ev = run(frames)
    assert ev == []
