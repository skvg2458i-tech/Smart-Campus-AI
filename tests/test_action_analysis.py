"""Unit tests for the temporal rule logic.

These feed hand-built *trajectories* into ActionAnalyzer to check the state
machine. They test the rules only - they are not presented as AI detections.
Real-footage checks are done with ``python cli.py video <staged.mp4>``.
"""
from ai.action_analysis import ActionAnalyzer, EventState
from ai.detector import Detection
from config import ActionConfig

H, W = 720, 1280
FPS = 15


def person(tid, x, y=150, w=160, h=420):
    return Detection("person", "person", 0.9, (x, y, x + w, y + h), tid)


def bottle(tid, cx, cy, s=40, conf=0.7):
    return Detection("waste", "plastic_bottle", conf, (cx - s / 4, cy - s / 2, cx + s / 4, cy + s / 2), tid)


def run(frames, cfg=None):
    a = ActionAnalyzer(cfg or ActionConfig())
    events = []
    for i, dets in enumerate(frames):
        events += a.update(dets, i / FPS, (H, W, 3))
    return events


def test_carry_then_drop_is_suspected_littering():
    frames = []
    px = 100
    for i in range(30):                       # 2 s walking while holding the bottle at hand height
        px += 8
        frames.append([person(1, px), bottle(7, px + 150, 380)])
    by = 380
    for i in range(8):                        # bottle falls while person keeps walking
        px += 8; by += 35
        frames.append([person(1, px), bottle(7, px - 8 * i + 150, by)])
    bx, by = frames[-1][1].center
    for i in range(30):                       # person walks away, bottle rests on the floor
        px += 12
        frames.append([person(1, px), bottle(7, bx, by)])
    ev = run(frames)
    assert len(ev) == 1
    e = ev[0]
    assert e.state == EventState.SUSPECTED_LITTERING
    assert e.person_track_id == 1
    assert 0 < e.association_conf <= 1
    assert any("descended" in r for r in e.reasons)


def test_walking_past_existing_bottle_is_normal():
    frames = []
    for i in range(20):                       # bottle already lying on the floor, nobody near
        frames.append([bottle(3, 700, 640)])
    for i in range(60):                       # person walks right past / over it
        frames.append([person(2, 300 + 12 * i, y=250), bottle(3, 700, 640)])
    assert run(frames) == []


def test_drop_then_object_lost_is_uncertain():
    frames = []
    px = 100
    for i in range(30):
        px += 8
        frames.append([person(1, px), bottle(9, px + 150, 380)])
    by = 380
    for i in range(5):
        px += 8; by += 40
        frames.append([person(1, px), bottle(9, px + 150, by)])
    for i in range(45):                       # bottle leaves the frame (e.g. falls below the webcam view)
        px += 8
        frames.append([person(1, px)])
    ev = run(frames)
    assert [e.state for e in ev] == [EventState.UNCERTAIN]
    assert any("lost" in r for r in ev[0].reasons)


def test_placed_on_table_above_ground_zone_is_uncertain():
    frames = []
    px = 100
    for i in range(30):
        px += 8
        frames.append([person(1, px), bottle(4, px + 150, 300)])
    for i in range(30):                       # bottle stays at table height, person walks away
        px += 15
        frames.append([person(1, px), bottle(4, 100 + 30 * 8 + 150, 300)])
    ev = run(frames)
    assert [e.state for e in ev] == [EventState.UNCERTAIN]
    assert any("ABOVE the ground zone" in r for r in ev[0].reasons)


def test_crowded_drop_is_uncertain_with_lower_association():
    frames = []
    px = 100
    for i in range(30):
        px += 8
        frames.append([person(1, px), person(2, px + 200), bottle(5, px + 150, 380)])
    by = 380
    for i in range(8):
        by += 35
        frames.append([person(1, px), person(2, px + 200), bottle(5, px + 150, by)])
    for i in range(30):
        frames.append([person(1, px), person(2, px + 200), bottle(5, px + 150, by)])
    ev = run(frames)
    assert len(ev) == 1
    assert ev[0].state == EventState.UNCERTAIN
    assert ev[0].association_conf <= 0.5


def test_proximity_alone_never_creates_association():
    # person stands still next to a still bottle for a long time -> no carry, no event
    frames = [[person(1, 400), bottle(6, 560, 420)] for _ in range(90)]
    a = ActionAnalyzer()
    for i, f in enumerate(frames):
        assert a.update(f, i / FPS, (H, W, 3)) == []
    assert a.objects[6].carried is False


def test_pick_up_is_recognised_and_is_not_littering():
    # bottle lies still at the person's feet (inside their box), then moves up and away WITH them
    frames = [[person(1, 560), bottle(8, 700, 600)] for _ in range(25)]
    for i in range(1, 30):
        frames.append([person(1, 560 + 8 * i), bottle(8, 700 + 8 * i, max(380, 600 - 12 * i))])
    a = ActionAnalyzer()
    events = []
    for i, f in enumerate(frames):
        events += a.update(f, i / FPS, (H, W, 3))
    assert events == []
    acts = [e["value"] for e in a.log if e["kind"] == "activity"]
    assert acts[0] == "STATIONARY" and "PICKED_UP" in acts
    assert a.objects[8].carried and a.objects[8].picked_up


def test_drop_and_walk_away_is_flagged():
    frames, px = [], 100
    for _ in range(30):
        px += 8
        frames.append([person(1, px), bottle(7, px + 150, 380)])
    by = 380
    for i in range(8):
        px += 8; by += 35
        frames.append([person(1, px), bottle(7, px - 8 * i + 150, by)])
    bx, by = frames[-1][1].center
    for _ in range(10):
        px += 30
        frames.append([person(1, px), bottle(7, bx, by)])
    for _ in range(20):                                   # person has left the view
        frames.append([bottle(7, bx, by)])
    ev = run(frames)
    assert len(ev) == 1 and ev[0].walked_away
    assert ev[0].state == EventState.SUSPECTED_LITTERING


def test_display_ids_are_used_in_reasons():
    from dataclasses import replace
    frames = []
    px = 100
    for _ in range(30):
        px += 8
        frames.append([person(1, px), bottle(7, px + 150, 380)])
    by = 380
    for i in range(8):
        px += 8; by += 35
        frames.append([person(1, px), bottle(7, px - 8 * i + 150, by)])
    bx, by = frames[-1][1].center
    for _ in range(30):
        px += 12
        frames.append([person(1, px), bottle(7, bx, by)])
    refs = {"person": "P-001", "waste": "W-001"}
    frames = [[replace(d, ref=refs[d.category]) for d in f] for f in frames]
    ev = run(frames)
    assert ev and ev[0].person_ref == "P-001" and ev[0].object_ref == "W-001"
    assert any("P-001" in r for r in ev[0].reasons)



# ----------------------------------------------------------------- observation period, bins, unknown person
def _drop_frames(px0=100):
    """carry W (track 7) with P (track 1), drop it, person steps aside but stays in view."""
    frames, px = [], px0
    for _ in range(30):
        px += 8
        frames.append([person(1, px), bottle(7, px + 150, 380)])
    by = 380
    for i in range(8):
        px += 8; by += 35
        frames.append([person(1, px), bottle(7, px - 8 * i + 150, by)])
    bx, by = frames[-1][1].center
    for _ in range(30):
        frames.append([person(1, px + 200), bottle(7, bx, by)])
    return frames, px + 200, bx, by


def _run_all(frames, cfg):
    a = ActionAnalyzer(cfg)
    ev = []
    for i, f in enumerate(frames):
        ev += a.update(f, i / FPS, (H, W, 3))
    return ev


def test_self_correction_is_detected():
    cfg = ActionConfig(observe_seconds=30)
    frames, px, bx, by = _drop_frames()
    for i in range(1, 20):                                       # same person walks back and lifts it
        frames.append([person(1, int(bx) - 150), bottle(7, bx, by - 12 * i)])
    ev = _run_all(frames, cfg)
    assert [e.state for e in ev] == [EventState.SUSPECTED_LITTERING, EventState.RESOLUTION]
    assert ev[1].resolution == "SELF_CORRECTED"


def test_cleanup_by_another_person():
    cfg = ActionConfig(observe_seconds=30)
    frames, px, bx, by = _drop_frames()
    for i in range(1, 20):                                       # a different person lifts it
        frames.append([person(1, px + 100), person(2, int(bx) - 150), bottle(7, bx, by - 12 * i)])
    ev = _run_all(frames, cfg)
    assert ev[-1].state == EventState.RESOLUTION and ev[-1].resolution == "CLEANED_BY_OTHER"
    assert ev[-1].person_track_id == 2


def test_unresolved_after_observation_period():
    cfg = ActionConfig(observe_seconds=3)
    frames, px, bx, by = _drop_frames()
    frames += [[person(1, px + 100), bottle(7, bx, by)] for _ in range(60)]   # 4 more seconds, nobody touches it
    ev = _run_all(frames, cfg)
    assert [e.state for e in ev][-1] == EventState.RESOLUTION and ev[-1].resolution == "UNRESOLVED"


def test_carried_into_dustbin_is_disposal_not_littering():
    def binbox():
        return Detection("bin", "dustbin", 0.6, (900, 450, 1040, 700), 50, ref="B-001")
    frames, px = [], 600
    for _ in range(30):                                          # carry towards the bin
        px += 8
        frames.append([person(1, px), bottle(7, px + 150, 380), binbox()])
    for i in range(1, 8):                                        # lower it into the bin
        frames.append([person(1, px), bottle(7, 970, 380 + 25 * i), binbox()])
    for _ in range(50):                                          # gone (inside the bin)
        frames.append([person(1, px - 100), binbox()])
    ev = _run_all(frames, ActionConfig())
    assert [e.state for e in ev] == [EventState.DISPOSED_IN_BIN]


def test_object_appearing_on_ground_without_carrier_is_unknown_person():
    cfg = ActionConfig(warmup_s=1.0)
    frames = [[person(1, 300)] for _ in range(30)]               # 2 s: person in view, no bottle
    frames += [[person(1, 300 + 20 * i)] for i in range(10)]     # person walks off
    frames += [[bottle(9, 900, 640)] for _ in range(60)]         # bottle now lies on the floor
    ev = _run_all(frames, cfg)
    assert len(ev) == 1 and ev[0].state == EventState.UNCERTAIN
    assert ev[0].person_track_id is None and any("person unknown" in r for r in ev[0].reasons)


def test_reacquired_object_at_same_spot_is_not_new():
    cfg = ActionConfig(warmup_s=0.5, track_forget_s=1.0)
    frames = [[bottle(3, 900, 640)] for _ in range(30)]
    frames += [[] for _ in range(30)]                            # tracking lost for 2 s
    frames += [[bottle(4, 902, 641)] for _ in range(60)]         # same bottle, new tracker ID
    assert _run_all(frames, cfg) == []



def test_object_held_in_hand_is_not_an_unknown_person_drop():
    """Regression for a real webcam false positive: a phone held in the hand (labelled 'aluminum can'
    by YOLO-World) sat still inside the person's box in the lower half of the frame and was
    reported as 'appeared on the ground - person unknown'."""
    cfg = ActionConfig(warmup_s=1.0)
    frames = [[person(1, 300)] for _ in range(30)]
    frames += [[person(1, 300), bottle(9, 380, 600)] for _ in range(90)]   # still, inside P's box, 6 s
    assert _run_all(frames, cfg) == []


def test_unknown_dropper_pickup_is_neutral():
    cfg = ActionConfig(warmup_s=1.0)
    frames = [[person(1, 300)] for _ in range(30)]
    frames += [[person(1, 300 + 30 * i)] for i in range(10)]               # person leaves the area
    frames += [[bottle(9, 200, 640)] for _ in range(60)]                   # bottle lies there, away from people
    frames += [[person(2, 40), bottle(9, 200, 640 - 12 * i)] for i in range(1, 20)]   # someone lifts it
    ev = _run_all(frames, cfg)
    assert [e.state for e in ev] == [EventState.UNCERTAIN, EventState.RESOLUTION]
    assert ev[1].resolution == "PICKED_UP"
