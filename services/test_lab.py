"""AI Test Lab: score staged webcam scenarios from what the pipeline really observed.

The operator performs a scenario in front of the webcam while a recording
window is open. ``evaluate`` reads only the pipeline's own logs for that window
(per-frame detections, object activity/state changes, raised events) and
applies the expected-outcome rule below. Nothing is simulated.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime

SCENARIOS = {
    "1": {
        "title": "Person enters the camera view",
        "how": "Start with nobody in view, then walk into the frame and stand there.",
        "expected": "A person is detected and tracked (P-xxx). No littering event.",
    },
    "2": {
        "title": "Person walks past a bottle",
        "how": "Put a bottle on the floor/desk in view first. Walk past it without touching it.",
        "expected": "Bottle (W-xxx) and person detected; bottle never CARRIED; no littering event.",
    },
    "3": {
        "title": "Person picks up a bottle",
        "how": "Bottle lies still in view for 2 s. Pick it up and hold/move it for 2 s.",
        "expected": "Bottle goes STATIONARY -> PICKED_UP/CARRIED by a person. No littering event.",
    },
    "4": {
        "title": "Person drops a bottle",
        "how": "Carry the bottle across the view for ~2 s, then drop it in the lower part of the frame.",
        "expected": "POSSIBLE_DROP, then a SUSPECTED_LITTERING or UNCERTAIN event (incident awaiting review).",
    },
    "5": {
        "title": "Person drops a bottle and walks away",
        "how": "Carry the bottle ~2 s, drop it in the lower part of the frame, walk out of view.",
        "expected": "SUSPECTED_LITTERING or UNCERTAIN event whose reasons say the person walked away.",
    },
    "6": {
        "title": "Bottle stationary, nobody nearby",
        "how": "Leave a bottle in view and step completely out of the frame.",
        "expected": "Bottle detected and STATIONARY; no person; no littering event.",
    },
}


def observe(pipeline, t0: float, t1: float) -> dict:
    frames = [f for f in list(pipeline.frame_log) if t0 <= f[0] <= t1]
    logs = [e for e in list(pipeline.analyzer.log) if t0 <= e["t"] <= t1]
    events = [e for e in list(pipeline.events) if t0 <= e["t"] <= t1]
    persons, waste, items = Counter(), Counter(), Counter()
    for _, p, w, i in frames:
        persons.update(p); waste.update(w); items.update(i)
    n = len(frames)
    acts = [e for e in logs if e["kind"] == "activity"]
    states = [e for e in logs if e["kind"] in ("state", "event")]
    return {
        "frames": n,
        "frames_with_person": sum(1 for f in frames if f[1]),
        "frames_with_waste": sum(1 for f in frames if f[2]),
        "person_ids": sorted(persons), "waste_ids": sorted(waste), "item_ids": sorted(items),
        "activities": [f"{e['object']}:{e['value']}" + (f" ({e['person']})" if e.get("person") else "") for e in acts],
        "activity_set": sorted({e["value"] for e in acts}),
        "state_set": sorted({e["value"] for e in states}),
        "events": [{"state": e["state"], "object": e.get("object_ref"), "person": e.get("person_ref"),
                    "walked_away": e.get("walked_away"), "conf": e.get("confidence")} for e in events],
        "incidents": [i for i in pipeline.incident_ids],
    }


def judge(scenario: str, o: dict) -> tuple[str, str]:
    if o["frames"] < 5:
        return "FAIL", "camera produced fewer than 5 frames in the window"
    has_person = o["frames_with_person"] >= max(3, 0.2 * o["frames"])
    has_waste = o["frames_with_waste"] >= max(3, 0.2 * o["frames"])
    acts, states = set(o["activity_set"]), set(o["state_set"])
    ev_states = {e["state"] for e in o["events"]}
    littering = bool(ev_states & {"SUSPECTED_LITTERING", "UNCERTAIN"})
    carried = bool(acts & {"CARRIED", "PICKED_UP"})
    if scenario == "1":
        if not has_person:
            return "FAIL", "no person detected in enough frames"
        return ("FAIL", "a littering event was raised") if littering else \
            ("PASS", f"person tracked as {', '.join(o['person_ids'])}; no event")
    if scenario == "2":
        if not (has_person and has_waste):
            return "FAIL", f"person detected: {has_person}, bottle detected: {has_waste}"
        if carried:
            return "FAIL", "bottle was marked CARRIED although nobody picked it up"
        return ("FAIL", "a littering event was raised") if littering else ("PASS", "walk-past ignored")
    if scenario == "3":
        if not has_waste:
            return "FAIL", "bottle not detected in enough frames"
        if not carried:
            return "FAIL", "bottle never reached PICKED_UP / CARRIED"
        return ("FAIL", "a littering event was raised") if littering else \
            ("PASS", "pick-up recognised" + (" (PICKED_UP)" if "PICKED_UP" in acts else " (CARRIED)"))
    if scenario == "4":
        if not carried:
            return "FAIL", "bottle was never recognised as carried, so a drop cannot be analysed"
        if littering:
            return "PASS", f"event(s): {', '.join(sorted(ev_states))}"
        if "POSSIBLE_DROP" in states:
            return "FAIL", "POSSIBLE_DROP seen but not resolved within the window (record longer)"
        return "FAIL", "no drop detected"
    if scenario == "5":
        if not littering:
            return "FAIL", "no littering event raised" + (" (POSSIBLE_DROP only)" if "POSSIBLE_DROP" in states else "")
        if any(e["walked_away"] for e in o["events"]):
            return "PASS", "drop detected and person walked away"
        return "FAIL", "drop detected but the person was not seen walking away"
    if scenario == "6":
        if not has_waste:
            return "FAIL", "bottle not detected in enough frames"
        if o["frames_with_person"] > 0.2 * o["frames"]:
            return "FAIL", "a person was in view for more than 20% of the window"
        if littering:
            return "FAIL", "a littering event was raised"
        return "PASS", "unattended bottle detected, no event"
    raise ValueError(scenario)


def run_result(scenario: str, pipeline, t0: float, t1: float, operator: str, notes: str = "") -> dict:
    o = observe(pipeline, t0, t1)
    verdict, reason = judge(scenario, o)
    return {
        "scenario": f"{scenario}. {SCENARIOS[scenario]['title']}",
        "started_at": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
        "ended_at": datetime.fromtimestamp(t1).isoformat(timespec="seconds"),
        "expected": SCENARIOS[scenario]["expected"], "observed": o, "verdict": verdict, "reason": reason,
        "operator": operator, "notes": notes,
    }
