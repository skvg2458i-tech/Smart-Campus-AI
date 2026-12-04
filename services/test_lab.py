"""AI Test Lab: score the 10 acceptance tests from what the pipeline really observed.

The operator performs a test in front of the webcam while a recording window is open.
``observe`` reads only the pipeline's own logs for that window (per-frame detections with
visibility and box size, object state transitions, raised events, incidents) and ``judge``
applies the expected outcome. Nothing is simulated.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime

INCIDENT_EVENTS = {"SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"}

SCENARIOS = {
    "1": {"title": "Hold a plastic bottle still for 10 s",
          "how": "Hold the bottle in front of the camera, hand visible, for 10 seconds. Do not drop it.",
          "expected": "Bottle detected, OBJECT_HELD, zero incidents."},
    "2": {"title": "Bring the bottle very close to the camera",
          "how": "Slowly move the bottle towards the lens until it fills a large part of the frame, then back.",
          "expected": "Bottle named as waste-type or shown LOW VISIBILITY/unknown - never a NON-WASTE name; "
                      "zero incidents."},
    "3": {"title": "Walk while holding a bottle",
          "how": "Hold the bottle (hand visible) and move/walk across the view for a few seconds.",
          "expected": "OBJECT_CARRIED, zero incidents."},
    "4": {"title": "Drop the bottle onto the floor",
          "how": "Hold it ~1 s, then let go so it falls into the ground zone and stays there. Keep your hand up.",
          "expected": "OBJECT_RELEASED, OBJECT_FALLING, OBJECT_ON_GROUND and exactly ONE incident."},
    "5": {"title": "Pick the bottle up",
          "how": "With a bottle lying in the ground zone, pick it up with your hand and lift it.",
          "expected": "OBJECT_PICKED_UP or SELF_CORRECTED."},
    "6": {"title": "Put the bottle into a dustbin",
          "how": "Have a dustbin in view (shown as DUSTBIN B-xxx). Carry the bottle to it and drop it in.",
          "expected": "DISPOSED_IN_DUSTBIN, zero incidents."},
    "7": {"title": "Hold a paper sheet",
          "how": "Hold a sheet of paper in view for ~10 s. Do not drop it.",
          "expected": "Paper detected, zero incidents."},
    "8": {"title": "Drop the paper sheet onto the ground",
          "how": "Hold the paper ~1 s, let it fall into the ground zone and leave it there.",
          "expected": "A possible-littering event (SUSPECTED or UNCERTAIN) if the drop is visible."},
    "9": {"title": "Move an object close to the camera without dropping it",
          "how": "Move any object towards and away from the lens a few times. Keep holding it.",
          "expected": "Zero incidents."},
    "10": {"title": "Show an object partially outside the frame",
           "how": "Hold an object so part of it is outside the camera view (at an edge) for a few seconds.",
           "expected": "The object is marked LOW VISIBILITY or UNKNOWN."},
}


def observe(pipeline, t0: float, t1: float) -> dict:
    frames = [f for f in list(pipeline.object_log) if t0 <= f[0] <= t1]
    logs = [e for e in list(pipeline.analyzer.log) if t0 <= e["t"] <= t1]
    events = [e for e in list(pipeline.events) if t0 <= e["t"] <= t1]
    labels, low_vis, large = Counter(), 0, Counter()
    persons = 0
    for _, dets in frames:
        seen = set()
        for row in dets:
            ref, label, material, conf = row[:4]
            vis = row[4] if len(row) > 4 else "OK"
            area = row[5] if len(row) > 5 else 0.0
            if label == "person":
                persons += 1
                continue
            seen.add((label, material))
            if vis == "LOW":
                low_vis += 1
            if area >= 0.15:
                large[(label, material)] += 1
        labels.update(seen)
    return {
        "frames": len(frames), "frames_with_person": persons,
        "labels": {f"{lbl} [{mat}]": c for (lbl, mat), c in labels.most_common(12)},
        "large_object_labels": {f"{lbl} [{mat}]": c for (lbl, mat), c in large.most_common(8)},
        "low_visibility_detections": low_vis,
        "states": sorted({e["value"] for e in logs if e["kind"] == "state"}),
        "activities": sorted({e["value"] for e in logs if e["kind"] == "activity"}),
        "resolutions": [e["value"] for e in logs if e["kind"] == "resolution"],
        "events": [{"state": e["state"], "object": e.get("object_ref"), "label": e.get("object_label"),
                    "person": e.get("person_ref"), "resolution": e.get("resolution")} for e in events],
        "incidents_total_session": list(pipeline.incident_ids),
    }


def _has(o, label_part: str, materials=None) -> int:
    return sum(c for k, c in o["labels"].items() if label_part in k and (materials is None or
                                                                       any(m in k for m in materials)))


def judge(scenario: str, o: dict) -> tuple[str, str]:
    if o["frames"] < 5:
        return "FAIL", "camera produced fewer than 5 analysed frames"
    need = max(3, 0.2 * o["frames"])
    incidents = [e for e in o["events"] if e["state"] in INCIDENT_EVENTS]
    states, acts = set(o["states"]), set(o["activities"])
    res = set(o["resolutions"]) | {e["resolution"] for e in o["events"] if e["resolution"]}
    no_inc = (lambda ok_msg: ("PASS", ok_msg) if not incidents else
              ("FAIL", f"{len(incidents)} incident event(s) raised: {[e['state'] for e in incidents]}"))
    if scenario == "1":
        if _has(o, "plastic bottle") < need:
            return "FAIL", f"bottle detected in only {_has(o, 'plastic bottle')} frames; seen: {o['labels']}"
        if "OBJECT_HELD" not in states and "OBJECT_CARRIED" not in states:
            return "FAIL", "OBJECT_HELD never reached (hand not detected near the bottle?)"
        return no_inc("bottle detected and OBJECT_HELD, no incident")
    if scenario == "2":
        wrong = {k: c for k, c in o["large_object_labels"].items() if "[NON_WASTE]" in k and c >= 3}
        if wrong:
            return "FAIL", f"close-up object given a NON-WASTE name: {wrong}"
        ok = _has(o, "plastic bottle") + o["low_visibility_detections"] + _has(o, "unknown")
        if ok < need:
            return "FAIL", f"bottle neither detected nor flagged low-visibility; seen: {o['labels']}"
        return no_inc("never named non-waste; detected as bottle or flagged LOW VISIBILITY/unknown")
    if scenario == "3":
        if "OBJECT_CARRIED" not in states:
            return "FAIL", f"OBJECT_CARRIED not reached (states seen: {sorted(states)})"
        return no_inc("OBJECT_CARRIED, no incident")
    if scenario in ("4", "8"):
        want = "plastic bottle" if scenario == "4" else "paper"
        if len(incidents) != 1:
            return "FAIL", f"expected exactly 1 incident event, got {len(incidents)}; states: {sorted(states)}"
        if scenario == "4":
            missing = {"OBJECT_RELEASED", "OBJECT_FALLING", "OBJECT_ON_GROUND"} - states
            if missing:
                return "FAIL", f"incident raised but evidence chain incomplete, missing {sorted(missing)}"
        if want not in (incidents[0]["label"] or ""):
            return "FAIL", f"incident was for '{incidents[0]['label']}', not {want}"
        return "PASS", f"{incidents[0]['state']} for {incidents[0]['label']} ({incidents[0]['object']})"
    if scenario == "5":
        if "OBJECT_PICKED_UP" in acts or res & {"SELF_CORRECTED", "OBJECT_PICKED_UP", "CLEANED_BY_OTHER_PERSON"}:
            return "PASS", f"pick-up recognised ({sorted((acts | res) & {'OBJECT_PICKED_UP', 'SELF_CORRECTED', 'CLEANED_BY_OTHER_PERSON'})})"
        return "FAIL", f"no pick-up recognised (states {sorted(states)})"
    if scenario == "6":
        if any(e["state"] == "DISPOSED_IN_DUSTBIN" or e["resolution"] == "DISPOSED_IN_DUSTBIN" for e in o["events"]):
            return no_inc("DISPOSED_IN_DUSTBIN")
        return "FAIL", "no disposal recognised" + ("" if _has(o, "dustbin") else " (no dustbin detected in view)")
    if scenario == "7":
        if _has(o, "paper") < need:
            return "FAIL", f"paper detected in only {_has(o, 'paper')} frames; seen: {o['labels']}"
        return no_inc("paper detected, no incident")
    if scenario == "9":
        return no_inc("no incident while moving the object close to the camera")
    if scenario == "10":
        if o["low_visibility_detections"] >= 3 or _has(o, "unknown") >= 3:
            return "PASS", f"LOW VISIBILITY in {o['low_visibility_detections']} detections"
        return "FAIL", "object never marked LOW VISIBILITY / UNKNOWN"
    raise ValueError(scenario)


def run_result(scenario: str, pipeline, t0: float, t1: float, operator: str, notes: str = "") -> dict:
    o = observe(pipeline, t0, t1)
    verdict, reason = judge(scenario, o)
    return {
        "scenario": f"T{scenario}. {SCENARIOS[scenario]['title']}",
        "started_at": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
        "ended_at": datetime.fromtimestamp(t1).isoformat(timespec="seconds"),
        "expected": SCENARIOS[scenario]["expected"], "observed": o, "verdict": verdict, "reason": reason,
        "operator": operator, "notes": notes,
    }
