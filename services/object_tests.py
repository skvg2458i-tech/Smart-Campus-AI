"""Object-detection checklist: test real objects in front of the webcam and report the results.

For each checklist item the operator holds / places the real object in view and records a
short window. The verdict is computed ONLY from the detections the running model produced
in that window (pipeline.object_log):

  PASS        an expected label was produced in >= 25% of the frames (and >= 3 frames)
  FAIL        it was not (the labels that WERE produced are stored, e.g. "seen as: paper sheet")
  UNSUPPORTED the active model has no class/prompt for the item (e.g. cardboard in COCO mode)

The "unknown unfamiliar object" item passes when the object is shown as UNKNOWN OBJECT and is
not given a waste name in >= 25% of frames.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime

from ai.taxonomy import DISPLAY, WASTE_CATEGORIES
from config import BASE_DIR

CHECKLIST: list[tuple[str, list[str]]] = [
    ("Plastic bottle", ["plastic bottle"]),
    ("Plastic wrapper", ["plastic wrapper"]),
    ("Paper sheet", ["paper sheet"]),
    ("Newspaper", ["newspaper"]),
    ("Cardboard", ["cardboard"]),
    ("Banana peel", ["banana peel"]),
    ("Aluminum can", ["aluminum can", "tin can"]),
    ("Glass bottle", ["glass bottle"]),
    ("Disposable cup", ["plastic cup", "paper cup"]),
    ("Food packaging", ["food packaging", "plastic container", "paper packaging"]),
    ("Shoes", ["shoe"]),
    ("Backpack", ["backpack"]),
    ("Book", ["book"]),
    ("Mobile phone", ["mobile phone"]),
    ("Chair", ["chair"]),
    ("Unknown unfamiliar object", ["unknown object"]),
]
UNKNOWN_ITEM = "Unknown unfamiliar object"
MIN_SHARE = 0.25


def expected_for(item: str) -> list[str]:
    return dict(CHECKLIST)[item]


def is_supported(item: str, detector) -> bool:
    if item == UNKNOWN_ITEM:
        return detector.mode == "world" and detector.cfg.unknown_enabled
    return any(detector.supports(name) for name in expected_for(item))


def evaluate(item: str, pipeline, detector, t0: float, t1: float, operator: str = "", notes: str = "") -> dict:
    frames = [f for f in list(pipeline.object_log) if t0 <= f[0] <= t1]
    n = len(frames)
    expected = expected_for(item)
    label_frames, material_of, best = Counter(), {}, {}
    for _, dets in frames:
        seen = set()
        for row in dets:
            label, material, conf = row[1], row[2], row[3]
            if label == "person":
                continue
            seen.add(label)
            material_of[label] = material
            best[label] = max(best.get(label, 0.0), conf)
        label_frames.update(seen)
    hits = sum(1 for _, dets in frames if any(row[1] in expected for row in dets))
    run = {
        "item": item, "expected": ", ".join(expected), "mode": detector.mode, "model": detector.model_name,
        "started_at": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
        "ended_at": datetime.fromtimestamp(t1).isoformat(timespec="seconds"),
        "frames": n, "hit_frames": hits,
        "best_conf": max((best.get(e, 0.0) for e in expected), default=0.0) or None,
        "observed": {lbl: {"frames": c, "category": DISPLAY.get(material_of[lbl], material_of[lbl]),
                           "best_conf": round(best[lbl], 3)} for lbl, c in label_frames.most_common()},
        "operator": operator, "notes": notes,
    }
    need = max(3, MIN_SHARE * n)
    if not is_supported(item, detector):
        run["verdict"], run["reason"] = "UNSUPPORTED", f"'{run['expected']}' is not in the {detector.mode} model's vocabulary"
    elif n < 5:
        run["verdict"], run["reason"] = "FAIL", "camera produced fewer than 5 analysed frames"
    elif item == UNKNOWN_ITEM:
        wrong = [lbl for lbl, c in label_frames.items()
                 if material_of.get(lbl) in WASTE_CATEGORIES and c >= need]
        if hits >= need and not wrong:
            run["verdict"], run["reason"] = "PASS", f"shown as UNKNOWN OBJECT in {hits}/{n} frames, no waste name"
        elif wrong:
            run["verdict"], run["reason"] = "FAIL", f"given a waste name: {', '.join(wrong)}"
        else:
            run["verdict"], run["reason"] = "FAIL", f"UNKNOWN OBJECT only in {hits}/{n} frames"
    elif hits >= need:
        run["verdict"], run["reason"] = "PASS", f"detected in {hits}/{n} frames (best {run['best_conf']:.2f})"
    else:
        others = [f"{lbl} ({c})" for lbl, c in label_frames.most_common(3) if lbl not in expected]
        run["verdict"] = "FAIL"
        run["reason"] = f"expected label in {hits}/{n} frames" + (f"; seen instead: {', '.join(others)}" if others else
                                                                    "; nothing else detected")
    return run


def unsupported_run(item: str, detector, operator: str = "") -> dict:
    now = datetime.now().isoformat(timespec="seconds")
    return {"item": item, "expected": ", ".join(expected_for(item)), "mode": detector.mode,
            "model": detector.model_name, "started_at": now, "ended_at": now, "frames": 0, "hit_frames": 0,
            "best_conf": None, "observed": {}, "verdict": "UNSUPPORTED",
            "reason": f"not in the {detector.mode} model's vocabulary", "operator": operator, "notes": ""}


def build_report(tests: list[dict], perf: dict | None = None) -> tuple[str, dict]:
    """Markdown + JSON report: latest result per (item, mode); untested items listed as NOT TESTED."""
    latest: dict[tuple[str, str], dict] = {}
    for t in sorted(tests, key=lambda r: r["id"]):
        latest[(t["item"], t["mode"])] = t
    modes = sorted({m for _, m in latest}) or ["world"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# Real webcam object-detection test report", "",
             f"Generated {now}. Every PASS below is a real detection recorded through the laptop webcam in the "
             "AI Test Lab; nothing is simulated. NOT TESTED = no recorded run yet.", ""]
    if perf:
        lines += ["## Performance (measured on this laptop)", "", "| Mode | Model | Device | Input | Mean latency | FPS |",
                  "|---|---|---|---|---|---|"]
        for m, p in perf.items():
            lines.append(f"| {m} | {p.get('model', '-')} | {p.get('device', '-')} | {p.get('imgsz', '-')} | "
                         f"{p.get('latency_ms', '-')} ms | {p.get('fps', '-')} |")
        lines.append("")
    summary = {}
    for mode in modes:
        lines += [f"## Mode: {mode}", "", "| # | Object | Expected label | Result | Frames | Best conf | Detail |",
                  "|---|---|---|---|---|---|---|"]
        counts = Counter()
        for i, (item, exp) in enumerate(CHECKLIST, 1):
            r = latest.get((item, mode))
            verdict = r["verdict"] if r else "NOT TESTED"
            counts[verdict] += 1
            frames = f"{r['hit_frames']}/{r['frames']}" if r and r["frames"] else "-"
            conf = f"{r['best_conf']:.2f}" if r and r.get("best_conf") else "-"
            detail = (r.get("reason") or "").replace("|", "/") if r else ""
            lines.append(f"| {i} | {item} | {', '.join(exp)} | **{verdict}** | {frames} | {conf} | {detail} |")
        summary[mode] = dict(counts)
        lines += ["", "Summary: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())), ""]
    data = {"generated": now, "performance": perf or {}, "summary": summary,
            "results": [dict(r, observed=json.loads(r["observed"]) if isinstance(r["observed"], str) else r["observed"])
                        for r in latest.values()]}
    return "\n".join(lines), data


def save_report(md: str, data: dict) -> tuple[str, str]:
    out = BASE_DIR / "reports"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path, js_path = out / f"detection_test_report_{stamp}.md", out / f"detection_test_report_{stamp}.json"
    md_path.write_text(md, encoding="utf-8")
    js_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return str(md_path), str(js_path)
