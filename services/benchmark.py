"""Measure real inference latency / FPS of each detector mode on live webcam frames."""
from __future__ import annotations

import json
import statistics
import time

from config import BASE_DIR, DETECTOR_MODES


def benchmark(seconds: float = 6.0, modes: list[str] | None = None, frames=None) -> dict:
    """Run each mode on webcam frames (or the given frames) and report latency/FPS.
    Missing weights are reported as an error for that mode, never faked."""
    from ai.detector import Detector, ModelUnavailable
    from camera.stream import Camera

    own_cam = frames is None
    cam = None
    if own_cam:
        cam = Camera()
        cam.open()
        t = time.time()
        while time.time() - t < 1.0:
            cam.read()
        frames = []
        t = time.time()
        while time.time() - t < 2.0:
            f = cam.read()
            if f is not None:
                frames.append(f)
        cam.release()
    out = {}
    for mode in modes or list(DETECTOR_MODES):
        try:
            d = Detector(mode=mode)
        except (ModelUnavailable, FileNotFoundError) as exc:
            out[mode] = {"error": str(exc)}
            continue
        d.detect(frames[0], track=False)            # warm-up
        lat, n_det, t0 = [], [], time.time()
        i = 0
        while time.time() - t0 < seconds:
            r = d.detect(frames[i % len(frames)], track=True)
            lat.append(r.inference_ms)
            n_det.append(len(r.detections))
            i += 1
        out[mode] = {"model": d.model_name, "device": d.describe()["device"], "imgsz": d.imgsz,
                     "latency_ms": round(statistics.mean(lat), 1),
                     "p95_ms": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1),
                     "fps": round(1000 / statistics.mean(lat), 1), "frames": len(lat),
                     "mean_detections": round(statistics.mean(n_det), 1), "load_seconds": d.describe()["load_seconds"]}
    path = BASE_DIR / "reports" / "benchmark.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"measured_at": time.strftime("%Y-%m-%d %H:%M:%S"), "results": out}, indent=2))
    return out


def last_benchmark() -> dict:
    path = BASE_DIR / "reports" / "benchmark.json"
    return json.loads(path.read_text()) if path.exists() else {}
