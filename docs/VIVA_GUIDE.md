# Smart Campus AI — Verified Technical Audit & Viva Guide

Prepared from the source code on branch `feature/action-recognition-disposal-identification` (PR #1), 4 Dec 2026.
Every project-specific statement points to a file and function. Numbers (versions, FPS, test counts) were read
from the installed environment, `reports/benchmark.json`, the SQLite database or live measurements on the
development laptop — nothing is estimated.

**Status labels:** ✅ IMPLEMENTED · 🟡 PARTIALLY IMPLEMENTED · ❌ NOT IMPLEMENTED · 📝 PLANNED / proposed.
Sections marked *(general knowledge)* explain concepts that are **not** implemented in this project.

---

## Part F-1 · Verified technology stack

| Layer | Technology (installed version) | Where in the code |
|---|---|---|
| Language | Python 3.11.16 (one language for everything) | `venv/` |
| Frontend | Streamlit 1.67.0 multipage app, Plotly 7.2.0 charts, pandas 3.1.1 tables | `app.py` (`st.navigation`), `dashboards/home.py`, `admin.py`, `ai_lab.py`, `student.py`, `components.py`, `theme.py` |
| Backend | Plain Python modules running inside the Streamlit server process; webcam loop in a background thread (`MonitorService`) | `services/pipeline.py`, `services/incidents.py`, `services/evidence.py`, `services/receipts.py` |
| Web API | **None** — there is no Flask/FastAPI/REST layer (verified by searching the code) | — |
| Database | SQLite (Python `sqlite3`), file `data/smart_campus.db`, schema version 5 | `database/db.py` (`SCHEMA`, `init_db`) |
| Camera / video | OpenCV 5.1.0.95 (DirectShow backend), imageio-ffmpeg 0.8.1 for H.264 clips | `camera/stream.py`, `services/evidence.py:write_clip` |
| Deep learning runtime | PyTorch 2.15.0 (**CPU build — CUDA not available** on this laptop), torchvision 0.29.2 | used by Ultralytics and CLIP |
| Detection + tracking | Ultralytics 8.4.218 (YOLO, YOLO-World, ByteTrack), `lap` 0.5.14 (assignment solver) | `ai/detector.py` |
| Crop classifier | `clip` 1.0 (Ultralytics fork of OpenAI CLIP, AGPL-3.0) | `ai/identify.py` |
| Hand landmarks | MediaPipe 1.2.3 Hand Landmarker | `ai/hands.py` |
| PDF receipts | ReportLab 5.1.1 (pypdf 7.1.1 only in tests) | `services/receipts.py` |
| Tests | pytest 9.2.0 — **98 tests pass** (run 4 Dec 2026) | `tests/` |

**Model files actually present** (`models/`, `weights/`; git-ignored):

| File | Size | Model | Used for | Default? |
|---|---|---|---|---|
| `models/yolov8s-worldv2.pt` | 25.9 MB | YOLO-World v2, small | open-vocabulary detection (mode `world`, 480 px input) | ✅ default (`config.ModelConfig.mode = "world"`) |
| `models/yolo11n.pt` | 5.6 MB | YOLO11 nano, 80 COCO classes | closed-set detection (mode `coco`, 640 px) | selectable |
| `weights/clip/ViT-B-32.pt` | 354 MB | OpenAI CLIP ViT-B/32 (SHA-256 verified) | naming object crops | ✅ |
| `models/hand_landmarker.task` | 7.8 MB | MediaPipe Hand Landmarker (float16) | hand positions | ✅ |
| `models/sam2.1_t.pt` | 78 MB | SAM 2.1 tiny | optional on-demand outline of unknown objects | optional |
| `models/yolo11n-pose.pt` | 6.3 MB | YOLO11n-pose | only evaluated (rejected), not used | — |
| `models/waste_custom.pt` | **absent** | custom waste model | mode `custom` | ❌ never trained |

YOLO weights came from the Ultralytics release `v8.4.0` (seen in the download URL); CLIP from
`openaipublic.azureedge.net` (OpenAI); the hand model from Google's MediaPipe storage.

---

## Part F-2 · Actual architecture

```
 Laptop webcam (OpenCV, camera/stream.py : Camera)
        │ BGR frames ~960x540
        ▼
 services/pipeline.py : Pipeline.process()          ◄── MonitorService (background thread, started from the UI)
        │
        ├─ A. Object recognition
        │     ai/detector.py : Detector.detect()      YOLO-World (or YOLO11n) + ByteTrack → boxes + track IDs
        │     ai/identify.py : Identifier             CLIP ViT-B/32 names each crop (async, ≤2 crops/frame)
        │                      TrackIdentity          recent, time-decayed vote → final label / UNKNOWN / LOW VISIBILITY
        │     ai/taxonomy.py : waste_status()         label → category → WASTE_TYPE / NON_WASTE / UNCERTAIN
        │
        ├─ B. Action recognition
        │     ai/hands.py    : HandTracker            MediaPipe hands (only when an object is near a person)
        │     ai/ground.py   : GroundZone             admin-calibrated floor polygon
        │     ai/action_analysis.py : ActionAnalyzer  state machine: held → carried → released → falling → on ground / in bin
        │
        ├─ C. Evidence    services/evidence.py : EvidenceRecorder   12 s in-memory ring buffer;
        │                 files written ONLY for a genuine event (pre-event, release, ground, post-event, clip)
        │
        └─ D. Records     services/incidents.py → SQLite (database/db.py)
                          incidents (littering, awaiting admin) │ disposal_events (positive, never fined)
                                         ▼
 Streamlit frontend (app.py) ── Admin Console (dashboards/admin.py): review, confirm/reject, link student, demo fine
                             ── AI Test Lab   (dashboards/ai_lab.py): live table, scenario & object tests
                             ── Student Portal(dashboards/student.py): own demo fines, PDF receipt
```

---

## Part F-3 · Algorithm comparison (implemented algorithms only)

| Algorithm | Purpose here | Why chosen | Alternatives | Trade-off |
|---|---|---|---|---|
| **YOLO-World v2-S** (`ai/detector.py`, `_load_world`) | find objects named by text prompts | detects classes outside COCO (paper, can, wrapper, dustbin) without training | YOLO11 (closed set), custom YOLO, Grounding DINO | ~170 ms/frame on CPU; names can be confidently wrong at low scores |
| **YOLO11n** (mode `coco`) | fast closed-set detection | ~81 ms/frame, very reliable for person/bottle | YOLO-World | only 80 COCO classes, no paper/wrapper/can/dustbin |
| **ByteTrack** (`ai/trackers/*.yaml`) | keep IDs across frames | uses low-score boxes too → survives hand occlusion; no extra model | SORT, DeepSORT, BoT-SORT, OC-SORT | no appearance re-ID; ID switches after long occlusion |
| **CLIP ViT-B/32 zero-shot** (`ai/identify.py`) | name each object crop | already installed, offline, works with text labels, can say "background" | SigLIP, custom classifier | 93–148 ms per crop on CPU → run asynchronously |
| **MediaPipe Hand Landmarker** (`ai/hands.py`) | where hands are | found a hand in 99 % of webcam frames at 44 ms | YOLO11n-pose wrists (0 wrists found at desk distance) | hands not linked to people → assigned by body box |
| **Rule-based state machine** (`ai/action_analysis.py`) | held / dropped / disposed decisions | explainable, no action dataset needed | trained action recognition (e.g. pose + GRU, video transformer) | hand-tuned thresholds; needs good camera placement |
| **Greedy one-to-one IoU logic / NMS** (inside Ultralytics) | remove duplicate boxes | standard | soft-NMS | `agnostic_nms=True` in world mode keeps one label per region |

---

## Part F-4 · Dataset report (only what is actually used)

| Dataset | Used how | Verified? |
|---|---|---|
| **No project dataset** | `datasets/` does **not exist**; no images were collected or annotated | ✅ verified (folder absent) |
| COCO (via YOLO11n weights) | the pretrained model's 80 class names (`model.names`) are COCO classes | class list verified; training details are Ultralytics', not reproducible here |
| YOLO-World pre-training data | used only through `yolov8s-worldv2.pt` | not verifiable from this project (according to the YOLO-World authors it is large detection + grounding data) |
| CLIP pre-training data | used only through `ViT-B-32.pt` | not verifiable here (OpenAI reports ~400 M image–text pairs) |
| TACO | **only mentioned** as a possible source in `training/ANNOTATION_GUIDE.md` | 📝 not downloaded, not used |
| TrashNet | not referenced anywhere | ❌ not used |

**`runs/detect/val/*` warning:** these plots come from a pipeline *smoke test* (6 copies of one sample image with
dummy labels) that only proved the scripts run. They are **not** real evaluation results — never present them as accuracy.

---

## Part B · Technical audit answers

**B1. Frontend language/framework** — ✅ Python + **Streamlit 1.67** multipage app (`app.py` uses `st.navigation`;
pages in `dashboards/`). Charts with Plotly, custom CSS in `dashboards/theme.py`. No HTML/JS framework.

**B2. Backend** — ✅ Python 3.11 modules in `services/`, `ai/`, `database/`, executed inside the Streamlit server
process. The webcam pipeline runs in a background thread (`services/pipeline.py : MonitorService._run`).
There is **no separate REST API server**.

**B3. Database** — ✅ SQLite, `data/smart_campus.db`, schema v5 (`database/db.py : SCHEMA`, `init_db`). Tables:
`admins` (hashed passwords), `students` (fictional, hashed PINs), `incidents`, `fines`, `disposal_events`,
`monitor_sessions`, `test_runs`, `object_tests`, `unknown_objects`, `app_settings` (fine amount, ground zone, bin zones,
model mode), `audit_log`. 4 triggers: `fines_require_confirmed`, `incidents_lock_after_fine`,
`incidents_student_requires_confirmed`, `disposal_never_incident`. Current data: 6 students, 11 incidents
(all UNCERTAIN), 0 fines, 0 disposals.

**B4. Architecture** — ✅ see Part F-2 diagram: webcam → `Pipeline.process` (detect → identify → hands → action
analysis → evidence) → `services/incidents.py` → SQLite → Streamlit portals.

**B5. Object detection algorithm** — ✅ YOLO (single-stage CNN detector) via Ultralytics: YOLO-World v2 by default,
YOLO11n optional (`ai/detector.py : Detector.detect`, `_run`).

**B6. Exact models** — ✅ `yolov8s-worldv2.pt` (small, 25.9 MB, 96 text prompts from `ai/taxonomy.yaml`, input 480 px);
`yolo11n.pt` (nano, 5.6 MB, 640 px); Ultralytics 8.4.218; weights from release v8.4.0. Plus CLIP ViT-B/32 and
MediaPipe Hand Landmarker (stage 2 / action).

**B7. YOLO-World** — ✅ IMPLEMENTED and the default (`config.ModelConfig.mode = "world"`; `ai/detector.py : _load_world`
caches the vocabulary-baked model in `models/cache/`). Measured 169.5 ms/frame ≈ 5.9 FPS (`reports/benchmark.json`).

**B8. Tracking** — ✅ ByteTrack, called through Ultralytics `model.track(persist=True, tracker=...)` in
`Detector._run`; configured in `ai/trackers/bytetrack_world.yaml` (high 0.15, low 0.08, new track 0.15, buffer 45
frames, match 0.8) and `bytetrack_campus.yaml` (COCO/custom); chosen via `config.ModelConfig.trackers`.

**B9. ID maintenance** — ✅ ByteTrack keeps a numeric track ID by matching boxes frame-to-frame (Kalman-predicted
positions + IoU, including low-score boxes). `Detector._ref_for` turns it into display IDs P-/W-/O-/B-/U-001.
`ActionAnalyzer._inherit` re-attaches a falling object that got a new tracker ID; dustbins are remembered 120 s
(`_active_bins`). IDs reset every camera session; there is **no re-identification** across sessions or cameras.

**B10. Holding / carrying / dropping / pick-up / disposal** — ✅ `ai/action_analysis.py : ActionAnalyzer._step`:
* **held**: object within 0.6 hand-sizes of a MediaPipe palm for ≥ 0.3 s (`hand_near`, `held_min_s`);
* **carried**: held and moved ≥ 6 % of frame height in 1 s (`carry_motion`);
* **released**: out of every hand ≥ 0.25 s **and** ≥ 1.2 hand-sizes from the holding hand, or clearly falling away (`_maybe_release`);
* **falling**: bottom-centre moving down ≥ 0.25 H/s after release;
* **on ground → SUSPECTED_LITTERING**: settled ≥ 0.8 s inside the ground polygon (`_settled`, `_raise`);
* **picked up**: back in a hand and lifted ≥ 4 % H (`_observe` → SELF_CORRECTED / CLEANED_BY_OTHER_PERSON / OBJECT_PICKED_UP);
* **disposal**: verified bin entry (`_lost` → DISPOSAL_PENDING → `_disposal`).

**B11. Type of action recognition** — ✅ a **combination**: pretrained ML for perception (YOLO, CLIP, MediaPipe hands)
+ a hand-written **temporal state machine** with thresholds. There is **no trained action-recognition model** (❌).

**B12. Dustbin region & entry verification** — ✅ bins come from detection (taxonomy entry `dustbin`) and/or
admin-drawn fixed zones (Admin → Settings, stored as `bin_zones`, loaded by `services/pipeline.py : load_bin_zones`).
`ActionAnalyzer._bin_at` defines an **opening band** (35 % of bin height above to 35 % below the rim) and an
**interior** (box shrunk 10 %). Disposal is verified when the object disappears through the opening while moving
in and does not reappear for 1.5 s (`disposal_confirm_s`), or comes to rest inside the interior.

**B13. Passing near the bin** — ✅ nothing happens: no disposal unless entry is verified. If the object vanishes at the
bin's front/side, `_unverified` records **DISPOSAL_UNVERIFIED** (neither disposal nor littering). Tested in
`tests/test_disposal.py : test_object_passing_in_front_of_bin_is_not_disposal`.

**B14. Occlusion** — 🟡 handled by rules, not solved: ByteTrack keeps tracks through short gaps (low-score matching,
`track_buffer` 45); identity keeps a label only while recent clear views support it (`TrackIdentity.decide`, 3 s
window); hand not visible → association UNCERTAIN; object falls out of view → UNCERTAIN ("ground contact not seen");
hidden behind bin → DISPOSAL_UNVERIFIED; reappearing object cancels a pending disposal. Long occlusions still cause
ID switches (no appearance re-ID).

**B15. Datasets** — ❌ no project dataset was collected or used (`datasets/` absent). Only pretrained weights are used
(Part F-4). The training pipeline expects YOLO `.txt` annotations for 5 classes (`config.CUSTOM_WASTE_CATEGORIES`:
plastic_bottle, paper, wrapper, food_packaging, other_litter).

**B16. Pretrained / custom / fine-tuned** — ✅ **pretrained only** (zero-shot for YOLO-World and CLIP). ❌ No custom
training or fine-tuning was performed: `models/waste_custom.pt` does not exist, and `reports/benchmark.json` records
"Custom waste weights not found".

**B17. Train / validation / test pipeline** — 🟡 scripts are IMPLEMENTED but never run on real data:
`training/prepare_dataset.py` (validates labels, splits train/val/test, default val 15 %, test 10 %, writes
`data.yaml`), `training/train.py` (fine-tunes from `yolo11n.pt`, hyper-parameters in `train_config.yaml`, 100 epochs,
early stopping 25), `training/evaluate.py` (precision, recall, mAP@0.5, mAP@0.5:0.95 per class). Only a smoke test was run.

**B18. Learning types** — deep learning ✅ (CNN detectors, ViT/transformer CLIP); supervised learning — used by the
original authors to train YOLO/MediaPipe, and by our training script 📝 (not run); transfer learning — 📝 planned
fine-tuning from COCO weights (`train_config.yaml: model: yolo11n.pt`), plus zero-shot transfer via YOLO-World/CLIP ✅;
contrastive image–text learning — how CLIP/YOLO-World were pretrained (by others); rule-based logic ✅ (action state
machine, fine rules).

**B19. Evaluation metrics** — precision/recall/mAP@0.5/mAP@0.5:0.95: 🟡 implemented in `training/evaluate.py`
(`m.box.mp`, `m.box.mr`, `m.box.map50`, `m.box.map`) but **no real results** (no dataset). F1: 🟡 only Ultralytics'
F1 curve plot, not reported as a number. IDF1 / HOTA: ❌ not implemented (would need annotated tracking videos +
a MOT evaluation tool such as TrackEval). FPS: ✅ measured — `services/benchmark.py`: YOLO11n 81 ms ≈ 12.3 FPS,
YOLO-World 169.5 ms ≈ 5.9 FPS (25 Nov); full pipeline with CLIP 5.3 FPS headless / 4.8 FPS in the AI Test Lab
(1 Dec). Scenario/object test scoring: ✅ implemented (`services/test_lab.py`, `services/object_tests.py`) but only one
real run recorded.

**B20. Incident storage & review** — ✅ `Pipeline._handle_event` → `services/incidents.py : create_incident` writes an
`incidents` row (status AWAITING_VERIFICATION) with evidence paths; Admin Console → Incident Management
(`dashboards/admin.py`) shows person & object photos, event timeline, clip, reasons; actions
`confirm_incident`, `reject_incident`, `mark_self_corrected`, `mark_cleaned_by_other`, `associate_student`,
then `issue_fine`.

**B21. No-fine rule location** — ✅ `services/incidents.py : fine_block_reason` (called by `issue_fine`; plus
`is_disposal_id`) and the SQLite trigger `fines_require_confirmed` (`database/db.py`, in `SCHEMA`). A fine requires:
status CONFIRMED, AI category SUSPECTED_LITTERING, a linked student, and no resolution in
`NO_FINE_RESOLUTIONS` (DISPOSED_IN_DUSTBIN, CLEANED_BY_OTHER_PERSON, SELF_CORRECTED, OBJECT_PICKED_UP …). Disposals live
in the separate `disposal_events` table; trigger `disposal_never_incident` stops a disposal being stored as an incident.

**B22. Can the rule be bypassed?** — There is **no HTTP API**, so no API request exists to bypass. The UI only calls
`issue_fine`, which checks `fine_block_reason`; the Admin page also hides the fine button and shows the reason. Even raw
SQL `INSERT INTO fines` is rejected by the trigger. Tests: `tests/test_disposal.py` —
`test_admin_cannot_fine_a_disposal_record`, `test_incident_later_put_in_bin_can_never_be_fined`,
`test_cleanup_or_pickup_resolutions_block_fines`, `test_uncertain_events_can_never_be_fined`,
`test_disposal_can_never_be_stored_as_an_incident`; `tests/test_dashboards.py :
test_admin_fine_button_hidden_for_disposed_incident`. Honest caveat: someone with direct write access to the database
file could drop the triggers — protecting against that needs a server database with role permissions.

**B23. Student identity & facial recognition** — ✅ identities are linked **manually** by an administrator after
confirmation (`associate_student`; trigger `incidents_student_requires_confirmed`). Students are fictional
(`database/seed.py`: 6 records, USNs `1XX…`). Facial recognition is **absent** — no face-recognition library or code
exists (verified by search); the person photo is a crop for human review only, and person IDs are anonymous tracker numbers.

**B24. Limitations & planned features** — see the feature-status list (F-5) and Part E-14/E-18.

---

## Part F-5 · Honest feature status

| Feature | Status | Evidence |
|---|---|---|
| Person detection & tracking | ✅ | `ai/detector.py`, live person detections 0.80–0.89 |
| Open-vocabulary waste/object detection | ✅ | YOLO-World default |
| Crop-level naming with UNKNOWN / LOW VISIBILITY | ✅ | `ai/identify.py`; real crops: bottle 0.84 ✓, pillow 0.54 ✓, phone → UNKNOWN |
| Hand-based held/carried/released | ✅ | `ai/hands.py`, `ai/action_analysis.py` |
| Suspected littering with ground check | ✅ | `_settled`, `_raise`, `ai/ground.py` |
| Verified dustbin disposal, cleanup, self-correction | ✅ | `_disposal`, `_observe` |
| Event-based evidence package | ✅ | `services/evidence.py : capture_event` |
| Admin review, manual student link, demo fine, PDF receipt | ✅ | `dashboards/admin.py`, `services/receipts.py` |
| Backend + DB no-fine safeguards | ✅ | `fine_block_reason`, triggers |
| Student portal (own fines, simulated payment) | ✅ | `dashboards/student.py` |
| Automated tests | ✅ | 98 passing |
| Training / evaluation pipeline | 🟡 | scripts only, never run on real data |
| Physical acceptance tests (T1–T10, dustbin, 16 objects) | 🟡 | scoring implemented; 1 real run recorded (old scenario 6 PASS) |
| Occlusion handling | 🟡 | rule-based, no re-ID |
| Custom-trained waste model | ❌ / 📝 | no dataset, no weights |
| Trained action-recognition model | ❌ / 📝 | — |
| Tracking metrics (IDF1, HOTA) | ❌ | — |
| Multi-camera, campus deployment, GPU | ❌ / 📝 | single laptop, CPU |
| Facial recognition | ❌ by design | — |
| Automatic evidence retention/deletion policy | ❌ / 📝 | evidence kept until deleted manually |

---

## Part C · Algorithms and AI/ML

1. **Algorithms used** — YOLO-World/YOLO11 (detection), ByteTrack (tracking), CLIP ViT-B/32 (crop naming), MediaPipe
   Hand Landmarker (hands), NMS/IoU (inside YOLO), time-decayed voting (`TrackIdentity`), rule-based state machine
   (`ActionAnalyzer`), point-in-polygon test (`GroundZone.contains` via `cv2.pointPolygonTest`).
2. **YOLO** *(general)* — "You Only Look Once": one CNN pass predicts boxes and classes for the whole image at once, so it
   is fast enough for live video. Here: 81 ms (YOLO11n) on CPU.
3. **YOLO vs YOLO-World** — standard YOLO has a fixed class list (80 COCO classes). YOLO-World matches image regions with
   **text embeddings** (from CLIP's text encoder), so the class list is just text prompts; our 96 prompts come from
   `ai/taxonomy.yaml`. Cost: slower (169.5 vs 81 ms) and less reliable names.
4. **Faster R-CNN** *(general)* — two-stage (region proposals, then classification): often more accurate on small objects
   but much slower; not chosen because live CPU monitoring needs speed.
5. **SSD** *(general)* — single-shot detector using default boxes on multiple feature maps; similar idea to YOLO, generally
   less accurate than modern YOLO versions.
6. **RetinaNet / focal loss** *(general)* — single-stage detector; focal loss down-weights the many easy background
   examples so training focuses on hard examples (class imbalance problem).
7. **DETR** *(general)* — a CNN backbone + transformer encoder–decoder predicts a fixed set of objects directly, matched to
   ground truth by Hungarian matching; no anchors or NMS, but slow to train.
8. **Tracking** — detection gives boxes per frame with no memory; tracking links boxes over time so we know it is the
   *same* bottle that was held, then fell — essential for actions.
9. **ByteTrack** — predicts each track's next position (Kalman filter), matches high-score boxes by IoU first, then uses
   **low-score boxes** to rescue tracks (e.g. a bottle partly hidden by a hand). Configured in `ai/trackers/`.
10. **SORT / DeepSORT / OC-SORT / BoT-SORT** *(general)* — SORT: Kalman + IoU only; DeepSORT adds an appearance
    re-ID network; OC-SORT improves motion handling during occlusion; BoT-SORT adds camera-motion compensation and
    re-ID. ByteTrack's contribution is using low-confidence detections.
11. **Classification vs detection vs segmentation** — classification: one label per image (our CLIP crop step);
    detection: boxes + labels (YOLO); segmentation: pixel masks (SAM 2, optional, unknown-object outline only).
12. **OpenCV** — webcam capture (`camera/stream.py`), drawing overlays (`ai/annotate.py`), JPEG encoding, crops, blur
    check (Laplacian), polygon tests.
13. **PyTorch** — runs the YOLO and CLIP networks (CPU build here).
14. **Pretrained model / from scratch** — weights already learned by others on large datasets. This project does **not**
    train from scratch; it uses pretrained models only.
15. **Transfer learning** — reusing knowledge from one task for another (e.g. fine-tuning COCO-pretrained YOLO on campus
    waste). Here: planned in `training/train.py` (not run); zero-shot transfer via YOLO-World/CLIP is used.
16. **Supervised learning** — learning from labelled examples. The pretrained models were trained this way by their
    authors; our `training/` pipeline is supervised (boxes + class labels) but has not been run.
17. **Confidence score** — the model's score for "this box contains that class". Used with thresholds
    (`config.ModelConfig.thresholds`, `IdentifyConfig.min_prob`) — it is not a calibrated probability.
18. **IoU** — overlap area ÷ union area of two boxes (0–1). Used for tracking matches and NMS.
19. **NMS** — keeps the highest-score box and removes overlapping boxes (IoU > 0.5 here, `ModelConfig.iou`).
    `agnostic_nms=True` in world mode removes overlaps even across different labels.
20. **FPS** — frames analysed per second. Too low and fast drops are missed. Measured: 4.8–5.3 FPS full pipeline on CPU.

---

## Part D · Datasets and evaluation

1. **Dataset used** — none collected; only pretrained weights (Part F-4). Honest answer: "the waste detector was not
   trained on our own data yet; the pipeline for it exists."
2. **TACO** *(general)* — Trash Annotations in Context: photos of litter in real environments with **instance
   segmentation masks / boxes** for ~60 litter categories. Mentioned in `training/ANNOTATION_GUIDE.md` as a future source.
3. **TrashNet** *(general)* — small dataset of single-object photos on plain backgrounds (glass, paper, cardboard,
   plastic, metal, trash), used for **image classification**, not detection. Not used here.
4. **COCO** *(general)* — large detection dataset with 80 everyday classes (person, bottle, cup, chair, …); YOLO11n was
   trained on it, which is why person/bottle detection works out of the box.
5. **Why waste datasets are not enough for actions** — they contain still images of objects, not *sequences* showing a
   hand releasing an object and it landing on the floor or in a bin; action recognition needs labelled video.
6. **What to collect** — short videos from the real camera position: drops onto the floor, throws into bins, near misses,
   carrying, picking up, crowds; different lighting, distances, floor types; plus photos of campus litter for the detector.
7. **Train / val / test** — train: learn weights; validation: tune settings and stop early; test: final unbiased score on
   data never used before. `prepare_dataset.py` creates all three.
8. **Annotation** — drawing boxes and labels on images (YOLO txt: `class x_center y_center width height`, normalised).
   Labels needed: the 5 waste classes, dustbin, person; for video: event start/end and event type.
9. **Precision / recall** — precision = of the things flagged, how many were right; recall = of the real cases, how many
   were found.
10. **F1-score** — harmonic mean of precision and recall: 2PR / (P + R).
11. **mAP** — average precision (area under the precision–recall curve) per class, averaged over classes; mAP@0.5 uses
    IoU ≥ 0.5 to count a match, mAP@0.5:0.95 averages over stricter IoUs.
12. **False positives / negatives here** — FP: a person holding a bottle reported as littering (seen and fixed in this
    project), or a phone called "aluminum can"; FN: a real drop missed (e.g. too fast at ~5 FPS, or out of view).
13. **False-positive fine rate** — a wrong fine harms a real student; that is why the system only *suspects*, requires
    admin confirmation and full evidence, and blocks fines for uncertain events.
14. **Testing conditions** — use the AI Test Lab scenarios T1–T10 and the object checklist under bright/dim light, near/far,
    one vs several people; record PASS/FAIL per condition (scoring exists; runs still to be recorded).

---

## Part E · Workflow, safety and limitations

1. **Objective** — detect possible littering on campus with a webcam, collect evidence, and let an administrator decide —
   while recognising proper disposal and never fining automatically.
2. **Workflow** — webcam frame → YOLO-World + ByteTrack (where/which track) → CLIP (what) → MediaPipe hands + state machine
   (what the person does) → evidence ring buffer → incident or disposal record in SQLite → admin review → manual student
   link → demo fine & PDF → student portal.
3. **Proper disposal** — verified bin entry (opening + disappearance, or resting inside) → `disposal_events` row,
   shown in Admin → Proper Waste Disposal; never an incident.
4. **Drop outside the bin** — release + fall + settling in the ground zone → SUSPECTED_LITTERING (complete evidence) or
   UNCERTAIN (partial) → awaiting admin review.
5. **Carry / hold** — OBJECT_HELD / OBJECT_CARRIED, shown as "in use", no event and **no files written**
   (tested: `test_holding_writes_nothing_and_a_real_drop_writes_one_evidence_package`).
6. **Someone else cleans up** — pick-up by a different tracked person → CLEANED_BY_OTHER_PERSON; if they bin it, a
   cleanup disposal is recorded and the original incident can no longer be fined.
7. **Obscured object/person** — see B14: UNCERTAIN, UNKNOWN_PERSON or DISPOSAL_UNVERIFIED instead of guessing.
8. **Why not fine on a tracking ID** — the ID is a temporary number from the tracker, it can switch between people, and
   it says nothing about who the person is.
9. **Facial recognition** — not used, by design: privacy, consent and legal risk; misidentification risk; not needed for a
   demo where the admin identifies people manually.
10. **Admin approval** — AI evidence can be wrong (we observed wrong labels and false alarms in testing); a human checks
    the clip before any fine.
11. **Backend protection** — `fine_block_reason` + DB triggers + separate disposal table (B21/B22).
12. **Evidence saved** — pre-event, release, ground-contact and post-event frames, person crop at release, object crop on the
    ground, H.264 clip, metadata JSON (IDs, timestamps, confidence, state timeline) — `services/evidence.py : capture_event`.
13. **Duplicates** — one event per release-to-ground cycle (`ObjectState.cycle_event`), a short incident cooldown
    (`EvidenceConfig.cooldown_s`), `UNIQUE` constraint on disposal records, `INSERT OR IGNORE`.
14. **Single-webcam limits** — narrow view, desk height sees laps not floors, objects fall out of view, ~5 FPS on CPU,
    no depth, lighting sensitivity, occlusion.
15. **Outside the field of view** — no; nothing outside the frame is seen, and identity is never inferred.
16. **Privacy** 📝 — local storage only (no upload), no face recognition, fictional records; should add automatic evidence
    deletion after review, face blurring in stored evidence, access logs (audit log exists ✅), signage and consent.
17. **Campus deployment** 📝 — fixed ceiling cameras facing floors near bins, a GPU edge box or server, a central database
    with role-based access, HTTPS, integration with the college's discipline process.
18. **Future improvements** 📝 — custom-trained waste detector, trained action model on campus videos, better camera
    placement, GPU, re-ID tracking, tracking metrics, retention policy, real user study.

---

## Part F-6 · Likely examiner follow-ups

* **"What is your model's accuracy?"** — No mAP yet: we did not train a custom model, so there is no test set. We measured
  FPS and verified behaviour with 98 automated tests and live checks. The evaluation script exists for when data is collected.
* **"Did you train anything?"** — No. All models are pretrained; YOLO-World and CLIP work zero-shot from text labels.
* **"Why YOLO-World and CLIP together?"** — YOLO-World finds regions quickly; its names were unreliable (it called headphones
  a "can"), so CLIP re-checks each crop and may answer "unknown".
* **"How do you know someone threw it?"** — Hand association + release + fall + landing in the ground zone; anything less is UNCERTAIN.
* **"What if two people are close?"** — Another hand near the object at release marks the event AMBIGUOUS → UNCERTAIN.
* **"Can a wrong fine happen?"** — Only if an administrator confirms a wrong SUSPECTED event *and* links the wrong student; the
  system cannot fine uncertain events, disposals or cleanups.
* **"Why SQLite?"** — Simple, file-based, enough for a single-laptop demo; supports triggers and foreign keys.
* **"What is the FPS?"** — About 5 FPS on this CPU with YOLO-World + CLIP; ~12 FPS with YOLO11n only.

---

## Part F-7 · One-minute explanation

"Smart Campus AI watches an area through a laptop webcam and looks for littering. A YOLO-World detector finds people and
objects and ByteTrack follows them across frames. Each object crop is checked by CLIP so we don't trust wrong names, and
MediaPipe finds hands. A rule-based state machine decides whether an object is being held, carried, dropped onto the floor
or put into a dustbin. Only a complete drop — release, fall and landing on the calibrated floor area — creates a *suspected*
incident with before-and-after photos and a clip. An administrator reviews it, links a fictional student manually, and only
then can a demonstration fine be issued. Proper disposal is stored as a positive event and can never be fined — that rule is
enforced in the backend and in the database. Everything runs locally with no facial recognition."

## Part F-8 · Three-minute explanation

1. **Problem (20 s)** — Littering is hard to monitor; manual checking is slow. We built a demo that *assists* staff instead
   of fining automatically.
2. **Perception (50 s)** — Frames from the webcam go to YOLO-World v2-small, an open-vocabulary detector that takes our
   96 text prompts (plastic, paper, metal, glass, food waste, everyday objects, dustbins). ByteTrack gives every object a
   temporary ID. Because detector names were sometimes wrong, a second stage runs CLIP ViT-B/32 on each object crop with
   "background" options and a confidence margin, so unclear objects become UNKNOWN or LOW VISIBILITY instead of a wrong label.
3. **Actions (50 s)** — MediaPipe hand landmarks tell us if an object is in a hand. A state machine follows each object:
   held, carried, released, falling, on the ground. A suspected littering event needs all six pieces of evidence; weaker
   cases are UNCERTAIN; a fall with nobody visible is UNKNOWN PERSON. Entry into a dustbin must be verified through the bin
   opening, and is recorded as proper disposal. Pick-ups after a drop are recorded as self-correction or cleanup.
4. **Evidence & admin (40 s)** — The last 12 seconds are kept in memory; only a real event writes the pre-event, release,
   ground-contact and post-event frames plus a clip. Incidents wait for an administrator, who confirms or rejects, links a
   fictional student manually, and can then issue a demonstration PDF fine visible in the student portal. A database trigger
   and a backend check make fines impossible for disposals, cleanups and uncertain events.
5. **Honest status (20 s)** — It runs at about 5 FPS on a CPU laptop; 98 automated tests pass; the custom waste model and
   the full physical test campaign are future work, and accuracy metrics will come once a campus dataset is collected.
