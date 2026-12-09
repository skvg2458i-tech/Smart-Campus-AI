# Smart Campus AI — Waste Detection & Violation Management

AIML college project (BNMIT, Bengaluru). A laptop-webcam system that detects people and
waste objects, tracks them over time, flags *possible* littering actions, saves local
evidence, and lets an **administrator** verify incidents and issue **demonstration** fines
to **fictional** students, who can view them in a student portal.

> **DEMONSTRATION ONLY.** All students are fictional, no real fines are issued, no facial
> recognition is used, and webcam evidence never leaves the laptop.

---

## 1. Features

| Area | What it does |
|---|---|
| Live detection | OpenCV webcam (index 0) → Ultralytics **YOLO11n** (COCO): boxes, confidences, FPS, detection status |
| Supported classes | **person** (COCO 0) · **waste:** bottle → `plastic_bottle` (39), `cup` (41) · **carried items, never waste:** backpack (24), suitcase (28). Paper / wrapper / food packaging / other litter need custom weights (`models/waste_custom.pt`), loaded automatically once trained |
| Tracking | **ByteTrack** with a tuned config (`ai/trackers/bytetrack_campus.yaml`). Temporary, anonymous IDs: people **P-001**, waste **W-001**, items **I-001** (restart every camera session) |
| Confidence rules | A *new* track needs person ≥ 0.40 / waste ≥ 0.25 / item ≥ 0.35. A confirmed waste track is kept alive by weak boxes down to 0.10 (hand occlusion, motion blur); a person track down to 0.25 |
| Object activity | `STATIONARY`, `MOVING`, `PICKED_UP`, `CARRIED`, `MOVING_DOWN`, `SEPARATED`, `STATIONARY_AFTER_MOVE` |
| Event states | `OBJECT_DETECTED` → `POSSIBLE_DROP` → `SUSPECTED_LITTERING` / `UNCERTAIN` → `AWAITING_VERIFICATION` → admin `CONFIRMED` / `REJECTED` |
| Evidence | Per incident in `evidence/<INCIDENT_ID>/`: **person.jpg** (person crop + ID + timestamp), **object.jpg** (waste crop), **snapshot.jpg** (annotated full frame + timestamp), **frame_raw.jpg**, **clip.mp4** (H.264, ~3 s before + ~3 s after), **metadata.json** |
| Database | SQLite (schema v2, auto-migrated with a backup in `data/backups/`). Triggers: a student can only be linked to a CONFIRMED incident; fines only for CONFIRMED incidents **with** a linked student; fined incidents locked; audit log |
| Admin console | KPIs + charts, live monitoring, **Incident Management** (person photo, waste photo, full frame, video, IDs, action, time, confidence, student status), Confirm / Reject, **manual** student association, demo fine + PDF receipt |
| AI Test Lab | Live feed, per-object table (ID, class, confidence, activity, state, carrier), 6 scenario tests scored from real pipeline logs and stored in `test_runs` |
| Student portal | Demo sign-in (USN + PIN), profile, fine history, incident details, PDF download, simulated payment |
| Receipts | ReportLab PDF, watermarked **DEMONSTRATION ONLY** |

## 2. Project structure

```
app.py                  Streamlit entry (navigation: Home / Admin / Student)
config.py               All settings & thresholds (env overrides: SCAI_*)
cli.py                  CLI: image / webcam / video (staged-video testing)
ai/detector.py          YOLO + ByteTrack wrapper (person + waste, custom-weights switch)
ai/action_analysis.py   Temporal littering-action state machine
ai/annotate.py          Boxes, IDs, confidences, states, FPS HUD
camera/stream.py        Webcam open/read/release with error handling
services/pipeline.py    detect → track → analyse → evidence → incident; background MonitorService
services/evidence.py    Ring buffer, screenshots, pre/post clips (bundled ffmpeg, H.264)
services/incidents.py   Auth, incidents, review, fines, access control, stats
services/receipts.py    PDF receipts
services/logger.py      Console + rotating file log (logs/)
database/db.py          Schema, triggers, hashing helpers
database/seed.py        Demo admin + fictional students
dashboards/             home.py, admin.py, student.py, theme.py
training/               prepare_dataset.py, train.py, evaluate.py, train_config.yaml, ANNOTATION_GUIDE.md
tests/                  pytest: action rules, DB/workflow/receipts/evidence, dashboards (AppTest)
evidence/ receipts/ models/ data/ logs/   local runtime folders (git-ignored)
.claude/skills/         Claude Code skills (security-audit, ponytail, mattpocock/skills) – see SOURCES.txt
```

## 3. Installation (Windows, PowerShell)

Requires Python **3.11** (the project was built and tested with 3.11.16). A webcam is needed for live mode.

```powershell
cd "C:\Users\<you>\Desktop\smart ai detection"
py -3.11 -m venv venv            # or: uv venv venv --python 3.11
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m database.seed          # creates data/smart_campus.db + fictional students
```

The YOLO weights (`yolo11n.pt`, ~5 MB) download automatically into `models/` on first run.
Torch installs as CPU-only by default; with an NVIDIA GPU install the CUDA wheel from
pytorch.org and set `SCAI_DEVICE=0`.

## 4. Running

```powershell
streamlit run app.py             # opens http://localhost:8501 (bound to localhost only)
```

Demo credentials (local only, stored hashed):

| Role | Login | Secret |
|---|---|---|
| Administrator | `admin` | `admin@123` |
| Any fictional student | USN e.g. `1XX22AI001` | PIN `1234` |

Override with `SCAI_ADMIN_PASSWORD` / `SCAI_STUDENT_PIN` **before** first seeding.

Other tools:

```powershell
python cli.py webcam                       # OpenCV window, press q to quit
#   or use the AI Test Lab page in the app for per-object diagnostics and scenario tests
python cli.py image path\to\photo.jpg --save out.jpg
python cli.py video staged_drop.mp4 --out annotated.mp4   # full pipeline on a recorded video
python -m pytest -q                        # automated tests
```

## 5. AI architecture

```
webcam frame ─► YOLO11n (COCO) ──► person boxes ─┐
             └► [optional] custom waste YOLO ──► waste boxes ─┤
                                                 ▼
                                    ByteTrack (persist=True) → track IDs
                                                 ▼
                         ActionAnalyzer (per-track temporal state machine)
                         ├─ carry: object near person AND moved ≥ 0.12×body height with them for ≥ 0.6 s
                         ├─ possible drop: gap ≥ 0.35×body height, or fall ≥ 0.15×body height while person didn't
                         ├─ suspected: object then still ≥ 1 s inside the ground zone (bottom 45 % of frame)
                         └─ uncertain: object lost, came to rest above ground zone, or other people nearby
                                                 ▼
                    EvidenceRecorder (ring buffer → snapshot + pre/post H.264 clip + metadata)
                                                 ▼
                    SQLite incident (AWAITING_VERIFICATION) → admin confirm/reject → demo fine → PDF
```

Design decisions

* **Proximity is never enough.** A person is only recorded as a *possible association* if the
  object was first seen moving *with* that person. A bottle already lying on the floor never
  becomes "carried", so walking past it produces no event (covered by a unit test).
* **Track IDs are anonymous** numbers that reset each session; they are not identities.
* **Uncertain cases are labelled `UNCERTAIN`**, with the reasons stored, and still need review.
* **Track re-identification**: a falling object often gets a new ByteTrack ID; a recently lost
  carried object of the same class nearby hands its history to the new track.
* All thresholds are in `config.ActionConfig`.

## 6. Evaluation metrics

| Component | Metric | How to obtain |
|---|---|---|
| Detector (custom waste) | Precision, Recall, mAP@0.5, mAP@0.5:0.95 per class | `python -m training.evaluate --weights models\waste_custom.pt --data datasets\waste\data.yaml --split test` |
| Tracker | ID switches, MOTA/IDF1 (on annotated clips) | annotate a few staged clips with per-frame IDs; compare with `cli.py video` output |
| Action analysis | Event-level precision / recall / F1, false-alarm rate per hour, uncertain rate | **AI Test Lab** scenario runs (stored in `test_runs`), or record N staged *drop* / *walk-past* videos and run `cli.py video` on each |
| System | FPS, end-to-end latency, clip-ready time | shown live in the dashboard; measured: ~10–14 FPS for YOLO11n at 640 px on the development laptop (CPU only, Intel Iris Xe graphics, no CUDA) |

## 5a. Detection modes, object taxonomy and waste classification (upgrade 2)

**Why only bottles were detected before:** the detector passed only 5 COCO class IDs
(person, backpack, suitcase, bottle, cup) to YOLO and discarded the other 75 classes it already
knows; and COCO has no class at all for paper, newspaper, cardboard, wrappers, bags, cans, peels
or dustbins.

| Mode (Admin Console → Settings) | Model | What it can detect | Measured on this laptop (CPU, no GPU) |
|---|---|---|---|
| `world` (default) | YOLOv8s-worldv2 open-vocabulary, 96 text prompts from `ai/taxonomy.yaml` | people, plastic / paper / food / metal / glass / other waste, everyday objects, dustbins, UNKNOWN OBJECT | 169 ms per frame at 480 px ≈ **5.9 FPS** (detector only) |
| `coco` | YOLO11n, COCO classes mapped in the taxonomy | people, bottle, cup, banana, apple, backpack, handbag, book, phone, laptop, chair, table, … (no paper/cardboard/wrapper/can/shoe/dustbin) | 81 ms at 640 px ≈ **12.3 FPS** |
| `custom` | YOLO11n (people) + `models/waste_custom.pt` | the classes you trained | weights not trained yet |

* **Taxonomy** (`ai/taxonomy.yaml`, editable): every entry has a name, text prompts/synonyms, a
  category and an optional COCO class. Categories: PLASTIC / PAPER / FOOD / METAL / GLASS / OTHER
  WASTE, NON-WASTE, DUSTBIN, PERSON; anything not confidently named is **UNKNOWN OBJECT**.
* **Classification layer**: each detection carries object name, category, waste status
  (`WASTE_TYPE`, `NON_WASTE`, `UNCERTAIN`), confidence and tracking ID. A waste-type object that is
  being carried is shown as *IN USE (carried – not litter)*; litter is decided only by the event analysis.
* **Honest naming**: on the live webcam YOLO-World called white headphones "drink can" at 0.26.
  Therefore a track only gets a waste name once that name reaches ≥ 0.30 (everyday objects ≥ 0.20,
  people ≥ 0.30); labels are voted per track; weaker but persistent objects become **UNKNOWN OBJECT**
  (never waste) and one review image per unknown track is saved to `evidence/unknown/`.
* **IDs**: `P-001` person, `W-001` waste-type object, `O-001` ordinary object, `B-001` dustbin,
  `U-001` unknown object. Temporary, anonymous, reset per camera session.
* **SAM 2**: evaluated – SAM 2.1-tiny needs **3.2 s per object** on this CPU, so it is not used live.
  It is available on demand ("SAM 2 outline" in AI Test Lab → Unknown objects) to draw an unknown
  object's boundary. Segmentation does not name objects.
* **Performance controls**: GPU used automatically when CUDA is available (CPU fallback), per-mode
  input size, `SCAI_INFER_EVERY` (run the detector every Nth frame), models loaded once and cached;
  the YOLO-World vocabulary is encoded by CLIP once (~18 s, plus a one-time 338 MB CLIP download)
  and cached in `models/cache/`. Re-measure with `python cli.py benchmark`.

### Event analysis additions
* **Proper disposal**: a carried object put at/into a detected dustbin → `DISPOSED_IN_BIN`, no incident.
* **60-second observation** (`SCAI_OBSERVE_SECONDS`) after a suspected drop: the incident's AI
  follow-up becomes `SELF_CORRECTED`, `CLEANED_BY_OTHER`, `DISPOSED_IN_BIN`, `OBJECT_LOST` or
  `UNRESOLVED`. This only informs the administrator.
* **Unknown person**: a waste object that appears on the ground with no carrier observed →
  `UNCERTAIN`, no person association. Objects re-acquired at the same spot are not "new".
* **Ambiguous association** (other people nearby) is flagged in the incident.
* Admin actions: Confirm, Reject, **Mark self-corrected**, **Cleaned by another person** (the last
  three close the incident; the database refuses fines for them), Manually associate a student.

### Object detection checklist (AI Test Lab → Object checklist)
16 items (plastic bottle … chair, unknown object). Each result is computed only from what the
running model detected during the test window and stored in `object_tests`; the Report tab builds
a Markdown/JSON report in `reports/` with PASS / FAIL / UNSUPPORTED / NOT TESTED per item.

## 5b. Object recognition vs action recognition (upgrade 3)

**Bugs found in the real webcam data (26 Nov 2026) and their causes**

| Symptom | Root cause | Fix |
|---|---|---|
| Close-up objects named NON-WASTE | everyday-object names needed only 0.20 confidence vs 0.30 for waste names, so unsure close-ups defaulted to non-waste; lifetime label voting let early wrong labels win; no visibility check | equal naming threshold (0.28) for waste and non-waste; recency-weighted voting; low-visibility frames (cut off by frame edge, ≥ 35 % of the frame, blurred) count 30 % and can never establish a name → shown LOW VISIBILITY / UNKNOWN; a near-tie between a waste and a non-waste name → UNKNOWN |
| Holding a phone created an incident with photos (INC-20261126-011027) | "possible drop" only needed the object to move *down* relative to the person (lowering the hand); a label flip (aluminum can → mobile phone) made the waste track look "lost after a drop"; incident photos were taken at decision time; unknown-object review photos were saved for held objects | new action-recognition module with MediaPipe hands: a release needs separation from the hand; all object kinds are followed by track ID (label flips don't lose the object); evidence comes from an in-memory ring buffer only for genuine events; no review photos of held objects |

**Module A – object recognition** (`ai/detector.py`, `ai/taxonomy.py`): name, category, waste status,
confidence, ID, visibility. Box size never changes the category.

**Module B – action recognition** (`ai/hands.py`, `ai/ground.py`, `ai/action_analysis.py`):

* **Hands**: MediaPipe Hand Landmarker (official Google model, 44 ms/frame, hand found in 99 % of
  webcam frames) chosen over YOLO11n-pose wrists (0 wrists found at desk distance). It runs only when an
  object is near a person or mid-action. Without visible hands the association is UNCERTAIN and the
  system never raises SUSPECTED_LITTERING.
* **States**: OBJECT_DETECTED → OBJECT_HELD → OBJECT_CARRIED → OBJECT_RELEASED → OBJECT_FALLING →
  OBJECT_ON_GROUND → SUSPECTED_LITTERING / UNCERTAIN / UNKNOWN_PERSON → AWAITING_ADMIN_REVIEW →
  CONFIRMED / REJECTED; plus OBJECT_PICKED_UP, SELF_CORRECTED, CLEANED_BY_OTHER_PERSON, DISPOSED_IN_DUSTBIN.
* **SUSPECTED_LITTERING needs all six**: tracked person + object, prior hand association, separation from
  the hand (≥ 1.2 hand sizes for ≥ 0.25 s, or a clear independent fall), downward fall (≥ 0.25 H/s, ≥ 6 % H),
  bottom-centre inside the calibrated ground polygon, settled ≥ 0.8 s. Anything weaker is UNCERTAIN;
  a fall with nobody visible is UNKNOWN_PERSON; landing at a dustbin is DISPOSED_IN_DUSTBIN (no incident);
  coming to rest outside the ground zone (table/shelf) is no event. Non-waste items (phone, book) are logged only.
* **One cycle, one incident**: a new incident for the same object needs a new pick-up, release and ground contact.
* **Ground zone**: Admin Console → Settings → *Ground zone calibration* (4-corner polygon previewed on
  the live frame). Objects are tested at their bottom-centre point.
* **Evidence**: frames live in a 12 s in-memory ring buffer; nothing is written while people hold or carry
  things. Each genuine event writes `pre_event.jpg`, `release.jpg`, `ground.jpg`, `post_event.jpg`,
  `person.jpg` (at release), `object.jpg` (on the ground), `clip.mp4` and `metadata.json` (IDs, timestamps,
  confidence, state timeline).

**Acceptance tests (AI Test Lab → Scenario tests, T1–T10)** are scored from the pipeline's own logs.
Status on 26 Nov 2026: automated rule/pipeline tests pass (53); **the ten real webcam tests have not been
recorded yet** (they need someone in front of the camera). Observed live without a recorded run: objects
cut off by the frame edge were shown as LOW VISIBILITY / UNKNOWN, and with nobody in view the hand model
did not run and no evidence was written in 20 s.

## 5c. Proper dustbin disposal is never fined (upgrade 4)

**Why disposal could previously end as littering / a fine**
1. A detected dustbin was forgotten 2 s after its last detection - a person standing in front of the bin
   (the normal case when throwing something in) hid it, so the throw fell through to the ground-zone logic.
2. "At the bin" meant inside the bin box enlarged by 15 %: landing *beside* the bin counted as disposal, and
   an object carried past the bin that was briefly hidden counted too. Entry was never verified.
3. Disposals were not stored at all (no positive record).
4. The fine backend only checked "CONFIRMED + student linked": an incident whose object the AI later saw being
   binned / cleaned up, or an UNCERTAIN incident, could still be fined. (The admin warning also checked stale
   status names and never showed.)

**Fix**
* Dustbins are remembered for 120 s; admins can also mark **fixed dustbin zones** (Settings).
* `DISPOSED_IN_DUSTBIN` (record classification `PROPER_WASTE_DISPOSAL`) only when entry is verified: the object
  disappears through the bin's **opening** (top band) while moving in and does not reappear within 1.5 s, or comes to
  rest **inside** the bin. Vanishing at the bin's front/side → `DISPOSAL_UNVERIFIED` (not proper disposal, not
  littering). Landing outside the bin → normal littering analysis (admin review).
* Disposals are stored in their own table `disposal_events` (no relation to fines) and shown in
  **Admin Console → ♻️ Proper Waste Disposal**; they never appear in incidents, violation analytics or the student portal.
* Backend fine rule (`fine_block_reason` + database trigger): a fine needs an administrator-CONFIRMED incident that
  the AI classified as **SUSPECTED_LITTERING**, with a linked student, and **not** followed by proper disposal,
  cleanup, self-correction or pick-up. Disposal IDs and disposal categories are rejected by the database itself.
* A littered object later put into a bin (by anyone) marks its incident `DISPOSED_IN_DUSTBIN` - no fine possible.

Automated tests: `tests/test_disposal.py` covers all ten required scenarios plus near-miss, occluded bin,
fixed-zone, duplicate and end-to-end cases (79 tests pass in total). Real webcam disposal tests are still to be recorded.

## 5d. Two-stage object identification (upgrade 5)

**Why visually different objects got wrong / unstable labels (diagnosis, 1 Dec 2026)**
1. Naming was a by-product of detection: YOLO-World chose a label from prompt scores on the whole frame
   resized to 480 px - a phone or headphones were only ~40-60 px when named; the object's own crop was never examined.
2. Prompt overlap: "can" in *aluminum / tin / metal / trash can* (headphones and an orange phone became "aluminum can"),
   "box" vs *cardboard / plastic / food box*, "bottle" vs *water / glass / beer bottle*, "paper" vs *book / notebook*,
   "bag" vs *plastic / hand / school bag*. Near-synonyms split the score; class-agnostic NMS keeps only the top one,
   so the winner flipped between frames.
3. The detector's box score was used as a naming confidence, with no top-1 vs top-2 margin check
   (bottle vs can was never flagged as ambiguous).
4. A name stayed "proven" by the best score it EVER had on the track - that maximum never decayed, so one early
   wrong 0.45 kept the name valid for the life of the track.
5. "Very close to the camera" alone blocked naming (a size rule).
6. No background class: crops of a hand, face or wall were forced into the nearest object label.

**Fix - separate stages**
* **Detector** (YOLO-World / YOLO11n + ByteTrack): locates and tracks regions; its label is kept as *raw detector label* only.
* **Crop classifier** (`ai/identify.py`): OpenAI **CLIP ViT-B/32** zero-shot over the taxonomy labels (2 prompt templates per
  synonym, best prompt per label) plus 10 explicit background classes (hand, fingers, face, person, wall, floor, bed sheet,
  ceiling, curtain, blur). Crops are letter-boxed (not centre-cropped) to 224 px.
  * too small (< 28 px), cut off by the frame edge, or blurred -> **LOW VISIBILITY** (no name)
  * background wins / background >= 0.50 -> **UNKNOWN OBJECT**; best < 0.40 -> UNKNOWN; best - second < 0.15 -> UNKNOWN (ambiguous)
  * a close but sharp, fully visible object is named normally (size never changes the category)
* **Track identity**: only observations from the last 3 s count, weighted with a 1 s half-life; a name needs >= 2 clear views
  and >= 65 % of the weighted evidence, otherwise UNKNOWN OBJECT. An early wrong label is out-voted within seconds.
* **Waste classifier**: the final name -> category -> waste status (`ai/taxonomy.py`); LOW / UNKNOWN -> UNCERTAIN.
  Holding / carrying is decided separately by the action analyser.
* Settings: `config.IdentifyConfig` (model file, device, input size, min_prob, margin, background_max, min_crop_px,
  classify_every_s, max_crops_per_frame, window / half-life / min views / share). `SCAI_CLASSIFIER=none` falls back to the
  detector label with the same fusion rules.
* The AI Test Lab table shows, per object: track ID, final label, identity (NAMED / UNKNOWN / LOW_VISIBILITY), classifier label
  and score, raw detector label and score, category, waste status, visibility and the reason.

**Model setup (local only - no frames leave the laptop)**

| File | Official source | Licence | Notes |
|---|---|---|---|
| `weights/clip/ViT-B-32.pt` (354 MB) | openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt | OpenAI CLIP (MIT) | SHA-256 verified = 40d36571...950af; already downloaded by Ultralytics for YOLO-World |
| `clip` Python package | github.com/ultralytics/CLIP (installed by Ultralytics) | AGPL-3.0 (same as Ultralytics, already a dependency) | loads the local file, works offline |

SigLIP was considered but would need a new package (open_clip / transformers) and another 400-800 MB download; CLIP was
already installed, verified and works offline, so it was used.

**Measured CPU performance (this laptop, no CUDA, 1 Dec 2026)**
* CLIP load from the local file 5.7 s; text prompts encoded once (9 s), then cached in `models/cache/`.
* CLIP image encoding: 148 ms (1 crop), 114 ms/crop (2), 93 ms/crop (4) - so it runs in a background thread, at most every
  0.6 s per track and <= 2 crops per frame.
* Live 25 s headless run: **5.3 FPS**, detector + identification **181 ms**/frame (p95 250 ms).
  Inside the AI Test Lab page: **4.8 FPS**, 267 ms/frame (the dashboard shares the CPU).

**Actual test results**
* Automated: 98 tests pass. `tests/test_identification.py` covers bottle vs phone, can vs headphones, paper vs book, wrapper vs
  background, hand occlusion, close / blurred / cut-off / tiny crops, ambiguous -> UNKNOWN, label stabilisation and recovery
  from an early wrong label, and waste status separate from identity (scripted classifier double), plus two real-model tests.
* Real CLIP on real crops from earlier webcam evidence on this laptop:

  | Physical object | Old detector label | CLIP result | Verdict |
  |---|---|---|---|
  | plastic water bottle held in hand (25 Nov 21:34) | "cup" (COCO) | plastic bottle 0.84 -> NAMED | correct |
  | pillow (25 Nov 22:21) | pillow | pillow 0.54 -> NAMED | correct |
  | phone held in hand (25 Nov 22:21) | "aluminum can" (YOLO-World) | best 0.25 -> UNKNOWN OBJECT | no false waste name (not named either) |
  | blank wall patch | - | background -> UNKNOWN | correct |
  | dark sticker-covered handheld device (26 Nov 01:10) | "mobile phone" | remote 0.60 -> NAMED | ground truth unknown |
* Live webcam check (1 Dec): only a person was in view (P-001, 0.88) - **no physical objects were presented**, so the object
  checklist is **untested** live with the new stage. The window / wall were not falsely labelled.

**Not supported / untested**: apart from the plastic bottle and pillow above, none of the 16 checklist objects has been
physically tested with the new stage. CLIP is a general web-trained model; crumpled paper, wrappers, peels and food scraps on
a campus floor are expected to be weaker than bottles. To add custom training data: photograph the real items (>= 150
instances per class; varied floors, lighting and distances), label boxes in YOLO format, then run
`python -m training.prepare_dataset`, `python -m training.train` and `python -m training.evaluate`
(see `training/ANNOTATION_GUIDE.md`); the trained model is used by the `custom` detector mode.

## 6a. Incident workflow (no automatic student assignment)

1. The AI raises an incident → **Awaiting verification**. The person is shown as
   **Unknown Student – P-00x**, USN *Not available*.
2. The admin watches the evidence and clicks **Confirm incident** or **Reject incident**.
   Confirming does **not** identify anyone; the incident moves to *Confirmed – Unknown Student*.
3. Only if the admin has identified the person themselves (photo + college records), they
   **manually associate** a student. In this demo the choice is limited to the fictional records.
4. Only then can a **DEMONSTRATION** fine + PDF receipt be generated; the receipt cites the
   evidence folder. The fine appears in that student's portal.

The database enforces steps 3–4 with triggers, so the UI cannot skip them.

## 6b. Scenario test results

Results are recorded in the **AI Test Lab** (table `test_runs`), scored automatically from what the
pipeline logged during the recording window. Recorded so far on the development laptop:

| # | Scenario | Result |
|---|---|---|
| 1 | Person enters the camera view | not yet recorded |
| 2 | Person walks past a bottle | not yet recorded |
| 3 | Person picks up a bottle | not yet recorded |
| 4 | Person drops a bottle | not yet recorded |
| 5 | Person drops a bottle and walks away | not yet recorded |
| 6 | Bottle stationary, nobody nearby | **PASS** (25 Nov 2026: bottle W-001 in 143/143 frames, no person, no event) |

Also recorded live (not a scripted scenario run): 25 Nov 2026 21:34 – a real hand-held plastic water bottle was carried by P-001 for 2.6 s, lowered and left view → incident `INC-20261125-213423-30552B` (UNCERTAIN) with person photo, object photo and clip. The COCO model named the bottle "cup" (wrong name, correct waste type).

## 7. Limitations (be honest in the viva)

* **Open-vocabulary names can be confidently wrong.** Observed live on 25 Nov 2026: YOLO-World
  labelled white headphones "drink can" (0.26, now shown as UNKNOWN by the 0.30 rule) and a phone
  with an orange case "aluminum can" (**0.61**, above any sensible threshold). Thresholds and label
  voting reduce this but cannot remove it; only a custom model trained on campus objects can.
* **False "unknown person" incidents (fixed).** The first version of the rule raised 7 UNCERTAIN
  incidents in 30 minutes for a phone held in the hand. The rule now ignores any object that has been
  inside a person's box (held / on the lap) and needs ≥ 3 s of stillness. Those 7 incidents are still
  in the database awaiting review (nothing was deleted); reject them in Incident Management.
* With a desk-height laptop webcam the "ground zone" (bottom 45 % of the frame) includes people's
  laps and hands; a camera mounted higher, looking at the floor, fits the problem much better.
* YOLO-World on this CPU runs at ~6–7 FPS; fast drops can be missed (→ UNCERTAIN). Use `coco` mode
  (~12 FPS) for bottle-only demos, a smaller `WORLD_IMGSZ`, or a GPU.
* The standard COCO model provides `bottle` and `cup` only; **paper, wrappers, food packaging and generic litter
  are not detected** in `coco` mode, and need YOLO-World or a custom model.
* The action module is a **rule-based baseline**, not a learned action-recognition model. It can
  miss drops (object hidden in the hand, falls out of view, very fast motion at ~10 FPS) and can
  flag placing an object down as littering — which is why every incident needs human review.
* The "ground zone" is a fixed fraction of the frame, not a calibrated floor plane.
* A laptop webcam has a narrow field of view and low height; objects often fall out of view
  (→ `UNCERTAIN`).
* ByteTrack IDs break on long occlusions; association confidence drops in crowds.
* Single camera, CPU-only, local SQLite – a demonstration, not a production deployment.

## 8. Future improvements

* Train and publish the custom waste detector (TACO + own campus photos).
* Learned temporal model (e.g. pose keypoints + GRU / video transformer) trained on staged clips.
* Floor-plane calibration (homography) and multi-camera tracking.
* Privacy: automatic face/body blurring in saved evidence; retention policy that auto-deletes evidence.
* Role-based admin accounts with 2FA; HTTPS if ever deployed beyond localhost.

## 9. Ethics & safety

No facial recognition · no real students · no real fines · administrator approval required ·
evidence and recordings stay in local folders (`evidence/`, git-ignored) · receipts watermarked
DEMONSTRATION ONLY · the Streamlit server binds to `localhost` only.
