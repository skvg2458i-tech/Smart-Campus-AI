# Smart Campus AI (MATLAB edition): test report

**File tested:** `matlab/Smart_Campus_AI.m` (one file, uifigure desktop app)
**Where:** MATLAB Online, R2026b Update 2 (`26.2.0.3468271`), in Chrome, on 8 December 2026
**Machine:** 16 vCPU Intel Xeon Platinum 8488C, about 124 GB RAM, **no GPU** (`canUseGPU` = 0), **no webcam**

**How to read this report:**
- **PASS** means I ran it and saw the result myself.
- **NOT TESTED** means it was not run, with the reason.
- Nothing in this report is estimated or invented.

---

## 1. Summary

| Area | Result |
|---|---|
| Logic self-test | **32 passed, 0 failed** (run 3 times, including on the final file) |
| Real AI detection on still images | **Working.** All 3 backends load and detect, and the scores are real model output. |
| GUI | **Working.** It opens, all 9 sections render, and "Detect on an image file" draws real boxes. |
| Live webcam monitoring | **NOT TESTED.** MATLAB Online has no camera. The missing-camera error is handled cleanly. |
| Littering / pickup / disposal from video | **Tested only with synthetic tracks** in the self-test, never with real video. |
| Fine safety | **PASS** (self-test). No route to a fine was found other than: admin approval of a SUSPECTED_LITTERING incident, plus a manually linked fictional student. |
| Bugs found and fixed during this run | 4 (section 12) |

---

## 2. Test environment and inputs

**Models.** I uploaded the project's own ONNX exports to MATLAB Drive and checked them by SHA-256 after reassembly in MATLAB:

| Model | Bytes | SHA-256 matches the local file |
|---|---|---|
| `yolov8s_worldv2_campus_480.onnx` | 50,412,591 | yes (`e0bce246…`) |
| `yolo11n_coco_640.onnx` | 10,741,396 | yes (`29c56a69…`) |

MATLAB's own `tiny-yolov4-coco` came from the Computer Vision Toolbox support package.

**Images.** There are 16 public Wikimedia Commons photos in `matlab/test_images`; sources and licences are in `SOURCES.json`. I wrote the ground truth below by looking at each photo myself. No labelled dataset was used.

| Image | What is really in it |
|---|---|
| bottle_2 | plastic water bottle, plastic carrier bag, card sign, part of a person (leg/shoe) |
| can_1 | soda can |
| can_2 | crushed can |
| cup_1, cup_2 | paper coffee cups |
| dustbin_1, dustbin_2 | street litter bins |
| food_1 | banana peel on the ground, 2 people |
| food_2 | runners, many paper cups on the road |
| objects_1 | laptop, phone, mouse on a desk |
| objects_2 | laptop, phone in a hand, notebook |
| paper_1 | crumpled paper ball |
| person_bottle_1 | backlit person drinking from a bottle |
| person_bottle_2 | truck with water bottles, people |
| wrapper_1 | foil wrapper in leaves |
| wrapper_2 | wrappers in a mesh bin |

**How detection was run:** `Smart_Campus_AI('detect','test_images',<backend>)`.
- This entry point calls the **same functions the live monitor uses**: `scai_detect`, then `scai_tracker_update`, then `scai_identity_apply`.
- Each image is fed 3 times, like a still camera.
- It writes annotated JPGs and `detections.csv` to `test_images/results_<backend>/` in MATLAB Drive.

---

## 3. Source audit (feature status)

| Feature | Status | Evidence |
|---|---|---|
| uifigure GUI, 9 sections | WORKING | Opened and clicked through (section 4) |
| Detector load: ONNX YOLO-World | WORKING | Loads in 24.2 s from the command line; loads at app start-up |
| Detector load: ONNX YOLO11n | WORKING | Loads in 16.5 s |
| Detector load: tiny-YOLOv4 | WORKING | Loads, 28 detections on 16 images |
| Letterbox / decode / NMS | WORKING | Boxes line up on the annotated images; the self-test checks geometry and NMS |
| Detect on an image file (GUI) | WORKING | `bottle_2.jpg` → 5 boxes in the GUI |
| Detect on one webcam frame (GUI) | NOT TESTED | No camera; the alert "No webcams have been detected" is shown, with no crash |
| Live monitoring loop (timer + webcam) | NOT TESTED | No camera. Start shows a clear error; no timer is left behind |
| Tracker (ByteTrack-style) | WORKING (synthetic + still images) | Self-test checks 13/16/18; stable IDs on still images |
| Track-label voting / low visibility | WORKING | Edge-cut objects become "unknown object" (by design; section 6) |
| Action state machine | WORKING on synthetic tracks only | Self-test checks 1–17 |
| Hand-based association (MediaPipe) | NOT IMPLEMENTED | No MediaPipe in MATLAB; body-box association is used instead, so events are UNCERTAIN by default |
| CLIP crop classifier | NOT IMPLEMENTED | Not converted |
| Evidence clips / images | NOT TESTED | They need a live event, and a live event needs a camera |
| Incident review, approve, reject, link student | PARTIALLY TESTED | Screens render; the rules are tested in the self-test; no real incident existed to click |
| Fine issue / receipt PDF / CSV exports | PARTIALLY TESTED | Screen renders; the rules are tested; no fine was issued through the GUI |
| Analytics charts | WORKING (empty data) | Renders "no data yet" from the stored records |
| Settings page | WORKING | Renders all settings |
| MAT-file persistence | WORKING | Self-test "data persists across save / load" |
| Clean close (timer / figure released) | PASS | After closing: `timerfindall` = 0, figures = 0 |

---

## 4. MATLAB execution tests (GUI)

| Step | Result |
|---|---|
| `Smart_Campus_AI` launches | PASS. The window opened, and the call returned after **35.3 s** (including loading YOLO-World). |
| Overview / Live / Object Detection / Incidents / Evidence / Students / Fines / Analytics / Settings | PASS. Every section renders, and the table headers are complete. |
| Object Detection → backend label | PASS. "onnx-world (ready). Project model yolov8s_worldv2_campus_480.onnx (96 classes)" |
| Detect on an image file → `bottle_2.jpg` | PASS. 5 detections drawn: plastic bottle 0.86, paper packaging 0.48, person 0.41, shoe 0.37, book 0.35. 2996 ms for the first call (warm-up). |
| Detect on one webcam frame | Handled: alert "Webcam not available", no crash |
| Live monitoring → Start | Handled: alert "Could not open the webcam" with fix-up hints; status "webcam error" |
| Close window | PASS. 0 timers and 0 figures left |
| Freeze / crash | One freeze was found and fixed (bug 1, section 12) |

---

## 5. Webcam

**NOT TESTED.** `webcamlist` is empty in MATLAB Online, so no live frame was ever processed. This means the following are **unverified**:
- FPS, the timer loop and per-frame latency;
- evidence recording on a live event;
- the real-time littering, pickup and disposal paths.

The manual procedure is in section 14.

---

## 6. AI detection results (real model output, MATLAB)

**What the columns mean:**
- *Label* is the model's own label with its score.
- → shows the label after track voting.
- *(dropped)* means the box scored below the tracker's new-track threshold (`trackNew`), so the pipeline ignores it.
- *unknown object* means the crop was too small, touched the frame edge, or was blurred. This is the intended low-visibility rule; the model's label is still shown on the box.

### 6a. YOLO-World v2-S, campus vocabulary (default backend)

Load time 24.15 s; 51 detections. Per image: first call 2653 ms (warm-up), then about 85–95 ms; mean 290 ms including warm-up.

| Image | Main detections (box `[x1 y1 x2 y2]` and track ID in `detections.csv`) | Correct? |
|---|---|---|
| bottle_2 | bottle 0.86 → plastic bottle (#1, box [606 394 776 690]); paper bag 0.48 → paper packaging (#2); person 0.41 (#3); shoe 0.37; book 0.35 (the card sign) | Bottle ✔, bag ✔ (named "paper"), sign ✘ (called book) |
| can_1 | drink can 0.88 → aluminum can | ✔ |
| can_2 | food packaging 0.57 | ✘ (crushed can) |
| cup_1 | drink can 0.94 → aluminum can; desk 0.35 → unknown | ✘ (paper cup called a can, with high confidence) |
| cup_2 | cup 0.39 → plastic cup; desk 0.19 (dropped) | ◐ object ✔, but category plastic instead of paper |
| dustbin_1 | garbage bin 0.45 → dustbin; paper bag 0.29 | ✔ bin |
| dustbin_2 | waste bin 0.69 → dustbin; person 0.16 (dropped) | ✔ |
| food_1 | person 0.93, person 0.89 | People ✔, **banana peel missed** ✘ |
| food_2 | several persons; tin can 0.68 | People ✔, paper cups ✘ (one called tin can) |
| objects_1 | laptop 0.94, desk 0.85, smartphone 0.79 → mobile phone, headphones 0.61 | ✔ (laptop and desk shown as unknown: edge-cut) |
| objects_2 | smartphone 0.90 → mobile phone, laptop 0.90, person 0.83, smartphone 0.29 | ✔ |
| paper_1 | nothing | ✘ missed |
| person_bottle_1 | person 0.76 | Person ✔, bottle ✘ |
| person_bottle_2 | persons 0.75 / 0.65 / 0.53; drink can 0.45 / 0.34 / 0.16 | People ✔, water bottles called cans ✘ |
| wrapper_1 | nothing | ✘ missed |
| wrapper_2 | paper bag 0.21, desk 0.18 (both dropped) | ✘ |

### 6b. YOLO11n COCO

Load time 16.53 s; 40 detections. First call 795 ms, then about 58–152 ms; mean 119 ms.

| Image | Detections | Correct? |
|---|---|---|
| bottle_2 | bottle 0.96, person 0.84, book 0.65 | Bottle ✔ |
| person_bottle_2 | persons 0.72 / 0.67 / 0.39; bottle 0.29 / 0.28 / 0.20 | ✔ (low scores) |
| food_1, food_2, person_bottle_1 | people only (0.77–0.93) | People ✔, waste ✘ |
| objects_1 / objects_2 | mouse 0.98, laptop 0.89, cell phone 0.52 / laptop 0.88, person 0.64, cell phone 0.47 | ✔ |
| cup_1, cup_2 | dining table 0.30 / 0.24 | Cups ✘ |
| can_1, can_2, dustbin_1, paper_1, wrapper_1, wrapper_2 | nothing | ✘. COCO has no can, paper, wrapper or bin class. Any other COCO labels (vase, kite, car, parking meter) are dropped on purpose because they are not in the campus taxonomy. |

### 6c. MATLAB tiny-YOLOv4 COCO (fallback; a different model)

28 detections. First call 1836 ms, then about 28–53 ms; mean 176 ms.

| Image | Detections |
|---|---|
| bottle_2 | bottle 0.82 |
| food_1 / food_2 | persons |
| objects_1 | cell phone 0.78, keyboard 0.55, mouse 0.94 |
| objects_2 | laptop 0.37 |
| person_bottle_2 | persons; bottle 0.19 (dropped) |
| paper_1 | **bed 0.30 (false positive)** |

This model is clearly the weakest of the three.

### 6d. Are the predictions genuine?

Yes. All four checks below point the same way:
1. The scores differ by backend and by image, and the YOLO-World bottle score (0.86) matches the Python run of the original `.pt` model (0.85).
2. Boxes land on the right pixels in the annotated images.
3. Wrong answers are reported as they came out (cup → "drink can" 0.94).
4. Images with nothing recognisable produce **0 detections**, not filler.

There is no code path that makes up a detection: `scai_detect` returns an empty list if no detector is ready.

The MATLAB YOLO-World results are not identical to the Python reference, and I did not resolve why. For example, can_2 gave food packaging 0.57 in MATLAB but book 0.56 in Python. A likely cause is that the MATLAB model runs at 480 px with the campus vocabulary baked in, while the Python reference used the `.pt` model.

### 6e. Classes that are unsupported or unreliable (honest)

| Class | Result |
|---|---|
| Paper waste, wrappers, food waste (banana peel) | **Not detected** in any test image by any backend |
| Cups | Detected only by YOLO-World, and mislabelled as "drink can" in one of the two images |
| Dustbins | YOLO-World only (2/2). The COCO models have no bin class. |
| Person, bottle, can (upright), phone, laptop | Reliable in these images |

16 photos is a **smoke test, not an accuracy benchmark**. No accuracy percentage is claimed.

---

## 7. Real-world scenario tests

**None of the 10 scenarios was performed with a person in front of a camera.** In the table:
- *PASS (synthetic)* means the scenario passed in the self-test: the same state machine was fed with programmed box trajectories at 15 FPS.
- The physical test procedure for each scenario is in section 14.

| # | Scenario | Expected | Self-test result | Physical test |
|---|---|---|---|---|
| 1 | Holding an object | No event (OBJECT_HELD) | PASS (synthetic): "holding a bottle 10 s gives no event" | NOT TESTED |
| 2 | Carrying while walking | No event (OBJECT_CARRIED) | PASS (synthetic) | NOT TESTED |
| 3 | Drop on the floor | One event; **UNCERTAIN by default** (body-box association only) | PASS (synthetic) | NOT TESTED |
| 4 | Pickup after a drop | SELF_CORRECTED, no fine | PASS (synthetic) | NOT TESTED |
| 5 | Cleanup by another person | CLEANED_BY_OTHER_PERSON | PASS (synthetic) | NOT TESTED |
| 6 | Dustbin disposal | PROPER disposal, no incident | PASS (synthetic) | NOT TESTED |
| 7 | Passing near a bin | Not a disposal | PASS (synthetic) | NOT TESTED |
| 8 | Object already on the ground | No event (drop not seen) | PASS (synthetic, new check) | NOT TESTED |
| 9 | Person leaves view holding the object | No event | PASS (synthetic, new check) | NOT TESTED |
| 10 | Multiple people | Exactly 1 event, for the person who dropped; never re-assigned to someone arriving later | PASS (synthetic, 2 new checks) | NOT TESTED |

---

## 8. Fine safety

**Rules enforced in code:** `scai_fine_block_reason` and `scai_issue_fine`. A fine needs **all** of the following:
- the status is Approved by a signed-in admin;
- the event type is SUSPECTED_LITTERING;
- the AI follow-up resolution is exactly UNRESOLVED;
- a student was linked by hand;
- no fine exists yet for that incident.

Each blocked case below was **checked in the self-test (PASS)**:

| Case | Blocked |
|---|---|
| Proper disposal / disposal record | ✔ |
| Self-correction (picked up again) | ✔ |
| Cleanup by another person | ✔ |
| Unknown person | ✔ |
| Uncertain event | ✔ |
| Not approved by admin | ✔ |
| No student linked | ✔ |
| Second fine for the same incident | ✔ |
| Correction window still open (OBSERVING) | ✔ (new) |
| Observation interrupted by Stop or a restart | ✔ (new) |
| Held / carried objects | ✔ (they never create an event, so there is nothing to approve) |

People are never identified automatically: the tracker produces anonymous P-xxx IDs only, and there is no face recognition. All students are fictional, and fines are labelled DEMONSTRATION ONLY.

**Consequence of the default setting.** Without hand tracking, a live drop becomes **UNCERTAIN**, which can never be fined. Under default settings, the live system therefore **cannot produce a fineable incident at all**. This is safe, but it means a fine demo needs *Settings → Treat body-box association as sufficient* to be switched on deliberately. That switch is less safe, and the app says so.

---

## 9. Output verification (sample real values)

All rows below are **AI predictions** from `test_images/results_onnx-world/detections.csv` in MATLAB Drive:

```
image       label           model_label  score  bbox_xyxy            track_id  pipeline_label
bottle_2    plastic bottle  bottle       0.86   [606 394 776 690]    1         plastic bottle
bottle_2    paper packaging paper bag    0.48   [178 25 594 632]     2         paper packaging
can_1       aluminum can    drink can    0.88   ...                  1         aluminum can
cup_1       aluminum can    drink can    0.94   ...                  1         aluminum can   <- wrong
```

**What is not an AI prediction:**
- The 5 students in Student Management are **fictional demo records** created by the app; they are not AI output.
- There were **no incidents, fines or evidence records** during this test, because no live event happened. The dashboard therefore correctly shows 0 everywhere.

---

## 10. Performance (measured, MATLAB Online, CPU only)

| Measure | onnx-world | onnx-coco | yolov4-coco |
|---|---|---|---|
| Model load (command line) | 24.15 s | 16.53 s (15.9 s in a fresh folder) | not timed |
| First detection (warm-up) | 2653 ms | 795 ms | 1836 ms |
| Steady detection per image | about 85–95 ms | about 58–152 ms | about 28–53 ms |
| Mean over 16 images (incl. warm-up) | 290 ms | 119 ms | 176 ms |

**Other measurements:**
- App start, including the YOLO-World load: **35.3 s**.
- Memory: the whole MATLAB process (desktop + app + model) had RSS **4.3 GB** (peak 4.34 GB).
- GPU: none.

**Not measured:** live FPS and end-to-end frame latency, because there was no camera. Detection time alone suggests at most about 10 fps for YOLO-World on this CPU, but that is an **upper bound, not a measured FPS**.

---

## 11. Self-test output (final file)

```
32 passed, 0 failed
```

The 32 checks cover:
- holding, slow lowering, carrying, a fast drop (UNCERTAIN by default), self-correction, cleanup by another person;
- bin disposal, passing a bin, an object already on the ground, leaving the view while holding;
- no re-assignment to a later arrival, two people, no duplicate incident;
- tracker stability with 2 nearby objects plus 1 person;
- 10 fine-rule checks;
- decode/NMS, letterbox geometry, a moving-object tracker ID, and MAT persistence.

---

## 12. Bugs found and fixed in this session

| # | Bug | Effect | Fix | Verified |
|---|---|---|---|---|
| 1 | `importNetworkFromONNX` writes a `+<model>` package into the **current folder**. Importing again where that package already exists (here the MATLAB Drive folder) stalled: no progress after more than 40–90 s. | The GUI's "Load detector" froze the app, which needed Ctrl+C or a MATLAB restart. | The import now runs in a new empty `tempname` folder that is added to the path. The detector is also loaded once at app start-up. | App start-up loaded YOLO-World and returned in 35.3 s. The same import in a fresh folder took 15.9 s. |
| 2 | The detection title used the TeX interpreter. | `bottle_2.jpg` was shown as "bottle₂.jpg". | `'Interpreter','none'` | Code change; the self-test still passes |
| 3 | (Earlier in this session) An empty event list was compared with `[ev.state]`. | Self-test crash | `string({ev.state})` | Self-test passes |
| 4 | (Earlier) `drawnow` was called inside callbacks; the window was too large for the browser; table headers were missing. | Hang / off-screen UI / one header only | Removed `drawnow`; `WindowState='maximized'`; `setTable` helper | GUI screenshots |

**Known, not fixed:**
- In a narrow browser window the uifigure can be wider than the viewport. This is a MATLAB Online quirk, and it fits on a 1536 px wide window.
- Annotated images and CSVs are written next to the image folder.

---

## 13. Test table

| Component | Status | How verified |
|---|---|---|
| MATLAB GUI | **PASS** | Launched, all 9 sections, image detection drawn, clean close |
| Webcam | **NOT TESTED** | No camera in MATLAB Online; the error path works |
| Object detection | **PASS** (still images) | 3 backends × 16 images, real scores |
| Tracking | **PASS** (synthetic + still images) | Self-test (3 checks) plus stable IDs over 3 frames per image |
| Littering detection | **PASS (synthetic only)** | Self-test; never seen with real video |
| Pickup detection | **PASS (synthetic only)** | Self-test |
| Dustbin disposal | **PASS (synthetic only)** | Self-test. Bins are detected in real images by YOLO-World only. |
| Admin approval | **PARTIAL** | Rules tested; the GUI approve button was not exercised (no incident) |
| Fine management | **PASS (rules)** / not exercised in the GUI | 10 fine-rule checks |
| Data storage | **PASS** | Persistence self-test; data folder created |

---

## 14. Manual test procedure (for desktop MATLAB with a webcam)

**Setup.** Run each scenario in good light, with the camera about 2–3 m away, side-on, and the floor visible.

1. In MATLAB, run `Smart_Campus_AI('selftest')`, and expect 32/0.
2. Run `Smart_Campus_AI`, wait for "Detector: onnx-world", then open **Live AI Monitoring → Start**. Note the FPS shown.
3. **Hold** a plastic bottle for 10 s. Expect OBJECT_HELD and no incident.
4. **Walk** across the view with it. Expect OBJECT_CARRIED and no incident.
5. **Drop** it on the floor and step back. Expect one incident, UNCERTAIN (default). Check that the evidence folder has `pre_event.jpg`, `release.jpg`, `ground.jpg` and `clip.mp4`.
6. Drop it again, then **pick it up** within the correction window (default 60 s). Expect SELF_CORRECTED.
7. Drop it; a **second person** picks it up. Expect CLEANED_BY_OTHER_PERSON.
8. Put a bin in view and **throw the bottle into it**. Expect PROPER disposal and no incident.
9. **Walk past the bin** holding the bottle. Expect no disposal.
10. Place the bottle on the floor **before** pressing Start, then walk past. Expect no event.
11. Walk **out of view** holding the bottle. Expect no event.
12. **Two people**, and only one drops. Expect exactly 1 event, for that person's P-ID.
13. **Stop monitoring**, then close the window. Then run `timerfindall` and expect it to be empty. Restart the app and check that the incidents are still listed.

For each scenario, write down the result as PASS or FAIL with what was shown on screen.

---

## 15. What is incomplete

- Live webcam operation has **never been run**, so real-time behaviour, FPS and evidence clips are unverified.
- There is no hand tracking (MediaPipe) and no CLIP classifier in MATLAB. Person–object linking is by body box, so live drops are UNCERTAIN by default.
- Paper, wrappers and food waste were **not detected** in any test image, and cups were mislabelled. There is no custom-trained waste model.
- The GUI approve, link-student, issue-fine and PDF-receipt flow has not been clicked end-to-end, because no incident existed. Its rules are only covered by the self-test.
- Desktop (non-Online) MATLAB has not been tried.

---

## 16. Answers to the 10 questions

1. **Is the idea implemented?** Mostly. The full pipeline exists in one MATLAB file: detection → tracking → action state machine → incidents → admin review → demo fines, with the GUI. Hand tracking and CLIP were not converted.
2. **Is the AI genuinely detecting?** Yes. The real project models run through ONNX and give real, varied scores, including real mistakes. Nothing is hardcoded.
3. **Is the webcam giving real-time input?** **Not verified.** There was no camera in MATLAB Online. Only the error handling was tested.
4. **Are outputs correct?** Partly:
   - correct for people, bottles, upright cans, phones and laptops, and for bins with YOLO-World;
   - wrong or missing for paper, wrappers, banana peel and cups (one paper cup called "drink can" 0.94).
5. **Is littering identified?** In synthetic tests, yes: one event per drop, for the right person. With a real camera, it is untested. Even then it would be marked UNCERTAIN by default, because there are no hands.
6. **Is disposal recognised?** In synthetic tests, yes (bin opening or interior, and passing a bin is not counted). Real bins are detected only by YOLO-World. Not tested live.
7. **Are fines safe?** Yes, as far as the rules go. All 10 fine-rule checks pass, and a fine needs admin approval plus a manually linked fictional student. The default settings cannot produce a fineable live event at all.
8. **Can it be demonstrated confidently?** Some parts can, and some cannot:
   - **Can demo confidently:** the GUI, image detection on bottles, cans, phones and bins, the self-test, and the fine-safety rules.
   - **Cannot demo confidently yet:** live littering on a webcam, and detection of paper, wrappers or food waste.
9. **What is incomplete?** See section 15. The main gaps are live webcam testing, hand-level association, weak waste classes, and the end-to-end GUI fine flow.
10. **What to fix first?** Run section 14 on a laptop with desktop MATLAB and a webcam, and record the FPS and the result of each scenario. After that, the biggest accuracy gain would come from a waste-specific trained model (paper, wrappers, cups, food), exported to ONNX.
