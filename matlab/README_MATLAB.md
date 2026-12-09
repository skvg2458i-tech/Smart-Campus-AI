# Smart Campus AI — MATLAB edition

The whole application is in **one file**: `Smart_Campus_AI.m`. It is a desktop app built with uifigure. It needs no browser, no Streamlit and no Python.
DEMONSTRATION ONLY: the students are fictional, there are no real fines, no facial recognition is used, and evidence stays on this computer.

> **Testing status (honest):** run in **MATLAB Online R2026b** on 8 Dec 2026 (no webcam there).
> Self-test 32/32 passed; all 3 detector backends ran on 16 public test images; the GUI opened and every
> section was clicked through. The **live webcam loop has NOT been tested** - see `Smart_Campus_AI_Test_Report.md`.
> Run `Smart_Campus_AI('selftest')` first. It prints PASS/FAIL for each check. If anything fails, that is the first thing to fix.

## 1. Requirements

| Needed for | Product / support package (install from MATLAB **Add-Ons**) |
|---|---|
| GUI, data, self test | MATLAB **R2023b or newer** recommended (uifigure, `exportapp`, `matchpairs`) |
| Webcam | **MATLAB Support Package for USB Webcams** |
| Project's own detector (recommended) | **Deep Learning Toolbox** + **Deep Learning Toolbox Converter for ONNX Model Format** |
| Fallback detector | **Computer Vision Toolbox** + **Computer Vision Toolbox Model for YOLO v4 Object Detection** |
| Optional | Image Processing Toolbox (`imresize`; a built-in fallback is used without it). Computer Vision Toolbox also adds text labels burned into the evidence images (`insertText`). |

## 2. Run it

1. Keep the folder layout:
   - `smart ai detection/matlab/Smart_Campus_AI.m`
   - `smart ai detection/models/onnx/*.onnx` and `*_classes.csv`

   The app looks for models in `matlab/models/onnx` first, then in `../models/onnx`. You can change this under **System Settings → ONNX model folder**.
2. In MATLAB:
   ```matlab
   cd('C:\Users\DELL\Desktop\smart ai detection\matlab')
   Smart_Campus_AI('selftest')   % logic tests, no camera needed
   Smart_Campus_AI('detect', 'test_images', 'onnx-world')   % real detector on a folder of images
   Smart_Campus_AI               % opens the application (loads the detector at start-up, ~15-35 s)
   ```
3. **Administrator sign-in** is in the sidebar. The demo password is `admin@123`; only its SHA-256 hash is stored. Approving, rejecting, linking students, issuing fines and saving settings require this sign-in.
4. Data is saved to `matlab/SmartCampusAI_data/smart_campus_ai_data.mat` after every change. It is written to a temporary file first and then renamed over the old one. Evidence is saved under `SmartCampusAI_data/evidence/`, receipts under `receipts/` and CSV/PDF exports under `reports/`. Restarting the app never wipes this data.

## 3. Webcam

- Install the USB Webcams support package.
- Close Zoom, Teams and the Camera app, and allow camera access in *Windows Settings → Privacy → Camera*.
- Choose a camera under **System Settings → Webcam**; `(default)` uses the first one.
- Frames are captured by a `timer` (`BusyMode = 'drop'`), so the GUI stays responsive.
- **Stop monitoring** and closing the window both stop and delete the timer and release the camera.

## 4. Models (how the weights reach MATLAB)

Both `.onnx` files are the **project's own Ultralytics models**, exported from the Python project with `model.export(format="onnx")`:

| File | Model | Input | Output | Classes |
|---|---|---|---|---|
| `yolov8s_worldv2_campus_480.onnx` | YOLO-World v2-S with the project's 96-prompt campus vocabulary built in | 1×3×480×480 | 1×100×4725 | `*_classes.csv` (96 rows: model label → taxonomy entry → waste category) |
| `yolo11n_coco_640.onnx` | YOLO11n, COCO | 1×3×640×640 | 1×84×8400 | 80 COCO classes; only those in the taxonomy are used |

The MATLAB decoding is the same one I checked in Python against the original `.pt` models (same detections, scores within about 0.01):

- **Preprocessing:** letterbox the frame to a square with grey 114 padding, then RGB/255.
- **Output rows:** rows 1–4 are cx, cy, w, h; the remaining rows are class scores, which already have the sigmoid applied.
- **Filtering:** confidence threshold, then NMS at IoU 0.5. NMS is class-agnostic for YOLO-World.

To re-export, for example after training a custom model, run in the Python project:
```python
from ultralytics import YOLO
YOLO("models/yolo11n.pt").export(format="onnx", imgsz=640, opset=12, simplify=True)
```
Then write a `<name>_classes.csv` with the columns `index,model_label,entry,category`.

Detector order with **System Settings → Detector backend = auto**:
1. ONNX YOLO-World
2. ONNX YOLO11n
3. MATLAB's pretrained `tiny-yolov4-coco`. This is a **different model** that only knows COCO classes: no paper, wrapper, can or dustbin.
4. If none is available, the camera still runs but **nothing is detected**. No detections are ever made up.

## 5. What was converted

| Python project | MATLAB edition |
|---|---|
| Streamlit dashboards | uifigure app with a dark navy theme, sidebar and 9 sections: Overview, Live Monitoring, Object Detection, Incidents, Evidence, Students, Fines, Analytics, Settings |
| YOLO-World / YOLO11n (Ultralytics) | The same weights via ONNX → `importNetworkFromONNX`, with letterbox, decode and NMS written in this file |
| ByteTrack | ByteTrack-**style** tracker written here: high/low score stages, IoU cost, `matchpairs` assignment, constant-velocity prediction, 3 s lost buffer. People and objects are never matched to each other. |
| TrackIdentity (time-decayed label voting) | Same rules: 3 s window, 1 s half-life, ≥2 clear views, ≥65% share. Small, edge-cut or blurred crops count as LOW VISIBILITY. |
| Action state machine | Ported: detected → held → carried → released → falling → on ground → suspected / uncertain / unknown person → awaiting review. It also covers picked up, self-corrected, cleaned by another person, proper disposal (through the bin opening, or coming to rest inside the bin), unverified disposal (vanished at the bin front), occlusion handling and inheriting a new track ID during a fall. |
| Dustbin and ground zones | Detected bins (remembered for 120 s), plus dustbin zones and the ground polygon you set in Settings |
| Evidence recorder | In-memory ring buffer of about 10 s. Each event saves `pre_event.jpg`, `release.jpg`, `ground.jpg`, `post_event.jpg`, `person.jpg`, `object.jpg`, `clip.mp4` and `metadata.json`. |
| SQLite + triggers | MAT-file tables. The trigger rules are enforced in code (`scai_fine_block_reason`, `scai_issue_fine`, and admin-only locked status changes). |
| Fines and receipts (ReportLab) | Fines are allowed only for an Approved SUSPECTED_LITTERING incident with a manually linked student. There is one fine per incident, never for disposal, self-correction, cleanup, unknown person or uncertain events. The PDF receipt is watermarked "DEMONSTRATION ONLY". |
| Analytics | Category, outcome, daily and weekly charts computed from the stored records, with CSV export and PDF export (`exportapp`) |
| pytest scenarios | `Smart_Campus_AI('selftest')`: 32 checks covering holding, slow lowering, carrying, dropping, self-correction, cleanup, bin disposal, passing a bin, object already on the ground, leaving view while holding, two people, no re-assignment to a later arrival, no duplicate incident, unknown person, fine rules (incl. open / interrupted observation), decode/NMS, letterbox, tracker and persistence |

## 6. What was NOT converted, and why

| Feature | Reason | Effect |
|---|---|---|
| **MediaPipe hand landmarks** | MediaPipe has no MATLAB version. Its `.task` model is a TFLite bundle that MATLAB cannot import directly. | People are linked to an object by **body box and moving together**, which is weaker than a hand. Such events are therefore **UNCERTAIN** (never fineable) by default. *Settings → Treat body-box association as sufficient* allows SUSPECTED_LITTERING, but it is less safe and off by default. |
| **CLIP ViT-B/32 crop classifier** | CLIP's image and text towers and tokenizer would each need their own ONNX export and a re-implemented tokenizer. This was not done. | The object name comes from the detector label plus track voting, not from a second-opinion classifier. |
| SAM2 segmentation, the pose model, the Test Lab and the training scripts | They are not part of the live pipeline, or they are Python-only tooling. | Not available. Train in Python and export to ONNX (section 4). |
| Official ByteTrack (Kalman filter) | Re-implemented in a simpler form | IDs may switch more often in crowded scenes. |
| Student portal and logins | The spec asked for one admin GUI | The student view is the Student Management table. |

## 7. Limitations

- **Live webcam not tested.** Detection was measured on still images only (see the test report). No accuracy figure is claimed: 16 images is a smoke test, not a benchmark.
- `importNetworkFromONNX` writes a `+<model>` package into the current folder; the app therefore imports into a fresh temp folder (re-importing over an existing package stalled in MATLAB Online).
- Accuracy is limited by the pretrained models. There is **no custom-trained waste model** and no waste dataset in this project.
- CPU speed depends on the machine. YOLO-World at 480 px is the slower model; lower *Monitoring period* or switch to `onnx-coco` if the FPS is low.
- Tracking IDs are temporary and anonymous. The system **never identifies a person**; an administrator links a student by hand after checking the evidence.
- Evidence and data are stored locally, unencrypted.
