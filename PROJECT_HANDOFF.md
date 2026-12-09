# Smart Campus AI: handoff (read this first on a new laptop)

Start here when you open the project on another laptop, or start a new Claude chat on it.
It says what the project is, where every file lives, how to run it without a fast laptop,
and what has been tested. It was written on 9 December 2026.

> **To Claude on a new laptop:** read this file, then `README.md`, `docs/VIVA_GUIDE.md`
> and `matlab/Smart_Campus_AI_Test_Report.md`. Those four files hold the full context.
> The standing rules are in section 6. Do not invent test results, and do not commit or push without asking.

---

## 1. What the project is

**Smart Campus AI: Waste Detection and Violation Management System** is an AIML college project at BNMIT, Bengaluru.
A camera detects people and waste objects and tracks them. When it sees a *possible* littering action, it saves local evidence.
An administrator then verifies the incident and can issue **demonstration** fines to **fictional** students.

- DEMONSTRATION ONLY: no real fines, no facial recognition, fictional students only.
- Evidence stays on the local machine and is never uploaded.
- Fines need admin approval.

There are **two versions** of the same idea:

| Version | Where | Runs with | Needs a fast laptop? |
|---|---|---|---|
| **MATLAB** (one file) | `matlab/Smart_Campus_AI.m` | MATLAB desktop **or MATLAB Online in a browser** | **No**, with MATLAB Online (it runs on MathWorks servers) |
| **Python / Streamlit** | `app.py` plus the `ai/`, `services/`, `dashboards/`, `database/` folders | Python 3.11 and a webcam | Yes. It needs PyTorch, YOLO, and about 3 GB of packages |

## 2. Run it on any laptop: easiest way (MATLAB Online, no install)

1. Open <https://matlab.mathworks.com> in a browser and sign in with your MathWorks account.
2. Your **MATLAB Drive** already has everything:
   - `Smart_Campus_AI.m`
   - `models/onnx/` with both ONNX models and their class CSVs
   - `test_images/` with 16 photos and earlier results folders
3. In the Command Window, run:
   ```matlab
   Smart_Campus_AI('selftest')                       % expect: 32 passed, 0 failed
   Smart_Campus_AI                                    % opens the app (model loads in about 15-25 s)
   Smart_Campus_AI('detect','test_images','onnx-world')   % batch detection; writes test_images/results_onnx-world/
   ```
   The backends are `onnx-world` (campus model), `onnx-coco` and `yolov4-coco`.

MATLAB Online has **no webcam**, so Live Monitoring will not work there. Use "Detect on an image file" in the app instead.

**If MATLAB Drive is ever empty,** copy these files into it:
- `matlab/Smart_Campus_AI.m`
- `matlab/models/onnx/*` (see section 3)
- `matlab/test_images/*`

## 3. File map

```
PROJECT_HANDOFF.md                 this file
README.md                          full description of the Python version (features, install, demo logins)
DEMO_GUIDE.md                      how to run the demo
docs/VIVA_GUIDE.md                 technical audit and viva questions/answers
docs/Smart_Campus_AI_Viva_Answers.pdf   the same viva answers as a PDF

matlab/Smart_Campus_AI.m           THE MATLAB APP: one file, about 3000 lines, all features
matlab/README_MATLAB.md            how to run the MATLAB version
matlab/Smart_Campus_AI_Test_Report.md   real test results from MATLAB Online (8 Dec 2026)
matlab/test_images/                16 public Wikimedia photos plus SOURCES.json (licences)
matlab/models/onnx/                ONNX models used by the MATLAB app:
    yolov8s_worldv2_campus_480.onnx  (+ _classes.csv)   open-vocabulary campus model, 48 MB
    yolo11n_coco_640.onnx            (+ _classes.csv)   COCO model, 10 MB

app.py, config.py, cli.py          Python app entry, settings, CLI
ai/ services/ dashboards/ database/ camera/ training/ tests/   Python source
dist/SmartCampusAI_ALL_CODE.txt    all Python code in one text file (for copy-paste)
```

Not in git (too big or private), so they exist only on the original laptop:
- `venv/` (recreate it with `pip install -r requirements.txt`)
- `weights/clip/ViT-B-32.pt` (338 MB, downloads automatically)
- `models/sam2.1_t.pt` and `yolo11n.pt` (download automatically)
- `data/`, `evidence/`, `receipts/`, `logs/`

## 4. MATLAB version: what works (tested for real in MATLAB Online, R2026b)

- **Self-test:** 32/32 passed, including fine safety: the only route to a fine is admin approval plus a manually linked fictional student.
- **Detection on 16 real photos:**
  - `onnx-world`: 51 detections, about 85-95 ms per image after the first call.
  - `onnx-coco`: 40 detections.
  - `yolov4-coco`: 28 detections.
  - **Correct examples:** bottle 0.86, drink can 0.88, dustbins, people, phones, laptops.
  - **Known misses:** paper ball, foil wrapper and banana peel were not found. A paper cup was called "drink can". `yolov4` called the paper ball "bed 0.30".
- **GUI:** all 9 sections open, image detection draws real boxes, and closing the app leaves nothing running.
- **NOT tested:**
  - live webcam (MATLAB Online has none)
  - evidence video clips
  - the GUI approve/fine flow on a real incident

Bugs fixed during testing:
1. The ONNX import hung when an old `+package` folder existed, so the import now runs in a temp folder.
2. The model now preloads at startup.
3. The title showed "bottle₂", so it now uses `Interpreter none`.
4. The `detect` command was documented.

## 5. Python version: how to run (needs a decent laptop)

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m database.seed
streamlit run app.py
```
Demo logins are in `README.md`, section 4. Run the tests with `pytest`.

## 6. Rules to keep (the student's own instructions)

- Never fake detections or invent accuracy, datasets or test results. Only call a test passed if it was actually run.
- No facial recognition. Fictional students only. Fines are DEMONSTRATION ONLY and need admin approval.
- Keep webcam evidence local and never upload it.
- Do **not** commit or push to GitHub without asking first.
- The MATLAB version must stay a single `.m` file and must not need Python or a browser, apart from MATLAB Online itself.

## 7. Git

- Repository: `github.com/skvg2458i-tech/Smart-Campus-AI` (**public**)
- Working branch: `feature/action-recognition-disposal-identification`, which is 3 commits ahead of `main`.
- To get it on a new laptop:
  ```powershell
  git clone https://github.com/skvg2458i-tech/Smart-Campus-AI.git
  cd Smart-Campus-AI
  git checkout feature/action-recognition-disposal-identification
  ```
