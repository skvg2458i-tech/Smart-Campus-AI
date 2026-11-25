# Project Demonstration Guide (≈10 minutes)

## Before the demo
1. Close Zoom/Teams/Camera app (they lock the webcam).
2. `.\venv\Scripts\Activate.ps1` → `python -m pytest -q` (show all tests pass).
3. `streamlit run app.py` → browser opens `http://localhost:8501`.
4. Props: one empty **plastic bottle**. Place the laptop so the camera sees you from the waist
   up **and** some floor/desk area in the lower part of the frame. Good, even lighting.

## Script

| # | Step | What to say / show |
|---|---|---|
| 1 | Home page | Purpose, 4-stage pipeline, ethics box (no face recognition, fictional students, DEMO receipts) |
| 2 | Admin Console → sign in (`admin` / `admin@123`) | Access control: nothing visible before sign-in |
| 3 | Live Monitoring → **Start camera** | Person box + `P-001 person 0.87`, FPS, status line. Explain the IDs are temporary tracking IDs, not identities |
| 4 | Hold up the bottle | `W-001 plastic_bottle 0.62 \| STATIONARY` appears. Pick it up and move → `PICKED_UP by P-001`, then `CARRIED by P-001` |
| 5 | Put a bottle on the floor first, walk past it | **No incident** – it was never carried (proximity ≠ guilt) |
| 6 | Staged drop: carry the bottle across the view for ~2 s, drop it into the lower part of the frame, step away | Label turns `POSSIBLE_DROP` → `AWAITING_VERIFICATION`; "Incidents this session" increments; recent events list shows reasons |
| 7 | **Stop camera** | Camera light turns off |
| 8 | Incident Management → **View evidence** | Person photo (P-00x), waste photo (W-00x), full frame, ~6 s clip, reasons. Student shows **Unknown Student**, USN *Not available* |
| 9 | **Confirm incident** (with notes) | Confirming does not identify anyone – it moves to *Confirmed – Unknown Student* |
| 10 | **Manually associate** a fictional student → **Generate DEMO fine + receipt** | Explain the admin identifies the person themselves; the DB refuses a fine without confirmation + a linked student. PDF shows DEMONSTRATION ONLY and the evidence reference |
| 11 | Overview tab | KPIs and charts update |
| 12 | Student Portal → sign in with the chosen USN, PIN `1234` | Profile, fine history, incident details, download PDF, **Simulate payment** |
| 13 | Sign in as another student | Sees no fines (per-student access control) |
| 14 | Reject path (optional) | Reject an `UNCERTAIN` incident – no fine possible |

If the drop is not detected: the bottle probably fell out of view (→ `UNCERTAIN` after 2 s) or was
too small/blurred. Drop it closer to the camera, slower, onto a visible surface, and keep it in view
for ≥ 1 s after landing. Thresholds are in `config.py → ActionConfig` (e.g. lower `ground_zone`).

## AI Test Lab (before the demo)
Open **AI Test Lab** (sidebar), start the camera, pick a scenario, press **Start recording**, perform it.
The page scores PASS/FAIL from the real pipeline logs and stores it. Run all 6 scenarios once.

## Viva talking points
* **Why not just proximity?** It would blame bystanders. We require co-movement first, store the
  association as *possible* with a confidence, and require human verification.
* **Why UNCERTAIN?** Lost objects, items placed on tables, and crowded scenes are ambiguous; the
  system says so instead of guessing.
* **What can't it detect?** Paper/wrappers/packaging need the custom model (training pipeline in
  `training/`, annotation guide included).
* **Metrics**: mAP/precision/recall for the detector (`training/evaluate.py`); event-level
  precision/recall/F1 and false alarms/hour for actions using staged videos (`cli.py video`).
