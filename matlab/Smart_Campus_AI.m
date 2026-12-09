function Smart_Campus_AI(varargin)
%SMART_CAMPUS_AI  Smart Campus AI - Intelligent Waste Detection & Violation Management (MATLAB edition)
%
%   Smart_Campus_AI              opens the desktop application (uifigure GUI, no browser)
%   Smart_Campus_AI('selftest')  runs the built-in logic tests (no camera / no GUI needed)
%   Smart_Campus_AI('detect', folder, backend)  runs the real detector + tracker on every image
%                 of a folder and writes annotated images + detections.csv (backend: onnx-world,
%                 onnx-coco or yolov4-coco)
%
%   MATLAB conversion of the Python/Streamlit project. DEMONSTRATION ONLY: fictional students,
%   no real fines, no facial recognition, evidence stays on this computer.
%
%   WHAT RUNS WHERE (honest summary - details in the comments of each section)
%   * Detection : the project's REAL models exported to ONNX (YOLO-World v2-S with the 96-prompt
%                 campus vocabulary, or YOLO11n COCO) imported with importNetworkFromONNX
%                 (Deep Learning Toolbox + ONNX converter support package). Fallback: MATLAB's own
%                 pretrained tiny-YOLOv4 COCO detector (a DIFFERENT model, COCO classes only).
%                 If neither is available the camera still runs but NO detections are produced.
%   * Tracking  : ByteTrack-STYLE two-stage IoU tracker implemented in this file (not the official
%                 ByteTrack code).
%   * Actions   : port of the Python state machine (held -> carried -> released -> falling ->
%                 on ground / dustbin). MediaPipe hands are NOT available in MATLAB, so people are
%                 associated with objects by body box + co-movement; such events are UNCERTAIN
%                 (never fineable) unless Settings > "Treat body-box association as sufficient" is on.
%   * Naming    : the Python CLIP crop classifier is NOT converted; labels come from the detector
%                 with the same time-decayed track voting rules.
%
%   Requires R2023b or newer for the ONNX path (R2022a+ for the YOLOv4 fallback / GUI).

%{
==================== SETUP AND CONVERSION GUIDE (comment block, not code) ====================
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
%}

if nargin >= 1 && any(strcmpi(string(varargin{1}), ["selftest", "test"]))
    scai_selftest();
    return
end
if nargin >= 1 && strcmpi(string(varargin{1}), "detect")
    % Smart_Campus_AI('detect', imageFolder, backend)  - run the real detection pipeline on test images
    scai_detect_folder(fileparts(mfilename('fullpath')), varargin{2:end});
    return
end

% ===================================================================== state
rootDir = fileparts(mfilename('fullpath'));
cfg = scai_default_config(rootDir);
dbFile = fullfile(cfg.dataDir, 'smart_campus_ai_data.mat');
db = scai_load_db(dbFile, cfg);
cfg = db.settings;                               % saved settings win over defaults
% an observation cannot continue after a restart: its outcome is unknown (never fineable)
db.incidents.Resolution(db.incidents.Resolution == "OBSERVING") = "OBSERVATION_INTERRUPTED";
tax = scai_taxonomy();

rt = struct();                                   % runtime (not saved)
rt.cam = [];
rt.timer = [];
rt.running = false;
rt.det = struct('type', "none", 'status', "not loaded", 'classes', table(), 'message', "");
rt.tracker = scai_tracker_new();
rt.identity = scai_identity_new();
rt.refs = containers.Map('KeyType', 'char', 'ValueType', 'char');
rt.refCount = containers.Map('KeyType', 'char', 'ValueType', 'double');
rt.analyzer = scai_analyzer_new(cfg);
rt.ring = scai_ring_new();
rt.pending = struct('id', {}, 'folder', {}, 'tFrom', {}, 'tPost', {}, 'kind', {});
rt.t0 = tic;
rt.frames = 0;
rt.fpsTimes = [];
rt.lastLatency = 0;
rt.lastDets = scai_det_empty();
rt.lastIncidentT = -inf;
rt.sessionId = NaN;
rt.hImage = [];
rt.hText = gobjects(0);
rt.admin = false;

app = struct();                                  % GUI handles
app.sel = struct('incident', 0, 'fine', 0, 'student', 0, 'evidence', 0);

% ===================================================================== GUI
C = scai_colors();
app.fig = uifigure('Name', 'Smart Campus AI - MATLAB edition (DEMONSTRATION ONLY)', ...
    'Position', scai_fit_window([1400 840]), 'Color', C.bg, 'CloseRequestFcn', @(~, ~) onClose());
root = uigridlayout(app.fig, [1 2], 'ColumnWidth', {230, '1x'}, 'Padding', [0 0 0 0], ...
    'ColumnSpacing', 0, 'BackgroundColor', C.bg);
buildSidebar(root);
content = uigridlayout(root, [1 1], 'Padding', [16 14 16 14], 'BackgroundColor', C.bg);
content.Layout.Row = 1; content.Layout.Column = 2;
sections = ["Overview Dashboard", "Live AI Monitoring", "Object Detection", "Incident Management", ...
    "Evidence Gallery", "Student Management", "Fine Management", "Analytics and Reports", "System Settings"];
app.panels = gobjects(1, numel(sections));
for secIdx = 1:numel(sections)
    secPanel = uipanel(content, 'BorderType', 'none', 'BackgroundColor', C.bg, 'Visible', 'off');
    secPanel.Layout.Row = 1; secPanel.Layout.Column = 1;
    app.panels(secIdx) = secPanel;
end
buildOverview(app.panels(1));
buildLive(app.panels(2));
buildDetection(app.panels(3));
buildIncidents(app.panels(4));
buildEvidence(app.panels(5));
buildStudents(app.panels(6));
buildFines(app.panels(7));
buildAnalytics(app.panels(8));
buildSettings(app.panels(9));
showSection(1);
try, app.fig.WindowState = 'maximized'; catch, end   % fit the screen / MATLAB Online browser window
logEvent("system", "", "APP_STARTED", "");
% Load the detector once at start-up (15-25 s for the ONNX models), so Live Monitoring and the
% Object Detection page are ready without a long wait inside a button callback.
if string(cfg.detector) ~= "none"
    app.lblDet.Text = 'Detector: loading...'; drawnow;
    loadDetector(false);
    refreshDetection();
end

% ====================================================================================
%                                   NESTED FUNCTIONS (GUI)
% ====================================================================================

    function buildSidebar(parent)
        side = uigridlayout(parent, [16 1], 'RowHeight', [{58, 22}, repmat({38}, 1, 9), {'1x', 24, 24, 34, 40}], ...
            'Padding', [14 14 14 14], 'RowSpacing', 6, 'BackgroundColor', C.side);
        side.Layout.Row = 1; side.Layout.Column = 1;
        uilabel(side, 'Text', "♻ Smart Campus AI", 'FontSize', 19, 'FontWeight', 'bold', 'FontColor', C.cyan);
        uilabel(side, 'Text', "MATLAB edition · DEMO ONLY", 'FontSize', 11, 'FontColor', C.muted);
        icons = ["▣", "◉", "⌖", "⚑", "▤", "☺", "₹", "▥", "⚙"];
        names = ["Overview Dashboard", "Live AI Monitoring", "Object Detection", "Incident Management", ...
            "Evidence Gallery", "Student Management", "Fine Management", "Analytics and Reports", "System Settings"];
        app.nav = gobjects(1, 9);
        for i = 1:9
            b = uibutton(side, 'Text', "  " + icons(i) + "   " + names(i), 'HorizontalAlignment', 'left', ...
                'FontSize', 13, 'FontColor', C.text, 'BackgroundColor', C.side, ...
                'ButtonPushedFcn', @(~, ~) showSection(i));
            app.nav(i) = b;
        end
        uilabel(side, 'Text', '');
        lampRow = uigridlayout(side, [1 2], 'ColumnWidth', {18, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.side);
        app.lampCam = uilamp(lampRow, 'Color', C.off);
        app.lblCam = uilabel(lampRow, 'Text', 'Camera: stopped', 'FontColor', C.muted);
        lampRow2 = uigridlayout(side, [1 2], 'ColumnWidth', {18, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.side);
        app.lampDet = uilamp(lampRow2, 'Color', C.off);
        app.lblDet = uilabel(lampRow2, 'Text', 'Detector: not loaded', 'FontColor', C.muted);
        app.btnAdmin = uibutton(side, 'Text', 'Administrator sign-in', 'BackgroundColor', C.card, ...
            'FontColor', C.text, 'ButtonPushedFcn', @(~, ~) onAdmin());
        app.lblAdmin = uilabel(side, 'Text', 'Admin: signed out (review actions locked)', 'FontColor', C.muted, ...
            'WordWrap', 'on', 'FontSize', 11);
    end

    function showSection(k)
        for i = 1:numel(app.panels)
            app.panels(i).Visible = matlab.lang.OnOffSwitchState(i == k);
            if i == k
                app.nav(i).BackgroundColor = C.navActive; app.nav(i).FontColor = C.cyan;
            else
                app.nav(i).BackgroundColor = C.side; app.nav(i).FontColor = C.text;
            end
        end
        switch k
            case 1, refreshOverview();
            case 3, refreshDetection();
            case 4, refreshIncidents();
            case 5, refreshEvidence();
            case 6, refreshStudents();
            case 7, refreshFines();
            case 8, refreshAnalytics();
            case 9, refreshSettings();
        end
    end

    function g = header(parent, titleText, subText, nRows, rowHeights)
        g = uigridlayout(parent, [nRows 1], 'RowHeight', rowHeights, 'Padding', [0 0 0 0], ...
            'RowSpacing', 10, 'BackgroundColor', C.bg);
        h = uigridlayout(g, [2 1], 'RowHeight', {30, 20}, 'Padding', [0 0 0 0], 'RowSpacing', 0, 'BackgroundColor', C.bg);
        uilabel(h, 'Text', titleText, 'FontSize', 22, 'FontWeight', 'bold', 'FontColor', C.text);
        uilabel(h, 'Text', subText, 'FontColor', C.muted);
    end

    function lbl = card(parent, titleText, row, col)
        p = uipanel(parent, 'BackgroundColor', C.card, 'BorderType', 'line', 'HighlightColor', C.border);
        p.Layout.Row = row; p.Layout.Column = col;
        g = uigridlayout(p, [2 1], 'RowHeight', {18, '1x'}, 'Padding', [12 8 12 8], 'BackgroundColor', C.card);
        uilabel(g, 'Text', upper(titleText), 'FontSize', 10, 'FontColor', C.muted, 'FontWeight', 'bold');
        lbl = uilabel(g, 'Text', '0', 'FontSize', 24, 'FontWeight', 'bold', 'FontColor', C.cyan);
    end

    function b = btn(parent, txt, fcn, primary)
        if nargin < 4, primary = false; end
        if primary, bg = C.blue; else, bg = C.card; end
        b = uibutton(parent, 'Text', txt, 'BackgroundColor', bg, 'FontColor', C.text, 'ButtonPushedFcn', @(~, ~) fcn());
    end

    function styleAxes(ax)
        ax.Color = C.card; ax.XColor = C.muted; ax.YColor = C.muted; ax.GridColor = C.border;
        ax.Title.Color = C.text; ax.FontSize = 10; ax.Box = 'off';
    end

    % --------------------------------------------------------------- 1. Overview
    function buildOverview(p)
        g = header(p, "Overview Dashboard", "Live figures from this application's own data (no sample numbers). " + ...
            "DEMONSTRATION ONLY - fictional students, no real fines.", 4, {54, 96, 96, '1x'});
        r1 = uigridlayout(g, [1 4], 'Padding', [0 0 0 0], 'ColumnSpacing', 10, 'BackgroundColor', C.bg);
        app.kObjects = card(r1, "Objects detected (all sessions)", 1, 1);
        app.kSuspected = card(r1, "Suspected littering", 1, 2);
        app.kApproved = card(r1, "Approved incidents", 1, 3);
        app.kRejected = card(r1, "Rejected incidents", 1, 4);
        r2 = uigridlayout(g, [1 4], 'Padding', [0 0 0 0], 'ColumnSpacing', 10, 'BackgroundColor', C.bg);
        app.kDisposal = card(r2, "Proper waste disposals", 1, 1);
        app.kSelf = card(r2, "Self-corrections", 1, 2);
        app.kCleanup = card(r2, "Cleanups by others", 1, 3);
        app.kFines = card(r2, "Approved demo fines (INR)", 1, 4);
        app.tblRecent = uitable(g, 'ColumnName', {'Time', 'Kind', 'Object', 'Value', 'Person'}, ...
            'BackgroundColor', [C.card; C.card2], 'ForegroundColor', C.text, 'RowName', {});
    end

    function refreshOverview()
        s = scai_stats(db);
        app.kObjects.Text = sprintf('%d', s.objects);
        app.kSuspected.Text = sprintf('%d', s.suspected);
        app.kApproved.Text = sprintf('%d', s.approved);
        app.kRejected.Text = sprintf('%d', s.rejected);
        app.kDisposal.Text = sprintf('%d', s.disposals);
        app.kSelf.Text = sprintf('%d', s.selfCorrected);
        app.kCleanup.Text = sprintf('%d', s.cleanups);
        app.kFines.Text = sprintf('%.0f', s.fineTotal);
        ev = db.eventsLog;
        if height(ev) > 0
            ev = ev(max(1, height(ev) - 99):end, :);
            ev = flipud(ev);
            setTable(app.tblRecent, table(string(ev.Time, 'yyyy-MM-dd HH:mm:ss'), ev.Kind, ev.ObjectID, ev.Value, ev.PersonID, 'VariableNames', {'Time', 'Kind', 'Object', 'Value', 'Person'}));
        else
            setTable(app.tblRecent, table());
        end
    end

    % --------------------------------------------------------------- 2. Live monitoring
    function buildLive(p)
        g = header(p, "Live AI Monitoring", "Laptop webcam -> detector -> ByteTrack-style tracker -> action analysis. " + ...
            "Frames are processed locally; nothing is uploaded.", 3, {54, 40, '1x'});
        ctl = uigridlayout(g, [1 5], 'ColumnWidth', {150, 150, '1x', 180, 180}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.btnStart = btn(ctl, "▶  Start monitoring", @startMonitoring, true);
        app.btnStop = btn(ctl, "■  Stop monitoring", @stopMonitoring);
        app.btnStop.Enable = 'off';
        app.lblLive = uilabel(ctl, 'Text', 'Status: stopped', 'FontColor', C.muted);
        app.lblFps = uilabel(ctl, 'Text', 'FPS: -', 'FontColor', C.cyan, 'FontWeight', 'bold');
        app.lblLat = uilabel(ctl, 'Text', 'Detector: - ms', 'FontColor', C.cyan);
        body = uigridlayout(g, [1 2], 'ColumnWidth', {'2x', '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.axLive = uiaxes(body); styleAxes(app.axLive);
        app.axLive.XTick = []; app.axLive.YTick = []; title(app.axLive, 'Camera stopped');
        app.axLive.Toolbar.Visible = 'off'; disableDefaultInteractivity(app.axLive);
        right = uigridlayout(body, [2 1], 'RowHeight', {'1x', 120}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.tblLive = uitable(right, 'ColumnName', {'Track ID', 'Label', 'Category', 'Waste status', 'State', 'Conf', 'Visibility'}, ...
            'BackgroundColor', [C.card; C.card2], 'ForegroundColor', C.text, 'RowName', {});
        app.txtLive = uitextarea(right, 'Editable', 'off', 'BackgroundColor', C.card, 'FontColor', C.text, ...
            'Value', "Recent action events appear here.");
    end

    function startMonitoring()
        if rt.running, return; end
        app.lblLive.Text = 'Status: connecting to the webcam...'; drawnow limitrate;
        try
            if isempty(cfg.cameraName) || strlength(cfg.cameraName) == 0
                rt.cam = webcam();
            else
                rt.cam = webcam(char(cfg.cameraName));
            end
        catch err
            rt.cam = [];
            app.lblLive.Text = "Status: webcam error";
            uialert(app.fig, ["Could not open the webcam:", string(err.message), "", ...
                "Install 'MATLAB Support Package for USB Webcams' (Add-Ons), close other apps using the camera " + ...
                "(Zoom/Teams/Camera) and allow camera access in Windows privacy settings."], 'Webcam error');
            setLamp(app.lampCam, app.lblCam, false, "Camera: error");
            return
        end
        loadDetector();
        rt.tracker = scai_tracker_new();
        rt.identity = scai_identity_new();
        rt.refs = containers.Map('KeyType', 'char', 'ValueType', 'char');
        rt.refCount = containers.Map('KeyType', 'char', 'ValueType', 'double');
        rt.analyzer = scai_analyzer_new(cfg);
        rt.ring = scai_ring_new();
        rt.frames = 0; rt.fpsTimes = []; rt.t0 = tic;
        rt.sessionId = height(db.sessions) + 1;
        db.sessions(end + 1, :) = {rt.sessionId, datetime('now'), NaT, 0, 0, 0};
        cla(app.axLive); rt.hImage = []; rt.hText = gobjects(0);
        rt.running = true;
        rt.timer = timer('ExecutionMode', 'fixedSpacing', 'Period', cfg.periodSec, 'BusyMode', 'drop', ...
            'TimerFcn', @(~, ~) onTick(), 'ErrorFcn', @(~, e) onTimerError(e), 'Name', 'SmartCampusAI_monitor');
        start(rt.timer);
        app.btnStart.Enable = 'off'; app.btnStop.Enable = 'on';
        setLamp(app.lampCam, app.lblCam, true, "Camera: live");
        app.lblLive.Text = "Status: LIVE (" + rt.det.type + ")";
        logEvent("system", "", "MONITORING_STARTED", "");
    end

    function stopMonitoring()
        rt.running = false;
        if ~isempty(rt.timer) && isvalid(rt.timer)
            try, stop(rt.timer); catch, end
            try, delete(rt.timer); catch, end
        end
        rt.timer = [];
        finalizePending(true);
        markInterrupted();
        if ~isempty(rt.cam)
            try, delete(rt.cam); catch, end
        end
        rt.cam = [];
        if ~isnan(rt.sessionId) && rt.sessionId <= height(db.sessions)
            db.sessions.Ended(rt.sessionId) = datetime('now');
            db.sessions.Frames(rt.sessionId) = rt.frames;
        end
        saveDb();
        if isfield(app, 'btnStart') && isvalid(app.btnStart)
            app.btnStart.Enable = 'on'; app.btnStop.Enable = 'off';
            app.lblLive.Text = 'Status: stopped';
            setLamp(app.lampCam, app.lblCam, false, "Camera: stopped");
        end
        logEvent("system", "", "MONITORING_STOPPED", "");
    end

    function onTimerError(e)
        app.lblLive.Text = "Status: monitoring error - " + string(e.Data.message);
        stopMonitoring();
    end

    function onTick()
        if ~rt.running || isempty(rt.cam), return; end
        try
            frame = snapshot(rt.cam);
        catch err
            app.lblLive.Text = "Status: camera read failed - " + string(err.message);
            stopMonitoring();
            return
        end
        frame = scai_limit_width(frame, 960);
        t = toc(rt.t0);
        rt.frames = rt.frames + 1;
        rt.fpsTimes(end + 1) = t;
        rt.fpsTimes = rt.fpsTimes(max(1, end - 29):end);
        % ---- A. object recognition (localise + track + name)
        tic0 = tic;
        dets = scai_detect(rt.det, frame, cfg);
        rt.lastLatency = toc(tic0) * 1000;
        [rt.tracker, dets] = scai_tracker_update(rt.tracker, dets, t, cfg);
        [rt.identity, dets] = scai_identity_apply(rt.identity, dets, frame, t, cfg);
        dets = assignRefs(dets);
        rt.lastDets = dets;
        % ---- B. action recognition
        [rt.analyzer, events] = scai_analyzer_update(rt.analyzer, dets, t, size(frame), cfg);
        % ---- C. display + evidence ring buffer (memory only)
        annotated = scai_annotate(frame, dets, rt.analyzer, cfg);
        rt.ring = scai_ring_push(rt.ring, t, annotated, frame, cfg.bufferSec);
        drawLive(annotated, dets);
        % ---- D. events -> records
        for i = 1:numel(events)
            handleEvent(events(i), t);
        end
        finalizePending(false);
        if mod(rt.frames, 30) == 0
            db.sessions.Frames(rt.sessionId) = rt.frames;
            saveDb();
        end
    end

    function dets = assignRefs(dets)
        prefix = struct('person', 'P', 'waste', 'W', 'item', 'O', 'bin', 'B', 'unknown', 'U');
        for i = 1:numel(dets)
            if isnan(dets(i).trackId), continue; end
            key = sprintf('%s_%d', dets(i).kind, dets(i).trackId);
            if ~isKey(rt.refs, key)
                pf = prefix.(char(dets(i).kind));
                if isKey(rt.refCount, pf), n = rt.refCount(pf) + 1; else, n = 1; end
                rt.refCount(pf) = n;
                rt.refs(key) = sprintf('%s-%03d', pf, n);
            end
            dets(i).ref = string(rt.refs(key));
        end
        nObj = sum(~strcmp([dets.kind], "person"));
        if nObj > 0 && ~isnan(rt.sessionId)
            db.sessions.ObjectsDetected(rt.sessionId) = db.sessions.ObjectsDetected(rt.sessionId) + nObj;
        end
        nP = sum(strcmp([dets.kind], "person"));
        if nP > 0 && ~isnan(rt.sessionId)
            db.sessions.PersonDetections(rt.sessionId) = db.sessions.PersonDetections(rt.sessionId) + nP;
        end
    end

    function drawLive(img, dets)
        if ~isvalid(app.axLive), return; end
        if isempty(rt.hImage) || ~isvalid(rt.hImage)
            cla(app.axLive);
            rt.hImage = image(app.axLive, img);
            axis(app.axLive, 'image'); app.axLive.XTick = []; app.axLive.YTick = [];
        else
            rt.hImage.CData = img;
            app.axLive.XLim = [0.5 size(img, 2) + 0.5]; app.axLive.YLim = [0.5 size(img, 1) + 0.5];
        end
        delete(rt.hText(isvalid(rt.hText)));
        rt.hText = gobjects(0);
        st = rt.analyzer;
        for i = 1:numel(dets)
            d = dets(i);
            txt = scai_label_text(d, st);
            rt.hText(end + 1) = text(app.axLive, d.bbox(1), max(1, d.bbox(2) - 6), txt, 'Color', 'w', ...
                'FontSize', 9, 'BackgroundColor', scai_kind_color(d.kind) / 255, 'Margin', 1, ...
                'Interpreter', 'none', 'VerticalAlignment', 'bottom');
        end
        if numel(rt.fpsTimes) > 1
            fps = (numel(rt.fpsTimes) - 1) / max(eps, rt.fpsTimes(end) - rt.fpsTimes(1));
        else
            fps = 0;
        end
        title(app.axLive, sprintf('LIVE  |  %d person(s), %d object(s)  |  %s', sum(strcmp([dets.kind], "person")), ...
            sum(~strcmp([dets.kind], "person")), rt.det.type), 'Color', C.text);
        app.lblFps.Text = sprintf('FPS: %.1f', fps);
        app.lblLat.Text = sprintf('Detector: %.0f ms', rt.lastLatency);
        rows = cell(0, 7);
        for i = 1:numel(dets)
            d = dets(i);
            if d.kind == "person", continue; end
            o = scai_an_find(st, d.trackId);
            if o > 0, state = st.objects(o).state; else, state = ""; end
            ws = scai_waste_status(d.category, d.lowVis);
            if any(state == ["OBJECT_HELD", "OBJECT_CARRIED"]), ws = "IN USE (held - not litter)"; end
            if d.lowVis, vis = "LOW: " + d.visReason; else, vis = "OK"; end
            rows(end + 1, :) = {char(d.ref), char(d.label), char(d.category), char(ws), char(state), ...
                round(d.score, 2), char(vis)}; %#ok<AGROW>
        end
        app.tblLive.Data = rows;
        drawnow limitrate
    end

    function handleEvent(ev, t)
        logEvent(ev.state, ev.objRef, ev.state + " " + ev.resolution, ev.personRef);
        lines = [string(datetime('now', 'Format', 'HH:mm:ss')) + "  " + ev.state + " " + ...
            ev.objRef + " " + ev.label + " " + ev.resolution; string(app.txtLive.Value)];
        app.txtLive.Value = lines(1:min(end, 200));
        switch ev.state
            case "RESOLUTION"
                if strlength(ev.incidentId) > 0
                    applyResolution(ev.incidentId, ev.resolution, strjoin(ev.reasons, "; "));
                end
                if ev.resolution == "DISPOSED_IN_DUSTBIN"
                    recordDisposal(ev, t);
                end
            case {"DISPOSED_IN_DUSTBIN", "DISPOSAL_UNVERIFIED"}
                recordDisposal(ev, t);
            case {"SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"}
                if ev.kind == "item"
                    return                                   % phone/book dropped: logged, no incident
                end
                if t - rt.lastIncidentT < cfg.cooldownSec
                    return
                end
                rt.lastIncidentT = t;
                createIncident(ev, t);
        end
    end

    function createIncident(ev, t)
        id = "INC-" + string(datetime('now', 'Format', 'yyyyMMdd-HHmmss')) + "-" + upper(string(dec2hex(randi(2^20), 5)));
        folder = fullfile(cfg.evidenceDir, char(id));
        scai_write_event_evidence(folder, rt.ring, ev, t, cfg);
        if ev.state == "SUSPECTED_LITTERING", status = "Pending Review"; else, status = "Uncertain"; end
        db.incidents(end + 1, :) = {id, datetime('now'), ev.state, ev.label, ev.category, ev.personRef, ev.objRef, ...
            ev.assoc, ev.assocConf, ev.conf, status, "OBSERVING", strjoin(ev.reasons, " | "), string(folder), "", "", NaT, ""};
        rt.pending(end + 1) = struct('id', id, 'folder', string(folder), 'tFrom', ev.tRelease - cfg.preSec, ...
            'tPost', t + cfg.postSec, 'kind', "incident");
        idx = scai_an_find(rt.analyzer, ev.objId);
        if idx > 0, rt.analyzer.objects(idx).incidentId = id; end
        logEvent("incident", ev.objRef, "INCIDENT_CREATED " + id + " (" + ev.state + ")", ev.personRef);
        saveDb();
    end

    function recordDisposal(ev, t)
        if ev.kind == "item", return; end
        id = "DSP-" + string(datetime('now', 'Format', 'yyyyMMdd-HHmmss')) + "-" + ev.objRef;
        if any(db.disposals.DisposalID == id), return; end
        folder = fullfile(cfg.evidenceDir, 'disposals', char(id));
        scai_write_event_evidence(folder, rt.ring, ev, t, cfg);
        if ev.verified, st = "VERIFIED"; cls = "PROPER_WASTE_DISPOSAL"; else, st = "UNVERIFIED"; cls = "DISPOSAL_UNVERIFIED"; end
        db.disposals(end + 1, :) = {id, datetime('now'), st, cls, ev.method, ev.label, ev.category, ev.objRef, ...
            ev.personRef, ev.binRef, ev.isCleanup, ev.incidentId, string(folder)};
        rt.pending(end + 1) = struct('id', id, 'folder', string(folder), 'tFrom', ev.tRelease - cfg.preSec, ...
            'tPost', t + cfg.postSec, 'kind', "disposal");
        if ev.verified && strlength(ev.incidentId) > 0
            applyResolution(ev.incidentId, "DISPOSED_IN_DUSTBIN", "object later put into the dustbin (" + id + ")");
        end
        logEvent("disposal", ev.objRef, cls + " " + id, ev.personRef);
        saveDb();
    end

    function applyResolution(incId, res, notes)
        k = find(db.incidents.IncidentID == incId, 1);
        if isempty(k), return; end
        prev = db.incidents.Resolution(k);
        if res == "DISPOSED_IN_DUSTBIN" && any(prev == ["SELF_CORRECTED", "CLEANED_BY_OTHER_PERSON"])
            db.incidents.Notes(k) = db.incidents.Notes(k) + " | " + notes;   % keep who picked it up
        else
            db.incidents.Resolution(k) = res;
        end
        % reflect the AI observation in the status only while no administrator decision exists
        if any(db.incidents.Status(k) == ["Pending Review", "Uncertain"])
            switch res
                case "SELF_CORRECTED", db.incidents.Status(k) = "Self-Corrected";
                case "CLEANED_BY_OTHER_PERSON", db.incidents.Status(k) = "Cleaned by Another Person";
                case "DISPOSED_IN_DUSTBIN", db.incidents.Status(k) = "Properly Disposed";
            end
        end
        saveDb();
    end

    function finalizePending(force)
        if isempty(rt.pending), return; end
        t = toc(rt.t0);
        keep = true(1, numel(rt.pending));
        for i = 1:numel(rt.pending)
            if force || t >= rt.pending(i).tPost
                scai_write_post_evidence(rt.pending(i), rt.ring, cfg);
                keep(i) = false;
            end
        end
        rt.pending = rt.pending(keep);
    end

    % --------------------------------------------------------------- 3. Object detection
    function buildDetection(p)
        g = header(p, "Object Detection", "Detector backend, supported classes and a test on any image file.", 3, {54, 44, '1x'});
        ctl = uigridlayout(g, [1 4], 'ColumnWidth', {170, 200, 200, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        btn(ctl, "Load / reload detector", @() loadDetectorUI(), true);
        btn(ctl, "Detect on an image file...", @detectOnFile);
        btn(ctl, "Detect on one webcam frame", @detectOnSnapshot);
        app.lblDetInfo = uilabel(ctl, 'Text', 'Detector not loaded', 'FontColor', C.muted, 'WordWrap', 'on');
        body = uigridlayout(g, [1 2], 'ColumnWidth', {'1x', '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.axDet = uiaxes(body); styleAxes(app.axDet); app.axDet.XTick = []; app.axDet.YTick = [];
        title(app.axDet, 'No image tested yet');
        app.tblClasses = uitable(body, 'ColumnName', {'Object', 'Category', 'COCO class', 'Detectable now'}, ...
            'BackgroundColor', [C.card; C.card2], 'ForegroundColor', C.text, 'RowName', {});
    end

    function loadDetectorUI()
        loadDetector(true);
        refreshDetection();
    end

    function loadDetector(force)
        if nargin < 1, force = false; end
        if ~force && rt.det.type ~= "none" && rt.det.status == "ready", return; end
        app.lblDet.Text = 'Detector: loading...';
        rt.det = scai_init_detector(cfg, tax);
        setLamp(app.lampDet, app.lblDet, rt.det.status == "ready", "Detector: " + rt.det.type);
        if rt.det.status ~= "ready"
            uialert(app.fig, rt.det.message, 'Detector not available', 'Icon', 'warning');
        end
    end

    function refreshDetection()
        app.lblDetInfo.Text = "Backend: " + rt.det.type + " (" + rt.det.status + "). " + rt.det.message;
        supported = scai_supported_entries(rt.det, tax);
        app.tblClasses.Data = table(tax.Name, tax.Category, tax.Coco, supported, ...
            'VariableNames', {'Object', 'Category', 'COCO_class', 'Detectable_now'});
    end

    function detectOnFile()
        [f, pth] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp', 'Images'}, 'Choose an image');
        figure(app.fig);
        if isequal(f, 0), return; end
        try
            img = imread(fullfile(pth, f));
        catch err
            uialert(app.fig, string(err.message), 'Cannot read image'); return
        end
        showDetections(img, string(f));
    end

    function detectOnSnapshot()
        try
            if ~isempty(rt.cam)
                img = snapshot(rt.cam);
            else
                cam = webcam(); img = snapshot(cam); delete(cam);
            end
        catch err
            uialert(app.fig, ["Webcam not available:", string(err.message)], 'Webcam'); return
        end
        showDetections(img, "webcam frame");
    end

    function showDetections(img, name)
        if size(img, 3) == 1, img = repmat(img, 1, 1, 3); end
        img = scai_limit_width(img, 960);
        loadDetector();
        if rt.det.status ~= "ready"
            imshowSafe(app.axDet, img); title(app.axDet, 'No detector available - nothing detected'); return
        end
        t0 = tic; dets = scai_detect(rt.det, img, cfg); ms = toc(t0) * 1000;
        for i = 1:numel(dets), dets(i).ref = "#" + i; end
        imshowSafe(app.axDet, scai_annotate(img, dets, scai_analyzer_new(cfg), cfg));
        for i = 1:numel(dets)
            text(app.axDet, dets(i).bbox(1), dets(i).bbox(2) - 4, sprintf('%s %.2f', dets(i).label, dets(i).score), ...
                'Color', 'w', 'BackgroundColor', scai_kind_color(dets(i).kind) / 255, 'FontSize', 9, ...
                'Interpreter', 'none', 'VerticalAlignment', 'bottom');
        end
        title(app.axDet, sprintf('%s: %d detection(s) in %.0f ms', name, numel(dets), ms), 'Color', C.text, 'Interpreter', 'none');
    end

    function imshowSafe(ax, img)
        cla(ax); image(ax, img); axis(ax, 'image'); ax.XTick = []; ax.YTick = [];
    end

    % --------------------------------------------------------------- 4. Incidents
    function buildIncidents(p)
        g = header(p, "Incident Management", "Suspected events wait for an administrator. Approving does NOT identify " + ...
            "anyone - link a student only after you have verified the person yourself.", 3, {54, 40, '1x'});
        ctl = uigridlayout(g, [1 7], 'ColumnWidth', {120, 130, 130, 130, 190, 140, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        btn(ctl, "View Evidence", @viewIncidentEvidence, true);
        btn(ctl, "Approve Incident", @() reviewIncident("Approved"));
        btn(ctl, "Reject Incident", @() reviewIncident("Rejected"));
        btn(ctl, "Mark Uncertain", @() reviewIncident("Uncertain"));
        app.ddStudent = uidropdown(ctl, 'Items', {'(select student)'}, 'BackgroundColor', C.card, 'FontColor', C.text);
        btn(ctl, "Link student", @linkStudent);
        app.lblIncSel = uilabel(ctl, 'Text', 'Select an incident row', 'FontColor', C.muted);
        body = uigridlayout(g, [1 2], 'ColumnWidth', {'3x', '2x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.tblInc = uitable(body, 'RowName', {}, 'BackgroundColor', [C.card; C.card2], 'ForegroundColor', C.text, ...
            'CellSelectionCallback', @(~, e) onIncidentSelected(e));
        right = uigridlayout(body, [2 1], 'RowHeight', {'1x', 170}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.axInc = uiaxes(right); styleAxes(app.axInc); app.axInc.XTick = []; app.axInc.YTick = [];
        title(app.axInc, 'Evidence preview');
        app.txtInc = uitextarea(right, 'Editable', 'off', 'BackgroundColor', C.card, 'FontColor', C.text);
    end

    function refreshIncidents()
        T = db.incidents;
        app.ddStudent.Items = [{'(select student)'}, cellstr(db.students.StudentID + " - " + db.students.Name)'];
        if height(T) == 0
            setTable(app.tblInc, table()); app.lblIncSel.Text = 'No incidents yet'; return
        end
        setTable(app.tblInc, table(T.IncidentID, string(T.DateTime, 'yyyy-MM-dd HH:mm'), T.EventType, T.WasteLabel, ...
            T.PersonTrackID, round(T.Confidence, 2), T.Status, T.Resolution, T.StudentID, ...
            'VariableNames', {'Incident', 'Time', 'Event', 'Waste', 'Person_ID', 'Conf', 'Status', 'AI_follow_up', 'Student'}));
    end

    function onIncidentSelected(e)
        if isempty(e.Indices), return; end
        app.sel.incident = e.Indices(1, 1);
        k = app.sel.incident;
        if k > height(db.incidents), return; end
        inc = db.incidents(k, :);
        [stName, ~] = studentDisplay(inc.StudentID);
        app.lblIncSel.Text = "Selected " + inc.IncidentID;
        app.txtInc.Value = ["Incident: " + inc.IncidentID; "Event: " + inc.EventType + "   Status: " + inc.Status; ...
            "Waste: " + inc.WasteLabel + " (" + inc.WasteCategory + ")"; ...
            "Tracking IDs: person " + scai_or(inc.PersonTrackID, "unknown") + ", object " + inc.ObjectTrackID + ...
            " (temporary, anonymous)"; "Association: " + scai_or(inc.Association, "none") + ...
            sprintf(' (%.2f)', inc.AssociationConf); "Student: " + stName; "AI follow-up: " + inc.Resolution; ...
            "Why: " + inc.Reasons; "Fine check: " + scai_or(scai_fine_block_reason(inc, db), "a demo fine may be issued")];
        showEvidenceImage(app.axInc, inc.EvidenceDir, ["ground.jpg", "release.jpg", "pre_event.jpg"]);
    end

    function [name, usn] = studentDisplay(sid)
        if strlength(sid) == 0
            name = "Unknown Student"; usn = "Not available"; return
        end
        k = find(db.students.StudentID == sid, 1);
        if isempty(k), name = "?"; usn = sid; else, name = db.students.Name(k); usn = sid; end
    end

    function ok = requireAdmin()
        ok = rt.admin;
        if ~ok
            uialert(app.fig, 'Only an administrator can do this. Use "Administrator sign-in" in the sidebar.', ...
                'Administrator required', 'Icon', 'warning');
        end
    end

    function reviewIncident(newStatus)
        k = app.sel.incident;
        if k < 1 || k > height(db.incidents)
            uialert(app.fig, 'Select an incident first.', 'Incident'); return
        end
        if ~requireAdmin(), return; end
        cur = db.incidents.Status(k);
        if any(cur == ["Approved", "Rejected"]) && db.incidents.StudentID(k) ~= "" && any(db.fines.IncidentID == db.incidents.IncidentID(k))
            uialert(app.fig, 'This incident already has a fine and can no longer change.', 'Locked'); return
        end
        if newStatus == "Uncertain" && cur ~= "Pending Review"
            uialert(app.fig, 'Only a Pending Review incident can be marked uncertain.', 'Incident'); return
        end
        if any(newStatus == ["Approved", "Rejected"]) && ~any(cur == ["Pending Review", "Uncertain", ...
                "Self-Corrected", "Cleaned by Another Person", "Properly Disposed"])
            uialert(app.fig, "The incident is already " + cur + ".", 'Incident'); return
        end
        db.incidents.Status(k) = newStatus;
        db.incidents.ReviewedBy(k) = "admin";
        db.incidents.ReviewedAt(k) = datetime('now');
        logEvent("admin", db.incidents.ObjectTrackID(k), "INCIDENT_" + upper(newStatus) + " " + db.incidents.IncidentID(k), "");
        saveDb(); refreshIncidents();
    end

    function linkStudent()
        k = app.sel.incident;
        if k < 1 || k > height(db.incidents)
            uialert(app.fig, 'Select an incident first.', 'Incident'); return
        end
        if ~requireAdmin(), return; end
        if db.incidents.Status(k) ~= "Approved"
            uialert(app.fig, 'Approve the incident first. A student is linked only after the administrator has verified the evidence.', ...
                'Not approved'); return
        end
        if any(db.fines.IncidentID == db.incidents.IncidentID(k))
            uialert(app.fig, 'A fine was already issued; the student can no longer change.', 'Locked'); return
        end
        v = app.ddStudent.Value;
        if strcmp(v, '(select student)'), uialert(app.fig, 'Choose a student.', 'Student'); return; end
        sid = strtrim(extractBefore(string(v), " - "));
        sel = uiconfirm(app.fig, "Link " + string(v) + " to " + db.incidents.IncidentID(k) + "? Do this only if you " + ...
            "identified the person yourself from the evidence and college records.", 'Confirm manual association', ...
            'Options', {'Link student', 'Cancel'}, 'DefaultOption', 2);
        if ~strcmp(sel, 'Link student'), return; end
        db.incidents.StudentID(k) = sid;
        logEvent("admin", db.incidents.ObjectTrackID(k), "STUDENT_LINKED " + sid + " to " + db.incidents.IncidentID(k), "");
        saveDb(); refreshIncidents();
    end

    function viewIncidentEvidence()
        k = app.sel.incident;
        if k < 1 || k > height(db.incidents)
            uialert(app.fig, 'Select an incident first.', 'Incident'); return
        end
        app.sel.evidence = 0;
        showSection(5);
        idx = find(strcmp(app.lstEvid.ItemsData, char(db.incidents.IncidentID(k))), 1);
        if ~isempty(idx)
            app.lstEvid.Value = app.lstEvid.ItemsData(idx);
            onEvidenceSelected();
        end
    end

    % --------------------------------------------------------------- 5. Evidence gallery
    function buildEvidence(p)
        g = header(p, "Evidence Gallery", "Evidence packages saved locally for incidents and disposals. Missing files are reported, not fatal.", ...
            2, {54, '1x'});
        body = uigridlayout(g, [1 2], 'ColumnWidth', {300, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        left = uigridlayout(body, [2 1], 'RowHeight', {'1x', 150}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.lstEvid = uilistbox(left, 'Items', {}, 'BackgroundColor', C.card, 'FontColor', C.text, ...
            'ValueChangedFcn', @(~, ~) onEvidenceSelected());
        app.txtEvid = uitextarea(left, 'Editable', 'off', 'BackgroundColor', C.card, 'FontColor', C.text);
        right = uigridlayout(body, [2 1], 'RowHeight', {36, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        bar = uigridlayout(right, [1 3], 'ColumnWidth', {260, 160, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.ddEvidImg = uidropdown(bar, 'Items', {'ground.jpg', 'release.jpg', 'pre_event.jpg', 'post_event.jpg', ...
            'person.jpg', 'object.jpg'}, 'ValueChangedFcn', @(~, ~) onEvidenceSelected(), 'BackgroundColor', C.card, 'FontColor', C.text);
        btn(bar, "Play clip", @playClip, true);
        app.lblEvid = uilabel(bar, 'Text', '', 'FontColor', C.muted);
        app.axEvid = uiaxes(right); styleAxes(app.axEvid); app.axEvid.XTick = []; app.axEvid.YTick = [];
    end

    function refreshEvidence()
        ids = [db.incidents.IncidentID; db.disposals.DisposalID];
        labels = [db.incidents.IncidentID + "  " + db.incidents.EventType + "  [" + db.incidents.Status + "]"; ...
            db.disposals.DisposalID + "  " + db.disposals.Classification];
        if isempty(ids)
            app.lstEvid.Items = {'(no evidence yet)'}; app.lstEvid.ItemsData = {''}; return
        end
        app.lstEvid.Items = cellstr(labels)'; app.lstEvid.ItemsData = cellstr(ids)';
    end

    function [folder, info] = evidenceFor(id)
        folder = ""; info = "";
        k = find(db.incidents.IncidentID == id, 1);
        if ~isempty(k)
            r = db.incidents(k, :);
            folder = r.EvidenceDir;
            info = ["Incident " + r.IncidentID; string(r.DateTime); "Event: " + r.EventType; "Waste: " + r.WasteLabel + ...
                " (" + r.WasteCategory + ")"; "Tracking IDs: " + scai_or(r.PersonTrackID, "unknown") + " / " + r.ObjectTrackID; ...
                "Status: " + r.Status];
            return
        end
        k = find(db.disposals.DisposalID == id, 1);
        if ~isempty(k)
            r = db.disposals(k, :);
            folder = r.EvidenceDir;
            info = ["Disposal " + r.DisposalID; string(r.DateTime); r.Classification + " (" + r.Method + ")"; ...
                "Waste: " + r.WasteLabel; "Bin: " + r.BinRef; "Cleanup: " + string(r.IsCleanup)];
        end
    end

    function onEvidenceSelected()
        id = string(app.lstEvid.Value);
        if strlength(id) == 0, return; end
        [folder, info] = evidenceFor(id);
        app.txtEvid.Value = info;
        showEvidenceImage(app.axEvid, folder, string(app.ddEvidImg.Value));
    end

    function showEvidenceImage(ax, folder, names)
        cla(ax);
        for n = names
            f = fullfile(char(folder), char(n));
            if isfile(f)
                try
                    image(ax, imread(f)); axis(ax, 'image'); ax.XTick = []; ax.YTick = [];
                    title(ax, n, 'Color', C.text, 'Interpreter', 'none');
                    return
                catch
                end
            end
        end
        title(ax, "Evidence file not available (" + strjoin(names, ", ") + ")", 'Color', C.muted, 'Interpreter', 'none');
    end

    function playClip()
        id = string(app.lstEvid.Value);
        if strlength(id) == 0, return; end
        folder = evidenceFor(id);
        f = fullfile(char(folder), 'clip.mp4');
        if ~isfile(f), f = fullfile(char(folder), 'clip.avi'); end
        if ~isfile(f)
            uialert(app.fig, 'No clip for this item (it is written a few seconds after the event).', 'Clip'); return
        end
        try
            vr = VideoReader(f);
            while hasFrame(vr) && isvalid(app.axEvid)
                image(app.axEvid, readFrame(vr)); axis(app.axEvid, 'image'); app.axEvid.XTick = []; app.axEvid.YTick = [];
                drawnow limitrate; pause(1 / max(2, vr.FrameRate));
            end
        catch err
            uialert(app.fig, string(err.message), 'Cannot play clip');
        end
    end

    % --------------------------------------------------------------- 6. Students
    function buildStudents(p)
        g = header(p, "Student Management", "Five FICTIONAL demonstration students. Detected people are never matched " + ...
            "to students automatically.", 3, {54, '1x', 200});
        app.tblStu = uitable(g, 'RowName', {}, 'BackgroundColor', [C.card; C.card2], 'ForegroundColor', C.text, ...
            'CellSelectionCallback', @(~, e) onStudentSelected(e));
        app.tblStuFines = uitable(g, 'RowName', {}, 'BackgroundColor', [C.card; C.card2], 'ForegroundColor', C.text);
    end

    function refreshStudents()
        S = db.students;
        n = height(S); pending = zeros(n, 1); approvedTotal = zeros(n, 1); count = zeros(n, 1);
        for i = 1:n
            f = db.fines(db.fines.StudentID == S.StudentID(i), :);
            count(i) = height(f);
            pending(i) = sum(f.Amount(f.PaymentStatus == "UNPAID"));
            approvedTotal(i) = sum(f.Amount);
        end
        setTable(app.tblStu, table(S.StudentID, S.Name, S.Department, S.Year, S.Email, count, pending, approvedTotal, ...
            'VariableNames', {'Student_ID', 'Name', 'Department', 'Year', 'Email', 'Fines', 'Pending_INR', 'Total_approved_INR'}));
        setTable(app.tblStuFines, table());
    end

    function onStudentSelected(e)
        if isempty(e.Indices), return; end
        k = e.Indices(1, 1);
        sid = db.students.StudentID(k);
        f = db.fines(db.fines.StudentID == sid, :);
        if height(f) == 0
            setTable(app.tblStuFines, table("No fine history for " + sid, 'VariableNames', {'Fine_history'}));
        else
            setTable(app.tblStuFines, table(f.ReceiptNo, f.IncidentID, f.Amount, f.PaymentStatus, ...
                string(f.IssuedAt, 'yyyy-MM-dd HH:mm'), f.Label, 'VariableNames', {'Receipt', 'Incident', 'Amount_INR', ...
                'Payment', 'Issued', 'Label'}));
        end
    end

    % --------------------------------------------------------------- 7. Fines
    function buildFines(p)
        g = header(p, "Fine Management", "DEMONSTRATION ONLY. A fine needs an administrator-approved SUSPECTED_LITTERING " + ...
            "incident with a manually linked student - never for disposal, cleanup, self-correction, unknown or uncertain events.", ...
            3, {54, 40, '1x'});
        ctl = uigridlayout(g, [1 7], 'ColumnWidth', {300, 110, 150, 150, 150, 150, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.ddFineInc = uidropdown(ctl, 'Items', {'(approved incidents)'}, 'BackgroundColor', C.card, 'FontColor', C.text);
        app.spnAmount = uispinner(ctl, 'Limits', [cfg.fineMin cfg.fineMax], 'Value', cfg.fineAmount, 'Step', 50, ...
            'ValueDisplayFormat', '₹ %.0f');
        btn(ctl, "Generate DEMO fine", @generateFine, true);
        btn(ctl, "Mark paid (simulated)", @markPaid);
        btn(ctl, "Export receipt (PDF)", @exportReceipt);
        btn(ctl, "Export fines (CSV)", @() exportTable(db.fines, 'fines'));
        app.lblFine = uilabel(ctl, 'Text', '', 'FontColor', C.muted, 'WordWrap', 'on');
        app.tblFines = uitable(g, 'RowName', {}, 'BackgroundColor', [C.card; C.card2], 'ForegroundColor', C.text, ...
            'CellSelectionCallback', @(~, e) onFineSelected(e));
    end

    function refreshFines()
        T = db.incidents(db.incidents.Status == "Approved", :);
        if height(T) == 0
            app.ddFineInc.Items = {'(no approved incidents)'}; app.ddFineInc.ItemsData = {''};
        else
            labels = T.IncidentID + "  " + T.EventType + "  student: " + scai_or_vec(T.StudentID, "not linked");
            app.ddFineInc.Items = cellstr(labels)'; app.ddFineInc.ItemsData = cellstr(T.IncidentID)';
        end
        F = db.fines;
        if height(F) == 0
            setTable(app.tblFines, table("No demonstration fines issued yet", 'VariableNames', {'Fines'}));
        else
            setTable(app.tblFines, table(F.ReceiptNo, F.IncidentID, F.StudentID, F.Amount, F.PaymentStatus, ...
                string(F.IssuedAt, 'yyyy-MM-dd HH:mm'), F.Label, 'VariableNames', {'Receipt', 'Incident', 'Student', ...
                'Amount_INR', 'Payment', 'Issued', 'Label'}));
        end
    end

    function onFineSelected(e)
        if isempty(e.Indices), return; end
        app.sel.fine = e.Indices(1, 1);
    end

    function generateFine()
        if ~requireAdmin(), return; end
        id = string(app.ddFineInc.Value);
        if strlength(id) == 0, uialert(app.fig, 'There is no approved incident to fine.', 'Fine'); return; end
        [db, ok, msg, receipt] = scai_issue_fine(db, id, app.spnAmount.Value, "admin", cfg);
        if ~ok
            uialert(app.fig, "Fine refused by the backend rule: " + msg, 'Fine not allowed', 'Icon', 'warning');
            return
        end
        logEvent("fine", "", "FINE_ISSUED " + receipt + " for " + id, "");
        saveDb(); refreshFines();
        app.lblFine.Text = "Issued " + receipt + " (DEMONSTRATION ONLY)";
    end

    function markPaid()
        k = app.sel.fine;
        if k < 1 || k > height(db.fines), uialert(app.fig, 'Select a fine row first.', 'Fine'); return; end
        db.fines.PaymentStatus(k) = "PAID (SIMULATED)";
        db.fines.PaidAt(k) = datetime('now');
        logEvent("fine", "", "PAYMENT_SIMULATED " + db.fines.ReceiptNo(k), "");
        saveDb(); refreshFines();
    end

    function exportReceipt()
        k = app.sel.fine;
        if k < 1 || k > height(db.fines), uialert(app.fig, 'Select a fine row first.', 'Receipt'); return; end
        f = db.fines(k, :);
        inc = db.incidents(db.incidents.IncidentID == f.IncidentID, :);
        st = db.students(db.students.StudentID == f.StudentID, :);
        file = fullfile(cfg.dataDir, 'receipts', char(f.ReceiptNo + ".pdf"));
        try
            out = scai_write_receipt(f, inc, st, file);
            app.lblFine.Text = "Receipt saved: " + out;
            db.fines.ReceiptFile(k) = out; saveDb();
        catch err
            uialert(app.fig, string(err.message), 'Receipt export failed');
        end
    end

    % --------------------------------------------------------------- 8. Analytics
    function buildAnalytics(p)
        g = header(p, "Analytics and Reports", "Computed from the stored records only. Empty charts mean no data yet.", ...
            4, {54, 40, '1x', '1x'});
        ctl = uigridlayout(g, [1 4], 'ColumnWidth', {170, 170, 190, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        btn(ctl, "Refresh", @refreshAnalytics, true);
        btn(ctl, "Export report (CSV)", @exportReportCsv);
        btn(ctl, "Export dashboard (PDF)", @exportReportPdf);
        app.lblAna = uilabel(ctl, 'Text', '', 'FontColor', C.muted);
        r1 = uigridlayout(g, [1 2], 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.axCat = uiaxes(r1); styleAxes(app.axCat);
        app.axOutcome = uiaxes(r1); styleAxes(app.axOutcome);
        r2 = uigridlayout(g, [1 2], 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        app.axDaily = uiaxes(r2); styleAxes(app.axDaily);
        app.axWeekly = uiaxes(r2); styleAxes(app.axWeekly);
    end

    function refreshAnalytics()
        s = scai_stats(db);
        app.lblAna.Text = sprintf(['Objects %d · suspected %d · approved %d · rejected %d · disposals %d · ' ...
            'self-corrections %d · cleanups %d · approved fines ₹%.0f'], s.objects, s.suspected, s.approved, s.rejected, ...
            s.disposals, s.selfCorrected, s.cleanups, s.fineTotal);
        cla(app.axCat); cla(app.axOutcome); cla(app.axDaily); cla(app.axWeekly);
        cats = [db.incidents.WasteCategory; db.disposals.WasteCategory];
        if isempty(cats)
            title(app.axCat, 'Waste category distribution - no data yet');
        else
            [u, ~, j] = unique(cats); c = accumarray(j, 1);
            bar(app.axCat, categorical(u), c, 'FaceColor', C.cyan); title(app.axCat, 'Waste category distribution');
        end
        names = ["Suspected", "Uncertain/unknown", "Approved", "Rejected", "Self-corrected", "Cleaned up", "Proper disposal"];
        vals = [s.suspected, s.uncertain, s.approved, s.rejected, s.selfCorrected, s.cleanups, s.disposals];
        bar(app.axOutcome, categorical(names, names), vals, 'FaceColor', C.blue); title(app.axOutcome, 'Event outcomes');
        if height(db.incidents) == 0
            title(app.axDaily, 'Daily incidents - no data yet'); title(app.axWeekly, 'Weekly incidents - no data yet');
        else
            d = dateshift(db.incidents.DateTime, 'start', 'day');
            today = dateshift(datetime('now'), 'start', 'day');
            dayList = today - caldays(13:-1:0);
            counts = zeros(size(dayList));
            for i = 1:numel(dayList), counts(i) = sum(d == dayList(i)); end
            bar(app.axDaily, dayList, counts, 'FaceColor', C.cyan); title(app.axDaily, 'Daily incidents (last 14 days)');
            w = dateshift(db.incidents.DateTime, 'start', 'week');
            thisWeek = dateshift(datetime('now'), 'start', 'week');
            weekList = thisWeek - calweeks(7:-1:0);
            wc = zeros(size(weekList));
            for i = 1:numel(weekList), wc(i) = sum(w == weekList(i)); end
            bar(app.axWeekly, weekList, wc, 'FaceColor', C.blue); title(app.axWeekly, 'Weekly incidents (last 8 weeks)');
        end
    end

    function exportReportCsv()
        folder = fullfile(cfg.dataDir, 'reports');
        if ~isfolder(folder), mkdir(folder); end
        stamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
        writetable(db.incidents, fullfile(folder, ['incidents_' stamp '.csv']));
        writetable(db.fines, fullfile(folder, ['fines_' stamp '.csv']));
        writetable(db.disposals, fullfile(folder, ['disposals_' stamp '.csv']));
        s = scai_stats(db);
        writetable(struct2table(s), fullfile(folder, ['summary_' stamp '.csv']));
        app.lblAna.Text = "CSV report saved in " + string(folder);
    end

    function exportReportPdf()
        folder = fullfile(cfg.dataDir, 'reports');
        if ~isfolder(folder), mkdir(folder); end
        file = fullfile(folder, ['analytics_' char(datetime('now', 'Format', 'yyyyMMdd_HHmmss')) '.pdf']);
        try
            exportapp(app.fig, file);
            app.lblAna.Text = "PDF saved: " + string(file);
        catch err
            uialert(app.fig, ["PDF export needs R2020b+ (exportapp).", string(err.message)], 'Export failed');
        end
    end

    function exportTable(T, name)
        folder = fullfile(cfg.dataDir, 'reports');
        if ~isfolder(folder), mkdir(folder); end
        f = fullfile(folder, [name '_' char(datetime('now', 'Format', 'yyyyMMdd_HHmmss')) '.csv']);
        writetable(T, f);
        uialert(app.fig, "Saved " + string(f), 'Exported', 'Icon', 'success');
    end

    % --------------------------------------------------------------- 9. Settings
    function buildSettings(p)
        g = header(p, "System Settings", "Every setting below is used by the running code. Changes apply the next time monitoring starts.", ...
            3, {54, '1x', 44});
        f = uigridlayout(g, [12 3], 'ColumnWidth', {260, '1x', 160}, 'RowHeight', repmat({30}, 1, 12), ...
            'Padding', [0 0 0 0], 'RowSpacing', 8, 'BackgroundColor', C.bg);
        lab = @(t) uilabel(f, 'Text', t, 'FontColor', C.text);
        lab('Webcam');
        app.ddCam = uidropdown(f, 'Items', {'(default)'}, 'BackgroundColor', C.card, 'FontColor', C.text);
        btn(f, "Refresh camera list", @refreshCameras);
        lab('Detector backend');
        app.ddDet = uidropdown(f, 'Items', {'auto', 'onnx-world', 'onnx-coco', 'yolov4-coco', 'none'}, ...
            'BackgroundColor', C.card, 'FontColor', C.text);
        uilabel(f, 'Text', '');
        lab('ONNX model folder');
        app.edOnnx = uieditfield(f, 'text', 'BackgroundColor', C.card, 'FontColor', C.text);
        btn(f, "Browse...", @() browseFolder(app.edOnnx));
        lab('Detection confidence (box start)');
        app.spnConf = uispinner(f, 'Limits', [0.05 0.9], 'Step', 0.01, 'ValueDisplayFormat', '%.2f');
        uilabel(f, 'Text', '');
        lab('Naming confidence (label)');
        app.spnName = uispinner(f, 'Limits', [0.05 0.95], 'Step', 0.01, 'ValueDisplayFormat', '%.2f');
        uilabel(f, 'Text', '');
        lab('Correction window (s)');
        app.spnCorr = uispinner(f, 'Limits', [5 600], 'Step', 5);
        uilabel(f, 'Text', '');
        lab('Ground zone polygon (x,y fractions; x1 y1; x2 y2; ...)');
        app.edGround = uieditfield(f, 'text', 'BackgroundColor', C.card, 'FontColor', C.text);
        uilabel(f, 'Text', 'e.g. 0 0.55; 1 0.55; 1 1; 0 1', 'FontColor', C.muted);
        lab('Dustbin zones (x1 y1 x2 y2; ... fractions)');
        app.edBins = uieditfield(f, 'text', 'BackgroundColor', C.card, 'FontColor', C.text);
        uilabel(f, 'Text', 'empty = detected bins only', 'FontColor', C.muted);
        lab('Evidence folder');
        app.edEvid = uieditfield(f, 'text', 'BackgroundColor', C.card, 'FontColor', C.text);
        btn(f, "Browse...", @() browseFolder(app.edEvid));
        lab('Monitoring period (s between frames)');
        app.spnPeriod = uispinner(f, 'Limits', [0.02 2], 'Step', 0.01, 'ValueDisplayFormat', '%.2f');
        uilabel(f, 'Text', '');
        lab('Treat body-box association as sufficient');
        app.chkBody = uicheckbox(f, 'Text', 'Allow SUSPECTED_LITTERING without hand tracking (less safe)', 'FontColor', C.text);
        uilabel(f, 'Text', '');
        lab('Default demo fine (INR)');
        app.spnFineDef = uispinner(f, 'Limits', [cfg.fineMin cfg.fineMax], 'Step', 50);
        uilabel(f, 'Text', '');
        bar = uigridlayout(g, [1 3], 'ColumnWidth', {170, 170, '1x'}, 'Padding', [0 0 0 0], 'BackgroundColor', C.bg);
        btn(bar, "Save settings", @saveSettings, true);
        btn(bar, "Reset to defaults", @resetSettings);
        app.lblSet = uilabel(bar, 'Text', "Data file: " + string(dbFile), 'FontColor', C.muted);
    end

    function refreshSettings()
        app.ddDet.Value = char(cfg.detector);
        app.edOnnx.Value = char(cfg.onnxDir);
        app.spnConf.Value = cfg.detConf;
        app.spnName.Value = cfg.nameConf;
        app.spnCorr.Value = cfg.correctionWindow;
        app.edGround.Value = char(scai_mat2str(cfg.groundPolygon));
        app.edBins.Value = char(scai_mat2str(cfg.binZones));
        app.edEvid.Value = char(cfg.evidenceDir);
        app.spnPeriod.Value = cfg.periodSec;
        app.chkBody.Value = cfg.allowBodyAssociation;
        app.spnFineDef.Value = cfg.fineAmount;
        refreshCameras();
    end

    function refreshCameras()
        items = {'(default)'};
        try
            items = [items, webcamlist()'];
        catch
        end
        app.ddCam.Items = items;
        if any(strcmp(items, char(cfg.cameraName))), app.ddCam.Value = char(cfg.cameraName); else, app.ddCam.Value = '(default)'; end
    end

    function browseFolder(field)
        d = uigetdir(field.Value);
        figure(app.fig);
        if ~isequal(d, 0), field.Value = d; end
    end

    function saveSettings()
        if ~requireAdmin(), return; end
        try
            ground = scai_parse_matrix(app.edGround.Value, 2);
            bins = scai_parse_matrix(app.edBins.Value, 4);
        catch err
            uialert(app.fig, string(err.message), 'Invalid zone'); return
        end
        if size(ground, 1) < 3 || any(ground(:) < 0 | ground(:) > 1)
            uialert(app.fig, 'The ground polygon needs at least 3 points with values between 0 and 1.', 'Invalid zone'); return
        end
        if ~isempty(bins) && (any(bins(:) < 0 | bins(:) > 1) || any(bins(:, 3) <= bins(:, 1)) || any(bins(:, 4) <= bins(:, 2)))
            uialert(app.fig, 'Each dustbin zone is x1 y1 x2 y2 with 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1.', 'Invalid zone'); return
        end
        if strcmp(app.ddCam.Value, '(default)'), cfg.cameraName = ""; else, cfg.cameraName = string(app.ddCam.Value); end
        cfg.detector = string(app.ddDet.Value);
        cfg.onnxDir = string(app.edOnnx.Value);
        cfg.detConf = app.spnConf.Value;
        cfg.nameConf = app.spnName.Value;
        cfg.correctionWindow = app.spnCorr.Value;
        cfg.groundPolygon = ground;
        cfg.binZones = bins;
        cfg.evidenceDir = string(app.edEvid.Value);
        cfg.periodSec = app.spnPeriod.Value;
        cfg.allowBodyAssociation = app.chkBody.Value;
        cfg.fineAmount = app.spnFineDef.Value;
        if ~isfolder(cfg.evidenceDir), mkdir(cfg.evidenceDir); end
        db.settings = cfg;
        rt.det = struct('type', "none", 'status', "not loaded", 'classes', table(), 'message', "");
        saveDb();
        logEvent("admin", "", "SETTINGS_SAVED", "");
        app.lblSet.Text = "Saved. Data file: " + string(dbFile);
    end

    function resetSettings()
        if ~requireAdmin(), return; end
        cfg = scai_default_config(rootDir);
        db.settings = cfg; saveDb(); refreshSettings();
        app.lblSet.Text = 'Defaults restored and saved.';
    end

    % --------------------------------------------------------------- shared
    function onAdmin()
        if rt.admin
            rt.admin = false;
            app.btnAdmin.Text = 'Administrator sign-in';
            app.lblAdmin.Text = 'Admin: signed out (review actions locked)';
            return
        end
        pw = scai_ask_password(app.fig);
        if strlength(pw) == 0, return; end
        if scai_sha256(pw) == db.adminHash
            rt.admin = true;
            app.btnAdmin.Text = 'Sign out';
            app.lblAdmin.Text = 'Admin: signed in';
            logEvent("admin", "", "ADMIN_SIGN_IN", "");
        else
            uialert(app.fig, 'Wrong password. (Demo password: admin@123)', 'Sign-in failed');
        end
    end

    function markInterrupted()
        k = db.incidents.Resolution == "OBSERVING";
        if any(k), db.incidents.Resolution(k) = "OBSERVATION_INTERRUPTED"; end
    end

    function setTable(h, T)
        h.Data = T;
        if istable(T) && width(T) > 0, h.ColumnName = T.Properties.VariableNames; end
    end

    function setLamp(lamp, lbl, on, txt)
        if ~isvalid(lamp), return; end
        if on, lamp.Color = C.on; lbl.FontColor = C.text; else, lamp.Color = C.off; lbl.FontColor = C.muted; end
        lbl.Text = txt;
    end

    function logEvent(kind, obj, value, person)
        db.eventsLog(end + 1, :) = {datetime('now'), string(kind), string(obj), string(value), string(person)};
        if height(db.eventsLog) > 5000, db.eventsLog = db.eventsLog(end - 4999:end, :); end
    end

    function saveDb()
        try
            scai_save_db(dbFile, db);
        catch err
            warning('SmartCampusAI:save', 'Could not save data: %s', err.message);
        end
    end

    function onClose()
        try
            stopMonitoring();
        catch
        end
        saveDb();
        delete(app.fig);
    end
end

% =====================================================================================
%                          LOCAL FUNCTIONS (pure logic, testable)
% =====================================================================================

% ----------------------------------------------------------------- configuration
function cfg = scai_default_config(rootDir)
cfg = struct();
cfg.dataDir = string(fullfile(rootDir, 'SmartCampusAI_data'));
cfg.evidenceDir = string(fullfile(cfg.dataDir, 'evidence'));
cfg.onnxDir = string(fullfile(rootDir, 'models', 'onnx'));
if ~isfolder(cfg.onnxDir) && isfolder(fullfile(rootDir, '..', 'models', 'onnx'))
    cfg.onnxDir = string(fullfile(rootDir, '..', 'models', 'onnx'));   % matlab/ inside the Python project
end
cfg.cameraName = "";
cfg.detector = "auto";                 % auto | onnx-world | onnx-coco | yolov4-coco | none
cfg.detConf = 0.15;                    % lowest box score passed to the tracker
cfg.personConf = 0.30;
cfg.nameConf = 0.28;                   % a track gets a NAME only once that name reached this score
cfg.iouNms = 0.50;
cfg.periodSec = 0.05;
% tracker (ByteTrack-style)
cfg.trackHigh = 0.25; cfg.trackLow = 0.08; cfg.trackNew = 0.25; cfg.trackBufferSec = 3.0;
cfg.matchIouHigh = 0.20; cfg.matchIouLow = 0.50;
% identity fusion (same rules as the Python TrackIdentity)
cfg.windowSec = 3.0; cfg.halfLifeSec = 1.0; cfg.minClearObs = 2; cfg.minShare = 0.65;
cfg.minCropPx = 28; cfg.edgeMarginPx = 3; cfg.blurThreshold = 35;
% action analysis
cfg.heldMinSec = 0.6; cfg.carryMotion = 0.06; cfg.bodyMargin = 0.10;
cfg.releaseGap = 0.15;                 % object this far (x person height) outside the body box = separated
cfg.releaseMinSec = 0.25;
cfg.bodyFallSpeed = 0.80;              % fast drop (H/s) - slower lowering in the hand is NOT a release
cfg.fallSpeed = 0.25; cfg.fallMin = 0.06; cfg.settleSec = 0.8; cfg.stationaryTol = 0.015;
cfg.pickupLift = 0.04; cfg.lostTimeoutSec = 1.5; cfg.trackForgetSec = 5.0; cfg.unknownPersonWindowSec = 2.0;
cfg.correctionWindow = 60;             % observation period after an incident (s)
cfg.groundPolygon = [0 0.55; 1 0.55; 1 1; 0 1];
cfg.binZones = zeros(0, 4);            % admin dustbin zones (x1 y1 x2 y2 fractions)
cfg.binMemorySec = 120; cfg.binOpeningAbove = 0.35; cfg.binOpeningBelow = 0.35; cfg.binInset = 0.10;
cfg.disposalConfirmSec = 1.5;
cfg.allowBodyAssociation = false;      % without hands, body-box association is UNCERTAIN by default
cfg.cooldownSec = 3.0;
% evidence
cfg.bufferSec = 10; cfg.preSec = 2; cfg.postSec = 3; cfg.jpegQuality = 90;
% fines
cfg.fineAmount = 200; cfg.fineMin = 50; cfg.fineMax = 2000;
end

function pos = scai_fit_window(wh)
scr = get(groot, 'ScreenSize');
wh = min(wh, max([900 600], scr(3:4) - [40 80]));
pos = [max(1, (scr(3) - wh(1)) / 2), max(1, (scr(4) - wh(2)) / 2), wh];
end

function C = scai_colors()
C.bg = [0.043 0.086 0.149];  C.side = [0.031 0.063 0.114]; C.card = [0.075 0.133 0.216];
C.card2 = [0.086 0.153 0.243]; C.border = [0.15 0.25 0.38]; C.navActive = [0.09 0.19 0.32];
C.text = [0.90 0.94 0.98];   C.muted = [0.58 0.66 0.76];   C.cyan = [0.13 0.83 0.93];
C.blue = [0.16 0.42 0.86];   C.on = [0.13 0.85 0.45];      C.off = [0.45 0.48 0.55];
end

function rgb = scai_kind_color(kind)
switch string(kind)
    case "person", rgb = [40 160 235];
    case "waste",  rgb = [255 180 40];
    case "item",   rgb = [70 190 110];
    case "bin",    rgb = [170 90 200];
    otherwise,     rgb = [150 150 150];
end
end

% ----------------------------------------------------------------- taxonomy (from ai/taxonomy.yaml)
function T = scai_taxonomy()
% name, category, COCO class (for MATLAB's YOLOv4 COCO fallback; "" = not a COCO class)
E = {
    'person', 'PERSON', 'person'
    'plastic bottle', 'PLASTIC_WASTE', 'bottle'
    'plastic cup', 'PLASTIC_WASTE', 'cup'
    'plastic bag', 'PLASTIC_WASTE', ''
    'plastic wrapper', 'PLASTIC_WASTE', ''
    'plastic container', 'PLASTIC_WASTE', ''
    'food packaging', 'PLASTIC_WASTE', ''
    'paper sheet', 'PAPER_WASTE', ''
    'newspaper', 'PAPER_WASTE', ''
    'cardboard', 'PAPER_WASTE', ''
    'tissue paper', 'PAPER_WASTE', ''
    'paper cup', 'PAPER_WASTE', ''
    'paper packaging', 'PAPER_WASTE', ''
    'banana peel', 'FOOD_WASTE', 'banana'
    'fruit peel', 'FOOD_WASTE', ''
    'apple core', 'FOOD_WASTE', 'apple'
    'food scraps', 'FOOD_WASTE', ''
    'vegetable waste', 'FOOD_WASTE', ''
    'aluminum can', 'METAL_WASTE', ''
    'tin can', 'METAL_WASTE', ''
    'metal container', 'METAL_WASTE', ''
    'glass bottle', 'GLASS_WASTE', ''
    'glass container', 'GLASS_WASTE', ''
    'disposable plate', 'OTHER_WASTE', ''
    'cloth', 'OTHER_WASTE', ''
    'packaging material', 'OTHER_WASTE', ''
    'dustbin', 'DUSTBIN', ''
    'shoe', 'NON_WASTE', ''
    'backpack', 'NON_WASTE', 'backpack'
    'handbag', 'NON_WASTE', 'handbag'
    'suitcase', 'NON_WASTE', 'suitcase'
    'book', 'NON_WASTE', 'book'
    'mobile phone', 'NON_WASTE', 'cell phone'
    'laptop', 'NON_WASTE', 'laptop'
    'keyboard', 'NON_WASTE', 'keyboard'
    'mouse', 'NON_WASTE', 'mouse'
    'chair', 'NON_WASTE', 'chair'
    'table', 'NON_WASTE', 'dining table'
    'box', 'NON_WASTE', ''
    'headphones', 'NON_WASTE', ''
    'pillow', 'NON_WASTE', ''
    'bed', 'NON_WASTE', 'bed'
    'couch', 'NON_WASTE', 'couch'
    'tv', 'NON_WASTE', 'tv'
    'remote', 'NON_WASTE', 'remote'
    'bowl', 'NON_WASTE', 'bowl'
    'umbrella', 'NON_WASTE', 'umbrella'
    'clock', 'NON_WASTE', 'clock'
    'scissors', 'NON_WASTE', 'scissors'
    'plant', 'NON_WASTE', 'potted plant'
    };
T = table(string(E(:, 1)), string(E(:, 2)), string(E(:, 3)), 'VariableNames', {'Name', 'Category', 'Coco'});
end

function k = scai_kind(category)
switch string(category)
    case "PERSON", k = "person";
    case "NON_WASTE", k = "item";
    case "DUSTBIN", k = "bin";
    case "UNKNOWN", k = "unknown";
    otherwise
        if endsWith(string(category), "_WASTE"), k = "waste"; else, k = "unknown"; end
end
end

function s = scai_waste_status(category, lowVis)
if nargin > 1 && lowVis && ~any(string(category) == ["PERSON", "DUSTBIN"])
    s = "UNCERTAIN"; return
end
c = string(category);
if endsWith(c, "_WASTE"), s = "WASTE_TYPE";
elseif c == "UNKNOWN", s = "UNCERTAIN";
elseif c == "PERSON", s = "-";
elseif c == "DUSTBIN", s = "DUSTBIN";
else, s = "NON_WASTE";
end
end

% ----------------------------------------------------------------- data storage (MAT file)
function db = scai_empty_db(cfg)
db = struct();
db.version = 1;
db.settings = cfg;
db.adminHash = scai_sha256("admin@123");        % demo password, stored hashed
db.students = scai_seed_students();
db.incidents = scai_table(["IncidentID", "DateTime", "EventType", "WasteLabel", "WasteCategory", "PersonTrackID", ...
    "ObjectTrackID", "Association", "AssociationConf", "Confidence", "Status", "Resolution", "Reasons", "EvidenceDir", ...
    "StudentID", "ReviewedBy", "ReviewedAt", "Notes"], ["string", "datetime", "string", "string", "string", "string", ...
    "string", "string", "double", "double", "string", "string", "string", "string", "string", "string", "datetime", "string"]);
db.fines = scai_table(["ReceiptNo", "IncidentID", "StudentID", "Amount", "IssuedAt", "IssuedBy", "PaymentStatus", ...
    "PaidAt", "ReceiptFile", "Label"], ["string", "string", "string", "double", "datetime", "string", "string", ...
    "datetime", "string", "string"]);
db.disposals = scai_table(["DisposalID", "DateTime", "Status", "Classification", "Method", "WasteLabel", ...
    "WasteCategory", "ObjectTrackID", "PersonTrackID", "BinRef", "IsCleanup", "RelatedIncident", "EvidenceDir"], ...
    ["string", "datetime", "string", "string", "string", "string", "string", "string", "string", "string", ...
    "logical", "string", "string"]);
db.eventsLog = scai_table(["Time", "Kind", "ObjectID", "Value", "PersonID"], ["datetime", "string", "string", "string", "string"]);
db.sessions = scai_table(["SessionID", "Started", "Ended", "Frames", "ObjectsDetected", "PersonDetections"], ...
    ["double", "datetime", "datetime", "double", "double", "double"]);
end

function T = scai_table(names, types)
T = table('Size', [0 numel(names)], 'VariableTypes', cellstr(types), 'VariableNames', cellstr(names));
end

function S = scai_seed_students()
% FICTIONAL demonstration students (fake "1XX" college code - cannot match real USNs)
S = table(["1XX22AI001"; "1XX22AI002"; "1XX22CS003"; "1XX22EC004"; "1XX23IS005"], ...
    ["Aarav Demo"; "Diya Sample"; "Rohan Testkumar"; "Meera Placeholder"; "Kabir Fictional"], ...
    ["Artificial Intelligence & Machine Learning"; "Artificial Intelligence & Machine Learning"; ...
    "Computer Science & Engineering"; "Electronics & Communication Engineering"; "Information Science & Engineering"], ...
    [3; 3; 3; 3; 2], ...
    ["1xx22ai001@demo.invalid"; "1xx22ai002@demo.invalid"; "1xx22cs003@demo.invalid"; "1xx22ec004@demo.invalid"; ...
    "1xx23is005@demo.invalid"], 'VariableNames', {'StudentID', 'Name', 'Department', 'Year', 'Email'});
end

function db = scai_load_db(file, cfg)
if isfile(file)
    s = load(file, 'db');
    db = s.db;
    base = scai_empty_db(cfg);
    f = fieldnames(base);                       % add fields introduced by newer versions
    for i = 1:numel(f)
        if ~isfield(db, f{i}), db.(f{i}) = base.(f{i}); end
    end
    sf = fieldnames(cfg);                       % add settings introduced by newer versions
    for i = 1:numel(sf)
        if ~isfield(db.settings, sf{i}), db.settings.(sf{i}) = cfg.(sf{i}); end
    end
else
    db = scai_empty_db(cfg);
    scai_save_db(file, db);
end
d = db.settings;
for f = {'dataDir', 'evidenceDir'}
    if ~isfolder(d.(f{1})), mkdir(d.(f{1})); end
end
end

function scai_save_db(file, db)
folder = fileparts(file);
if ~isfolder(folder), mkdir(folder); end
file = char(file);
tmp = [file '.tmp.mat'];
save(tmp, 'db', '-v7');
movefile(tmp, file, 'f');                       % atomic-ish replace: never leaves a half-written file
end

function h = scai_sha256(txt)
md = java.security.MessageDigest.getInstance('SHA-256');
bytes = typecast(md.digest(uint8(char(txt))), 'uint8');
h = string(lower(reshape(dec2hex(bytes, 2)', 1, [])));
end

function pw = scai_ask_password(fig)
% Small modal password dialog (characters are masked).
pw = "";
d = uifigure('Name', 'Administrator sign-in', 'Position', [fig.Position(1) + 500, fig.Position(2) + 380, 360, 150], ...
    'WindowStyle', 'modal');
g = uigridlayout(d, [3 2], 'RowHeight', {22, 30, 30});
l = uilabel(g, 'Text', 'Administrator password (demo: admin@123)'); l.Layout.Column = [1 2];
ed = uieditfield(g, 'text'); ed.Layout.Column = [1 2];
ed.ValueChangingFcn = @(src, e) maskField(src, e);
raw = "";
ok = uibutton(g, 'Text', 'Sign in', 'ButtonPushedFcn', @(~, ~) done(true));
uibutton(g, 'Text', 'Cancel', 'ButtonPushedFcn', @(~, ~) done(false));
uiwait(d);
if isvalid(ok), delete(d); end
    function maskField(src, e)
        v = string(e.Value);
        n = strlength(v); m = strlength(raw);
        if n > m, raw = raw + extractAfter(v, m); elseif n < m, raw = extractBefore(raw, n + 1); end
        src.Value = repmat('•', 1, n);
    end
    function done(accept)
        if accept, pw = raw; end
        uiresume(d); delete(d);
    end
end

% ----------------------------------------------------------------- detection
function det = scai_init_detector(cfg, tax)
det = struct('type', "none", 'status', "unavailable", 'net', [], 'yolo', [], 'inputSize', 640, ...
    'classes', table(), 'agnostic', false, 'message', "");
order = string(cfg.detector);
if order == "auto", order = ["onnx-world", "onnx-coco", "yolov4-coco"]; end
msgs = strings(0);
for o = order
    try
        switch o
            case {"onnx-world", "onnx-coco"}
                if o == "onnx-world"
                    base = "yolov8s_worldv2_campus_480"; det.inputSize = 480; det.agnostic = true;
                else
                    base = "yolo11n_coco_640"; det.inputSize = 640; det.agnostic = false;
                end
                onnxFile = fullfile(cfg.onnxDir, base + ".onnx");
                csvFile = fullfile(cfg.onnxDir, base + "_classes.csv");
                if ~isfile(onnxFile) || ~isfile(csvFile)
                    error("missing %s / %s", onnxFile, csvFile);
                end
                if ~exist('importNetworkFromONNX', 'file')
                    error("importNetworkFromONNX not found - needs Deep Learning Toolbox (R2023b+) and the " + ...
                        "'Deep Learning Toolbox Converter for ONNX Model Format' support package");
                end
                % importNetworkFromONNX writes a +<model> package of generated layers into the
                % CURRENT folder. Re-importing where that package already exists stalled in MATLAB
                % Online (MATLAB Drive folder; verified >40 s with no progress, vs 16 s fresh), so the
                % import runs in a new empty temp folder that is added to the path.
                pkgDir = tempname; mkdir(pkgDir); addpath(pkgDir);
                oldDir = cd(pkgDir); restoreDir = onCleanup(@() cd(oldDir));
                det.net = importNetworkFromONNX(char(onnxFile));
                clear restoreDir
                det.classes = readtable(csvFile, 'TextType', 'string', 'Delimiter', ',');
                det.type = o; det.status = "ready";
                det.message = "Project model " + base + ".onnx (" + height(det.classes) + " classes) imported from ONNX.";
                return
            case "yolov4-coco"
                if ~exist('yolov4ObjectDetector', 'file')
                    error("yolov4ObjectDetector not found - needs Computer Vision Toolbox + 'Computer Vision Toolbox " + ...
                        "Model for YOLO v4 Object Detection'");
                end
                det.yolo = yolov4ObjectDetector("tiny-yolov4-coco");
                names = string(det.yolo.ClassNames);
                if iscategorical(det.yolo.ClassNames), names = string(categories(det.yolo.ClassNames)); end
                entry = strings(numel(names), 1); category = strings(numel(names), 1);
                for i = 1:numel(names)
                    k = find(tax.Coco == lower(names(i)), 1);
                    if ~isempty(k), entry(i) = tax.Name(k); category(i) = tax.Category(k); end
                end
                det.classes = table((0:numel(names) - 1)', names(:), entry, category, ...
                    'VariableNames', {'index', 'model_label', 'entry', 'category'});
                det.type = o; det.status = "ready"; det.inputSize = 416;
                det.message = "MATLAB pretrained tiny-YOLOv4 (COCO) - a DIFFERENT model from the Python project; " + ...
                    "no paper/wrapper/can/dustbin classes.";
                return
            case "none"
                det.type = "none"; det.status = "unavailable"; det.message = "Detection disabled in Settings.";
                return
        end
    catch err
        msgs(end + 1) = o + ": " + string(err.message); %#ok<AGROW>
    end
end
det.type = "none"; det.status = "unavailable";
det.message = "No detector could be loaded. The camera works but NOTHING is detected. " + strjoin(msgs, " | ");
end

function supported = scai_supported_entries(det, tax)
supported = strings(height(tax), 1) + "no";
if det.status ~= "ready" || isempty(det.classes), return; end
names = string(det.classes.entry);
for i = 1:height(tax)
    if any(names == tax.Name(i)), supported(i) = "yes"; end
end
end

function dets = scai_det_empty()
dets = struct('bbox', {}, 'score', {}, 'label', {}, 'modelLabel', {}, 'category', {}, 'kind', {}, ...
    'trackId', {}, 'ref', {}, 'lowVis', {}, 'visReason', {}, 'identity', {});
end

function d = scai_det_make(bbox, score, modelLabel, entry, category)
d = struct('bbox', bbox, 'score', score, 'label', string(entry), 'modelLabel', string(modelLabel), ...
    'category', string(category), 'kind', scai_kind(category), 'trackId', NaN, 'ref', "", 'lowVis', false, ...
    'visReason', "", 'identity', "");
end

function dets = scai_detect(det, img, cfg)
dets = scai_det_empty();
if det.status ~= "ready", return; end
switch det.type
    case {"onnx-world", "onnx-coco"}
        [lb, r, padL, padT] = scai_letterbox(img, det.inputSize);
        X = single(lb) / 255;                                   % S x S x 3, RGB, 0..1
        Y = [];
        try
            Y = predict(det.net, dlarray(X, 'SSCB'));
        catch
            Y = predict(det.net, dlarray(permute(X, [4 3 1 2]), 'BCSS'));
        end
        if isa(Y, 'dlarray'), Y = extractdata(Y); end
        Y = double(squeeze(Y));
        nc = height(det.classes);
        if size(Y, 1) ~= 4 + nc, Y = Y.'; end
        if size(Y, 1) ~= 4 + nc
            error('Unexpected ONNX output size %s (expected %d rows)', mat2str(size(Y)), 4 + nc);
        end
        [b, s, cls] = scai_decode_yolo(Y, nc, cfg.detConf, cfg.iouNms, r, padL, padT, det.agnostic);
        for i = 1:size(b, 1)
            row = det.classes(cls(i), :);                          % cls is 1-based
            entry = string(row.entry); catg = string(row.category);
            if ismissing(entry) || strlength(entry) == 0, continue; end     % COCO class not in the taxonomy
            if entry == "UNKNOWN_PROMPT", entry = "unknown object"; catg = "UNKNOWN"; end
            dets(end + 1) = scai_det_make(scai_clip_box(b(i, :), size(img)), s(i), row.model_label, entry, catg); %#ok<AGROW>
        end
    case "yolov4-coco"
        [bb, sc, lab] = detect(det.yolo, img, 'Threshold', cfg.detConf);
        lab = string(lab);
        for i = 1:size(bb, 1)
            k = find(lower(det.classes.model_label) == lower(lab(i)), 1);
            if isempty(k) || strlength(det.classes.entry(k)) == 0, continue; end
            box = [bb(i, 1), bb(i, 2), bb(i, 1) + bb(i, 3), bb(i, 2) + bb(i, 4)];   % [x y w h] -> [x1 y1 x2 y2]
            dets(end + 1) = scai_det_make(scai_clip_box(box, size(img)), sc(i), lab(i), det.classes.entry(k), ...
                det.classes.category(k)); %#ok<AGROW>
        end
end
end

function b = scai_clip_box(b, sz)
b(1) = max(1, b(1)); b(2) = max(1, b(2)); b(3) = min(sz(2), b(3)); b(4) = min(sz(1), b(4));
end

function [canvas, r, padL, padT] = scai_letterbox(img, S)
% Same preprocessing as the Ultralytics ONNX export: keep aspect, pad with grey 114, square S x S.
h = size(img, 1); w = size(img, 2);
r = min(S / h, S / w);
nh = round(h * r); nw = round(w * r);
padT = floor((S - nh) / 2); padL = floor((S - nw) / 2);
canvas = uint8(114 * ones(S, S, 3));
canvas(padT + 1:padT + nh, padL + 1:padL + nw, :) = scai_resize(img, [nh nw]);
end

function out = scai_resize(img, hw)
if exist('imresize', 'file')
    out = imresize(img, hw, 'bilinear');
    return
end
h = size(img, 1); w = size(img, 2);                      % fallback without Image Processing Toolbox
[xq, yq] = meshgrid(linspace(1, w, hw(2)), linspace(1, h, hw(1)));
out = zeros(hw(1), hw(2), size(img, 3), 'like', img);
for c = 1:size(img, 3)
    out(:, :, c) = cast(interp2(double(img(:, :, c)), xq, yq, 'linear'), 'like', img);
end
end

function [boxes, scores, cls] = scai_decode_yolo(Y, nc, confThr, iouThr, r, padL, padT, agnostic)
% Y: (4+nc) x N  - rows 1:4 = cx cy w h in letterbox pixels, rows 5: = class scores (already sigmoid)
sc = Y(5:4 + nc, :).';
[best, cls] = max(sc, [], 2);
keep = best >= confThr;
xywh = Y(1:4, keep).';
best = best(keep); cls = cls(keep);
b = [xywh(:, 1) - xywh(:, 3) / 2, xywh(:, 2) - xywh(:, 4) / 2, xywh(:, 1) + xywh(:, 3) / 2, xywh(:, 2) + xywh(:, 4) / 2];
b(:, [1 3]) = (b(:, [1 3]) - padL) / r;
b(:, [2 4]) = (b(:, [2 4]) - padT) / r;
k = scai_nms(b, best, cls, iouThr, agnostic);
boxes = b(k, :); scores = best(k); cls = cls(k);
end

function keepIdx = scai_nms(b, s, cls, iouThr, agnostic)
[~, order] = sort(s, 'descend');
keepIdx = zeros(0, 1);
while ~isempty(order)
    i = order(1);
    keepIdx(end + 1, 1) = i; %#ok<AGROW>
    rest = order(2:end);
    if isempty(rest), break; end
    ov = scai_iou(b(i, :), b(rest, :));
    if agnostic, same = true(size(rest)); else, same = cls(rest) == cls(i); end
    order = rest(~(ov > iouThr & same));
end
end

function v = scai_iou(a, B)
x1 = max(a(1), B(:, 1)); y1 = max(a(2), B(:, 2)); x2 = min(a(3), B(:, 3)); y2 = min(a(4), B(:, 4));
inter = max(0, x2 - x1) .* max(0, y2 - y1);
v = inter ./ ((a(3) - a(1)) * (a(4) - a(2)) + (B(:, 3) - B(:, 1)) .* (B(:, 4) - B(:, 2)) - inter + 1e-9);
end

% ----------------------------------------------------------------- ByteTrack-style tracker
function tr = scai_tracker_new()
tr = struct('nextId', 1, 'tracks', struct('id', {}, 'bbox', {}, 'vel', {}, 'score', {}, 'isPerson', {}, ...
    'lastSeen', {}, 'confirmed', {}));
end

function [tr, dets] = scai_tracker_update(tr, dets, t, cfg)
% Two-stage association (high-score boxes first, then low-score boxes rescue existing tracks),
% constant-velocity prediction, IoU cost, optimal assignment with matchpairs.
n = numel(dets);
for i = 1:numel(tr.tracks)                           % predict
    tr.tracks(i).bbox = tr.tracks(i).bbox + [tr.tracks(i).vel, tr.tracks(i).vel];
end
isPersonDet = false(1, n);
for i = 1:n, isPersonDet(i) = dets(i).kind == "person"; end
scores = zeros(1, n);
for i = 1:n, scores(i) = dets(i).score; end
high = find(scores >= cfg.trackHigh);
low = find(scores < cfg.trackHigh & scores >= cfg.trackLow);
unmatchedT = 1:numel(tr.tracks);
[m1, unmatchedT, unmatchedHigh] = matchStage(tr, dets, unmatchedT, high, isPersonDet, cfg.matchIouHigh);
[m2, unmatchedT, ~] = matchStage(tr, dets, unmatchedT, low, isPersonDet, cfg.matchIouLow);
M = [m1; m2];
for r = 1:size(M, 1)
    ti = M(r, 1); di = M(r, 2);
    old = tr.tracks(ti).bbox;
    c0 = [(old(1) + old(3)) / 2, (old(2) + old(4)) / 2];
    nb = dets(di).bbox;
    c1 = [(nb(1) + nb(3)) / 2, (nb(2) + nb(4)) / 2];
    tr.tracks(ti).vel = 0.6 * tr.tracks(ti).vel + 0.4 * (c1 - c0);
    tr.tracks(ti).bbox = nb;
    tr.tracks(ti).score = dets(di).score;
    tr.tracks(ti).lastSeen = t;
    tr.tracks(ti).confirmed = true;
    dets(di).trackId = tr.tracks(ti).id;
end
for di = unmatchedHigh                               % new tracks only from confident boxes
    if dets(di).score < cfg.trackNew, continue; end
    tr.tracks(end + 1) = struct('id', tr.nextId, 'bbox', dets(di).bbox, 'vel', [0 0], 'score', dets(di).score, ...
        'isPerson', isPersonDet(di), 'lastSeen', t, 'confirmed', true);
    dets(di).trackId = tr.nextId;
    tr.nextId = tr.nextId + 1;
end
for ti = unmatchedT                                  % lost tracks slow down
    tr.tracks(ti).vel = 0.5 * tr.tracks(ti).vel;
end
alive = true(1, numel(tr.tracks));
for ti = 1:numel(tr.tracks)
    alive(ti) = t - tr.tracks(ti).lastSeen <= cfg.trackBufferSec;
end
tr.tracks = tr.tracks(alive);
if ~isempty(dets), dets = dets(~isnan([dets.trackId])); end      % untracked low boxes are dropped
    function [M, uT, uD] = matchStage(tr, dets, tIdx, dIdx, isPersonDet, minIou)
        M = zeros(0, 2); uT = tIdx; uD = dIdx;
        if isempty(tIdx) || isempty(dIdx), return; end
        cost = inf(numel(tIdx), numel(dIdx));                 % Inf = pair not allowed
        for a = 1:numel(tIdx)
            tb = tr.tracks(tIdx(a)).bbox;
            ious = scai_iou(tb, reshape([dets(dIdx).bbox], 4, []).');
            for b2 = 1:numel(dIdx)
                if tr.tracks(tIdx(a)).isPerson ~= isPersonDet(dIdx(b2)), continue; end   % never mix people and objects
                if ious(b2) >= minIou, cost(a, b2) = 1 - ious(b2); end
            end
        end
        % unmatched cost 1: every allowed pair (cost <= 1) beats leaving both sides unmatched (2)
        pairs = matchpairs(cost, 1);
        M = [tIdx(pairs(:, 1))', dIdx(pairs(:, 2))'];
        uT = setdiff(tIdx, M(:, 1)', 'stable');
        uD = setdiff(dIdx, M(:, 2)', 'stable');
    end
end

% ----------------------------------------------------------------- identity (track label voting)
function id = scai_identity_new()
id = struct('obs', containers.Map('KeyType', 'double', 'ValueType', 'any'));
end

function [id, dets] = scai_identity_apply(id, dets, frame, t, cfg)
% Same rules as the Python TrackIdentity (detector-label fallback): only observations from the last
% window count, with a half-life; a name needs >= minClearObs clear views and >= minShare of the
% weighted evidence; crops that are too small / cut off / blurred are LOW VISIBILITY.
for i = 1:numel(dets)
    d = dets(i);
    if any(d.kind == ["person", "bin"]) || isnan(d.trackId), continue; end
    q = scai_crop_quality(frame, d.bbox, cfg);
    if strlength(q) > 0
        status = "LOW";
    elseif d.score >= cfg.nameConf && d.category ~= "UNKNOWN"
        status = "NAMED";
    else
        status = "UNKNOWN";
    end
    entry = struct('t', t, 'status', status, 'label', d.label, 'category', d.category, 'p', d.score);
    if isKey(id.obs, d.trackId), list = id.obs(d.trackId); else, list = entry([]); end
    list(end + 1) = entry; %#ok<AGROW>
    list = list([list.t] >= t - cfg.windowSec);
    id.obs(d.trackId) = list;
    [lbl, cat, st, why] = scai_identity_decide(list, t, cfg);
    dets(i).label = lbl; dets(i).category = cat; dets(i).kind = scai_kind(cat);
    dets(i).identity = st;
    dets(i).lowVis = st == "LOW_VISIBILITY" || strlength(q) > 0;
    if strlength(q) > 0, dets(i).visReason = q; else, dets(i).visReason = why; end
end
end

function [lbl, cat, st, why] = scai_identity_decide(list, t, cfg)
lbl = "unknown object"; cat = "UNKNOWN";
clr = list([list.status] == "NAMED");
if isempty(clr)
    if ~isempty(list) && list(end).status == "LOW", st = "LOW_VISIBILITY"; why = "low visibility";
    else, st = "UNKNOWN"; why = "no clear view yet";
    end
    return
end
w = 0.5 .^ ((t - [clr.t]) / cfg.halfLifeSec) .* [clr.p];
names = [clr.label];
[u, ~, j] = unique(names);
score = accumarray(j(:), w(:));
cnt = accumarray(j(:), 1);
[best, k] = max(score);
share = best / sum(score);
if cnt(k) < cfg.minClearObs
    st = "UNKNOWN"; why = sprintf('needs %d clear views', cfg.minClearObs); return
end
if share < cfg.minShare
    st = "UNKNOWN"; why = "conflicting views"; return
end
lbl = u(k);
cat = clr(find(names == lbl, 1, 'last')).category;
st = "NAMED"; why = sprintf('%s in %d clear views (%.0f%%)', lbl, cnt(k), 100 * share);
end

function q = scai_crop_quality(frame, b, cfg)
h = size(frame, 1); w = size(frame, 2);
r = strings(0);
if min(b(3) - b(1), b(4) - b(2)) < cfg.minCropPx, r(end + 1) = "too small"; end
e = cfg.edgeMarginPx;
if b(1) <= e || b(2) <= e || b(3) >= w - e || b(4) >= h - e, r(end + 1) = "cut off by the frame edge"; end
y1 = max(1, round(b(2))); y2 = min(h, round(b(4))); x1 = max(1, round(b(1))); x2 = min(w, round(b(3)));
if y2 - y1 > 8 && x2 - x1 > 8
    g = double(mean(frame(y1:y2, x1:x2, :), 3));
    step = max(1, floor(min(size(g)) / 128));
    g = g(1:step:end, 1:step:end);
    lap = conv2(g, [0 1 0; 1 -4 1; 0 1 0], 'valid');
    if var(lap(:)) < cfg.blurThreshold, r(end + 1) = "blurred"; end
end
q = strjoin(r, ", ");
end

% ----------------------------------------------------------------- action analysis (state machine)
function an = scai_analyzer_new(cfg)
an = struct();
an.cfg = cfg;
an.objects = scai_obj_template();
an.objects = an.objects([]);
an.persons = struct('id', {}, 'ref', {}, 'bbox', {}, 'lastSeen', {}, 'boxes', {});
an.bins = struct('id', {}, 'ref', {}, 'bbox', {}, 'lastSeen', {});
an.log = struct('t', {}, 'kind', {}, 'object', {}, 'value', {}, 'person', {});
an.lastPersonT = -inf;
an.W = 1; an.H = 1;
end

function o = scai_obj_template()
o = struct('id', NaN, 'ref', "", 'label', "", 'category', "", 'kind', "", 'firstSeen', 0, 'lastSeen', 0, ...
    'hist', zeros(0, 6), 'state', "OBJECT_DETECTED", 'lastBBox', [0 0 0 0], 'inBodySince', NaN, 'lastInBody', NaN, ...
    'holder', NaN, 'assoc', "", 'heldTime', 0, 'assocStart', [NaN NaN NaN], 'releaseT', NaN, 'releaseBy', NaN, ...
    'crowded', false, 'fallSeen', false, 'fallDrop', 0, 'lowVisFrames', 0, 'cycleEvent', false, 'observing', false, ...
    'observeUntil', 0, 'restBy', NaN, 'incidentId', "", 'dropper', NaN, 'prevState', "", 'pendingSince', NaN, ...
    'pendingBin', "", 'approaching', false);
end

function k = scai_an_find(an, id)
k = 0;
if isnan(id) || isempty(an.objects), return; end
k = find([an.objects.id] == id, 1);
if isempty(k), k = 0; end
end

function e = scai_event(state, o, an)
e = struct('state', string(state), 'objId', o.id, 'objRef', o.ref, 'label', o.label, 'category', o.category, ...
    'kind', o.kind, 'personId', NaN, 'personRef', "", 'assoc', o.assoc, 'assocConf', 0, 'conf', 0, ...
    'reasons', strings(0), 't', 0, 'tRelease', o.releaseT, 'personBBox', [], 'objBBox', o.lastBBox, ...
    'resolution', "", 'incidentId', o.incidentId, 'binRef', "", 'method', "", 'verified', false, 'isCleanup', false);
if isnan(e.tRelease), e.tRelease = o.lastSeen; end
if ~isnan(o.holder)
    p = scai_person_find(an, o.holder);
    if p > 0, e.personRef = an.persons(p).ref; end
end
end

function k = scai_person_find(an, id)
k = 0;
if isnan(id) || isempty(an.persons), return; end
k = find([an.persons.id] == id, 1);
if isempty(k), k = 0; end
end

function r = scai_pref(an, id)
r = "";
p = scai_person_find(an, id);
if p > 0, r = an.persons(p).ref; elseif ~isnan(id), r = "#" + id; end
end

function an = scai_log(an, t, kind, o, value, person)
if nargin < 6, person = scai_pref(an, o.holder); end
an.log(end + 1) = struct('t', t, 'kind', string(kind), 'object', o.ref, 'value', string(value), 'person', string(person));
if numel(an.log) > 5000, an.log = an.log(end - 4999:end); end
end

function [an, o] = scai_set_state(an, o, state, t)
if o.state ~= state
    o.state = string(state);
    an = scai_log(an, t, "state", o, state);
end
end

function d = scai_dist_box(px, py, b, margin)
w = b(3) - b(1); h = b(4) - b(2);
x1 = b(1) - w * margin; x2 = b(3) + w * margin; y1 = b(2) - h * margin; y2 = b(4) + h * margin;
d = hypot(max([x1 - px, 0, px - x2]), max([y1 - py, 0, py - y2]));
end

function tf = scai_still(o, t, seconds, an)
win = o.hist(o.hist(:, 1) >= t - seconds, :);
tf = false;
if size(win, 1) < 3 || win(end, 1) - win(1, 1) < seconds * 0.8, return; end
tol = an.cfg.stationaryTol * an.H;
tf = (max(win(:, 2)) - min(win(:, 2)) <= 2 * tol) && (max(win(:, 3)) - min(win(:, 3)) <= 2 * tol);
end

function v = scai_descent_speed(o, t, window, an)
win = o.hist(o.hist(:, 1) >= t - window, :);
v = 0;
if size(win, 1) < 2 || win(end, 1) - win(1, 1) <= 0, return; end
v = (win(end, 3) - win(1, 3)) / (win(end, 1) - win(1, 1)) / an.H;
end

function tf = scai_on_ground(an, o)
poly = an.cfg.groundPolygon;
tf = inpolygon(o.hist(end, 2) / an.W, o.hist(end, 3) / an.H, poly(:, 1), poly(:, 2)) || ...
    inpolygon(o.hist(end, 2) / an.W, (o.hist(end, 3) - 4) / an.H, poly(:, 1), poly(:, 2));
end

function bins = scai_active_bins(an, t)
bins = struct('ref', {}, 'bbox', {});
for i = 1:numel(an.bins)
    if t - an.bins(i).lastSeen <= an.cfg.binMemorySec
        bins(end + 1) = struct('ref', an.bins(i).ref, 'bbox', an.bins(i).bbox); %#ok<AGROW>
    end
end
Z = an.cfg.binZones;
for i = 1:size(Z, 1)
    bins(end + 1) = struct('ref', "BZ-" + i, 'bbox', [Z(i, 1) * an.W, Z(i, 2) * an.H, Z(i, 3) * an.W, Z(i, 4) * an.H]); %#ok<AGROW>
end
end

function ref = scai_bin_at(an, x, y, t, region)
% region: "opening" (band around the rim where things go IN), "interior" (inside), "box" (anywhere / front)
ref = "";
c = an.cfg;
bins = scai_active_bins(an, t);
for i = 1:numel(bins)
    b = bins(i).bbox; w = b(3) - b(1); h = b(4) - b(2);
    switch region
        case "opening"
            inside = x >= b(1) + 0.05 * w && x <= b(3) - 0.05 * w && y >= b(2) - c.binOpeningAbove * h && ...
                y <= b(2) + c.binOpeningBelow * h;
        case "interior"
            inside = x >= b(1) + c.binInset * w && x <= b(3) - c.binInset * w && y >= b(2) + c.binInset * h && ...
                y <= b(4) - c.binInset * h;
        otherwise
            inside = x >= b(1) && x <= b(3) && y >= b(2) && y <= b(4);
    end
    if inside, ref = bins(i).ref; return; end
end
end

function [an, events] = scai_analyzer_update(an, dets, t, frameSize, cfgOverride)
% Feed one frame of tracked detections; returns newly raised events (struct array).
if nargin >= 5, an.cfg = cfgOverride; end
an.H = frameSize(1); an.W = frameSize(2);
events = scai_event('NORMAL', scai_obj_template(), an); events = events([]);
% ---- people and bins
for i = 1:numel(dets)
    d = dets(i);
    if isnan(d.trackId), continue; end
    if d.kind == "person"
        p = scai_person_find(an, d.trackId);
        if p == 0
            an.persons(end + 1) = struct('id', d.trackId, 'ref', scai_or(d.ref, "#" + d.trackId), 'bbox', d.bbox, ...
                'lastSeen', t, 'boxes', zeros(0, 5));
            p = numel(an.persons);
        end
        an.persons(p).bbox = d.bbox; an.persons(p).lastSeen = t;
        if strlength(d.ref) > 0, an.persons(p).ref = d.ref; end
        an.persons(p).boxes(end + 1, :) = [t, d.bbox];
        if size(an.persons(p).boxes, 1) > 200, an.persons(p).boxes = an.persons(p).boxes(end - 199:end, :); end
        an.lastPersonT = t;
    elseif d.kind == "bin"
        k = find([an.bins.id] == d.trackId, 1);
        if isempty(k)
            an.bins(end + 1) = struct('id', d.trackId, 'ref', scai_or(d.ref, "#" + d.trackId), 'bbox', d.bbox, 'lastSeen', t);
        else
            an.bins(k).bbox = d.bbox; an.bins(k).lastSeen = t;
        end
    end
end
% ---- objects seen this frame
seen = [];
for i = 1:numel(dets)
    d = dets(i);
    if ~any(d.kind == ["waste", "unknown", "item"]) || isnan(d.trackId), continue; end
    seen(end + 1) = d.trackId; %#ok<AGROW>
    k = scai_an_find(an, d.trackId);
    if k == 0
        o = scai_obj_template();
        o.id = d.trackId; o.ref = scai_or(d.ref, "#" + d.trackId); o.firstSeen = t;
        o.label = d.label; o.category = d.category; o.kind = d.kind;
        [an, o] = scai_inherit(an, o, d, t);
        an = scai_log(an, t, "state", o, o.state);
        an.objects(end + 1) = o;
        k = numel(an.objects);
    end
    o = an.objects(k);
    o.label = d.label; o.category = d.category; o.kind = d.kind;
    if strlength(d.ref) > 0, o.ref = d.ref; end
    if o.state == "DISPOSAL_PENDING"                     % it reappeared: it was only hidden
        an = scai_log(an, t, "activity", o, "DISPOSAL_CANCELLED");
        o.state = scai_or(o.prevState, "OBJECT_DETECTED"); o.pendingSince = NaN;
    end
    o.lastSeen = t; o.lastBBox = d.bbox;
    bx = (d.bbox(1) + d.bbox(3)) / 2; by = d.bbox(4);
    cx = bx; cy = (d.bbox(2) + d.bbox(4)) / 2;
    o.hist(end + 1, :) = [t, bx, by, cx, cy, d.score];
    if size(o.hist, 1) > 300, o.hist = o.hist(end - 299:end, :); end
    if d.lowVis, o.lowVisFrames = o.lowVisFrames + 1; end
    [an, o, ev] = scai_step(an, o, t);
    an.objects(k) = o;
    events = [events, ev]; %#ok<AGROW>
end
% ---- objects not seen this frame
i = 1;
while i <= numel(an.objects)
    o = an.objects(i);
    if ~any(seen == o.id)
        [an, o, ev] = scai_lost(an, o, t);
        events = [events, ev]; %#ok<AGROW>
        an.objects(i) = o;
        if t - o.lastSeen > an.cfg.trackForgetSec && o.state ~= "DISPOSAL_PENDING"
            an.objects(i) = [];
            continue
        end
    end
    i = i + 1;
end
keepP = true(1, numel(an.persons));
for p = 1:numel(an.persons), keepP(p) = t - an.persons(p).lastSeen <= an.cfg.trackForgetSec; end
an.persons = an.persons(keepP);
end

function [an, new] = scai_inherit(an, new, d, t)
% A falling object often gets a new tracker ID: continue the cycle of a recently lost object nearby.
bx = (d.bbox(1) + d.bbox(3)) / 2; by = d.bbox(4);
best = 0; bestD = 0.5 * an.H;
for i = 1:numel(an.objects)
    o = an.objects(i);
    if o.lastSeen >= t || t - o.lastSeen > an.cfg.lostTimeoutSec || o.label ~= d.label, continue; end
    if ~any(o.state == ["OBJECT_RELEASED", "OBJECT_FALLING", "OBJECT_HELD", "OBJECT_CARRIED", "DISPOSAL_PENDING"]), continue; end
    dd = hypot(bx - o.hist(end, 2), by - o.hist(end, 3));
    if dd < bestD, best = i; bestD = dd; end
end
if best == 0, return; end
old = an.objects(best);
keepId = new.id; keepRef = new.ref;
new = old; new.id = keepId;
if strlength(keepRef) > 0, new.ref = old.ref; end
if new.state == "DISPOSAL_PENDING"
    an = scai_log(an, t, "activity", new, "DISPOSAL_CANCELLED");
    new.state = scai_or(new.prevState, "OBJECT_DETECTED"); new.pendingSince = NaN;
end
an.objects(best) = [];
end

function [holder, inside] = scai_body_holder(an, o, t)
% Person whose (slightly expanded) body box contains the object centre - the MATLAB edition's
% replacement for MediaPipe hands. Several candidate people -> nearest box centre.
holder = NaN; inside = false;
best = inf;
cx = o.hist(end, 4); cy = o.hist(end, 5);
for p = 1:numel(an.persons)
    P = an.persons(p);
    if P.lastSeen ~= t, continue; end
    if scai_dist_box(cx, cy, P.bbox, an.cfg.bodyMargin) <= 1e-6
        dc = abs((P.bbox(1) + P.bbox(3)) / 2 - cx);
        if dc < best, best = dc; holder = P.id; inside = true; end
    end
end
end

function [an, o, events] = scai_step(an, o, t)
c = an.cfg;
events = scai_event('NORMAL', o, an); events = events([]);
[holder, inBody] = scai_body_holder(an, o, t);
% object must sit ABOVE the holder's feet to count as held (not lying on the floor in front of them)
if inBody
    P = an.persons(scai_person_find(an, holder));
    ph = P.bbox(4) - P.bbox(2);
    inBody = o.hist(end, 3) <= P.bbox(4) - 0.15 * ph || o.state == "OBJECT_HELD" || o.state == "OBJECT_CARRIED";
    % an object that is already released / falling is moving on its own: passing through the
    % body box on the way down must not make it "held" again
    inBody = inBody && ~any(o.state == ["OBJECT_RELEASED", "OBJECT_FALLING"]);
end
if o.observing
    [an, o, events] = scai_observe(an, o, t, holder, inBody);
    return
end
if inBody
    o.lastInBody = t;
    if isnan(o.inBodySince), o.inBodySince = t; o.assocStart = [t, o.hist(end, 4), o.hist(end, 5)]; end
    if any(o.state == ["OBJECT_ON_GROUND", "OBJECT_DETECTED", "OBJECT_PICKED_UP"]) && ~isnan(o.restBy) && ...
            o.restBy - o.hist(end, 3) >= c.pickupLift * an.H
        an = scai_log(an, t, "activity", o, "OBJECT_PICKED_UP", scai_pref(an, holder));
        o.restBy = NaN;
    end
    if t - o.inBodySince >= c.heldMinSec && ~any(o.state == ["OBJECT_HELD", "OBJECT_CARRIED"])
        o.holder = holder; o.assoc = "BODY"; o.cycleEvent = false;
        o.releaseT = NaN; o.fallSeen = false; o.fallDrop = 0; o.crowded = false; o.heldTime = 0;
        [an, o] = scai_set_state(an, o, "OBJECT_HELD", t);
    end
    if any(o.state == ["OBJECT_HELD", "OBJECT_CARRIED"])
        o.holder = holder;
        o.heldTime = t - o.inBodySince;
        win = o.hist(o.hist(:, 1) >= t - 1.0, :);
        moved = 0;
        if size(win, 1) > 1, moved = hypot(win(end, 2) - win(1, 2), win(end, 3) - win(1, 3)) / an.H; end
        if moved >= c.carryMotion, ns = "OBJECT_CARRIED"; else, ns = "OBJECT_HELD"; end
        [an, o] = scai_set_state(an, o, ns, t);
        % a FAST independent fall while still inside the body box = released (dropped at the feet)
        if scai_descent_speed(o, t, 0.4, an) >= c.bodyFallSpeed
            [an, o] = scai_release(an, o, t);
            o.releaseBy = min(o.hist(o.hist(:, 1) >= t - 0.4, 3));      % height where the fall began
            o.inBodySince = NaN;
            o.fallSeen = true;
            [an, o] = scai_set_state(an, o, "OBJECT_FALLING", t);
        end
        near = scai_bin_at(an, o.hist(end, 4), o.hist(end, 5), t, "opening");
        if strlength(near) == 0, near = scai_bin_at(an, o.hist(end, 4), o.hist(end, 5), t, "box"); end
        if strlength(near) > 0 && ~o.approaching
            o.approaching = true;
            an = scai_log(an, t, "activity", o, "MOVING_TO_BIN " + near);
        end
    end
    if ~any(o.state == ["OBJECT_RELEASED", "OBJECT_FALLING"])
        return
    end
else
    o.inBodySince = NaN;
end
if any(o.state == ["OBJECT_HELD", "OBJECT_CARRIED"])
    [an, o] = scai_maybe_release(an, o, t);
    return
end
if any(o.state == ["OBJECT_DETECTED", "OBJECT_PICKED_UP", "OBJECT_ON_GROUND"])
    if o.state == "OBJECT_PICKED_UP", [an, o] = scai_set_state(an, o, "OBJECT_DETECTED", t); end
    if scai_descent_speed(o, t, 0.4, an) >= c.fallSpeed && ~o.cycleEvent
        past = o.hist(o.hist(:, 1) >= t - 0.4, :);
        o.releaseT = t; o.releaseBy = past(1, 3); o.holder = NaN; o.assoc = "";
        o.fallSeen = true;
        [an, o] = scai_set_state(an, o, "OBJECT_FALLING", t);
    elseif scai_still(o, t, c.settleSec, an) && scai_on_ground(an, o) && isnan(o.restBy)
        o.restBy = o.hist(end, 3);
    end
    return
end
if any(o.state == ["OBJECT_RELEASED", "OBJECT_FALLING"])
    descent = (o.hist(end, 3) - o.releaseBy) / an.H;
    o.fallDrop = max(o.fallDrop, descent);
    if scai_descent_speed(o, t, 0.4, an) >= c.fallSpeed && descent >= c.fallMin
        o.fallSeen = true;
        [an, o] = scai_set_state(an, o, "OBJECT_FALLING", t);
    end
    if scai_still(o, t, c.settleSec, an)
        [an, o, events] = scai_settled(an, o, t);
    end
end
end

function [an, o] = scai_maybe_release(an, o, t)
c = an.cfg;
gone = t - o.lastInBody;
p = scai_person_find(an, o.holder);
if p > 0 && an.persons(p).lastSeen == t
    P = an.persons(p);
    gap = scai_dist_box(o.hist(end, 4), o.hist(end, 5), P.bbox, c.bodyMargin) / max(1, P.bbox(4) - P.bbox(2));
    fallingAway = gap > 0 && scai_descent_speed(o, t, 0.4, an) >= c.fallSpeed;
    if (gone >= c.releaseMinSec && gap >= c.releaseGap) || fallingAway
        [an, o] = scai_release(an, o, t);
        if fallingAway
            o.fallSeen = true;
            [an, o] = scai_set_state(an, o, "OBJECT_FALLING", t);
        end
    end
    return
end
% holder not visible: release only if the object visibly falls on its own
if scai_descent_speed(o, t, 0.4, an) >= c.fallSpeed && gone >= c.releaseMinSec
    [an, o] = scai_release(an, o, t);
    o.fallSeen = true;
    [an, o] = scai_set_state(an, o, "OBJECT_FALLING", t);
elseif gone >= 1.5 && scai_still(o, t, c.settleSec, an)
    an = scai_log(an, t, "activity", o, "PUT_DOWN_UNSEEN");
    [an, o] = scai_set_state(an, o, "OBJECT_DETECTED", t);
end
end

function [an, o] = scai_release(an, o, t)
if ~isnan(o.lastInBody), o.releaseT = o.lastInBody; else, o.releaseT = t; end
past = o.hist(o.hist(:, 1) <= o.releaseT, :);
if isempty(past), o.releaseBy = o.hist(end, 3); else, o.releaseBy = past(end, 3); end
o.fallSeen = false; o.fallDrop = 0;
% other people right next to the object at release -> ambiguous association
others = 0;
for p = 1:numel(an.persons)
    P = an.persons(p);
    if P.id == o.holder || P.lastSeen ~= t, continue; end
    if scai_dist_box(o.hist(end, 4), o.hist(end, 5), P.bbox, 0) / max(1, P.bbox(4) - P.bbox(2)) <= 0.3
        others = others + 1;
    end
end
o.crowded = others > 0;
[an, o] = scai_set_state(an, o, "OBJECT_RELEASED", t);
end

function [an, o, events] = scai_settled(an, o, t)
events = scai_event('NORMAL', o, an); events = events([]);
inside = scai_bin_at(an, o.hist(end, 4), o.hist(end, 5), t, "interior");
if strlength(inside) > 0 && strlength(scai_bin_at(an, o.hist(end, 2), o.hist(end, 3) - 1, t, "interior")) > 0
    [an, o, events] = scai_disposal(an, o, t, inside, "object came to rest INSIDE the dustbin", "RESTING_IN_BIN");
    return
end
if ~scai_on_ground(an, o)
    an = scai_log(an, t, "activity", o, "PLACED_ON_SURFACE");
    [an, o] = scai_set_state(an, o, "OBJECT_DETECTED", t);
    return
end
[an, o] = scai_set_state(an, o, "OBJECT_ON_GROUND", t);
o.restBy = o.hist(end, 3);
if ~o.cycleEvent
    [an, o, events] = scai_raise(an, o, t, true);
end
end

function [an, o, events] = scai_lost(an, o, t)
c = an.cfg;
events = scai_event('NORMAL', o, an); events = events([]);
if isempty(o.hist) || any(o.state == ["DISPOSED_IN_DUSTBIN", "DISPOSAL_UNVERIFIED"]), return; end
if o.state == "DISPOSAL_PENDING"
    if t - o.pendingSince >= c.disposalConfirmSec
        [an, o, events] = scai_disposal(an, o, t, o.pendingBin, ...
            "object went in through the dustbin opening and did not reappear", "ENTERED_BIN_OPENING");
    end
    return
end
if t - o.lastSeen <= c.lostTimeoutSec * 0.5, return; end
active = any(o.state == ["OBJECT_HELD", "OBJECT_CARRIED", "OBJECT_RELEASED", "OBJECT_FALLING"]) || o.observing;
if active
    tLast = o.lastSeen;
    opening = scai_bin_at(an, o.hist(end, 4), o.hist(end, 5), tLast, "opening");
    movingIn = scai_descent_speed(o, tLast, 0.6, an) > 0 || any(o.state == ["OBJECT_RELEASED", "OBJECT_FALLING", ...
        "OBJECT_HELD", "OBJECT_CARRIED"]);
    if strlength(opening) > 0 && movingIn
        o.prevState = o.state; o.pendingSince = o.lastSeen; o.pendingBin = opening;
        [an, o] = scai_set_state(an, o, "DISPOSAL_PENDING", t);
        return
    end
    front = scai_bin_at(an, o.hist(end, 4), o.hist(end, 5), tLast, "box");
    if strlength(front) > 0
        [an, o, events] = scai_unverified(an, o, t, front);
        return
    end
end
if t - o.lastSeen <= c.lostTimeoutSec, return; end
if o.observing
    [an, o, events] = scai_resolve(an, o, t, "OBJECT_LOST", "object left view during the observation period", NaN);
    return
end
if o.state == "OBJECT_FALLING" && ~o.cycleEvent
    [an, o, events] = scai_raise(an, o, t, false);
    [an, o] = scai_set_state(an, o, "OBJECT_DETECTED", t);
elseif any(o.state == ["OBJECT_RELEASED", "OBJECT_FALLING"])
    [an, o] = scai_set_state(an, o, "OBJECT_DETECTED", t);
end
end

function [an, o, ev] = scai_raise(an, o, t, landed)
c = an.cfg;
holder = o.holder;
if isnan(o.releaseT), tStart = t; else, tStart = o.releaseT; end
personRecent = false;
for p = 1:numel(an.persons)
    if an.persons(p).lastSeen >= tStart - c.unknownPersonWindowSec, personRecent = true; end
end
reasons = strings(0);
if ~isnan(holder)
    reasons(end + 1) = sprintf('%s (%s) moved with %s for %.1fs (body-box association - no hand model in MATLAB)', ...
        o.ref, o.label, scai_pref(an, holder), o.heldTime);
    reasons(end + 1) = "object separated from the person / fell independently";
end
if o.fallSeen
    reasons(end + 1) = sprintf('downward fall observed (%.2f of frame height)', o.fallDrop);
else
    reasons(end + 1) = "no falling motion observed (object may have been placed)";
end
if landed
    reasons(end + 1) = "object settled inside the calibrated ground zone";
else
    reasons(end + 1) = "object fell out of view - ground contact NOT observed";
end
weak = strings(0);
if isnan(holder)
    weak(end + 1) = "no person association before the fall (possible accident)";
elseif o.assoc == "BODY" && ~c.allowBodyAssociation
    weak(end + 1) = "association by body box only (hand tracking unavailable)";
end
if ~o.fallSeen, weak(end + 1) = "no drop motion"; end
if ~landed, weak(end + 1) = "ground contact not seen"; end
if o.crowded, weak(end + 1) = "AMBIGUOUS: other people next to the object at release"; end
if o.kind == "unknown", weak(end + 1) = "object category unknown"; end
if o.lowVisFrames > 0.5 * max(1, size(o.hist, 1)), weak(end + 1) = "low visibility during most of the event"; end
if isnan(holder) && ~personRecent
    state = "UNKNOWN_PERSON";
    reasons(end + 1) = "no person was visible during the event - UNKNOWN PERSON";
elseif ~isempty(weak)
    state = "UNCERTAIN";
    reasons(end + 1) = "UNCERTAIN: " + strjoin(weak, "; ");
else
    state = "SUSPECTED_LITTERING";
end
if o.kind == "item"
    reasons(end + 1) = "object is a NON-WASTE item - logged, no incident";
end
ev = scai_event(state, o, an);
det = mean(o.hist(:, 6));
ev.conf = det * (0.25 + 0.2 * (o.assoc == "BODY") + 0.2 * o.fallSeen + 0.2 * landed);
if ~isnan(holder)
    ev.assocConf = min(1, o.heldTime / 1.0) * 0.5;      % body-box association is weaker than a hand
    if o.crowded, ev.assocConf = ev.assocConf * 0.5; end
    ev.personId = holder; ev.personRef = scai_pref(an, holder);
    p = scai_person_find(an, holder);
    if p > 0
        B = an.persons(p).boxes;
        k = find(B(:, 1) <= tStart, 1, 'last');
        if isempty(k), ev.personBBox = an.persons(p).bbox; else, ev.personBBox = B(k, 2:5); end
    end
end
reasons(end + 1) = "person ID is a temporary, anonymous tracking ID - a POSSIBLE association, not an identification";
ev.reasons = reasons; ev.t = t; ev.tRelease = tStart;
o.cycleEvent = true;
o.dropper = holder;
an = scai_log(an, t, "event", o, state);
if landed
    o.observing = true; o.observeUntil = t + c.correctionWindow; o.restBy = o.hist(end, 3);
    [an, o] = scai_set_state(an, o, "AWAITING_ADMIN_REVIEW", t);
end
end

function [an, o, events] = scai_observe(an, o, t, holder, inBody)
c = an.cfg;
events = scai_event('NORMAL', o, an); events = events([]);
bin = scai_bin_at(an, o.hist(end, 4), o.hist(end, 5), t, "interior");
lifted = ~isnan(o.restBy) && o.restBy - o.hist(end, 3) >= c.pickupLift * an.H;
if inBody && lifted && ~isnan(holder)
    if isnan(o.dropper)
        res = "OBJECT_PICKED_UP"; why = scai_pref(an, holder) + " picked the object up (dropper unknown)";
    elseif holder == o.dropper
        res = "SELF_CORRECTED"; why = scai_pref(an, holder) + " picked their object back up";
    else
        res = "CLEANED_BY_OTHER_PERSON"; why = scai_pref(an, holder) + " (a different person) picked the object up";
    end
    [an, o, events] = scai_resolve(an, o, t, res, why, holder);
    o.restBy = NaN;
    return
end
if strlength(bin) > 0 && scai_still(o, t, c.settleSec, an)
    [an, o, events] = scai_disposal(an, o, t, bin, "object moved INTO the dustbin", "RESTING_IN_BIN");
    return
end
if t >= o.observeUntil
    [an, o, events] = scai_resolve(an, o, t, "UNRESOLVED", sprintf('object still on the ground after %.0fs', c.correctionWindow), NaN);
    [an, o] = scai_set_state(an, o, "OBJECT_ON_GROUND", t);
end
end

function [an, o, ev] = scai_resolve(an, o, t, res, why, pid)
o.observing = false;
an = scai_log(an, t, "resolution", o, res, scai_pref(an, pid));
if any(res == ["SELF_CORRECTED", "CLEANED_BY_OTHER_PERSON", "OBJECT_PICKED_UP"])
    [an, o] = scai_set_state(an, o, "OBJECT_PICKED_UP", t);
end
ev = scai_event("RESOLUTION", o, an);
ev.personId = pid; ev.personRef = scai_pref(an, pid);
ev.resolution = res; ev.reasons = string(why); ev.t = t; ev.incidentId = o.incidentId;
end

function [an, o, ev] = scai_disposal(an, o, t, binRef, why, method)
% VERIFIED proper disposal: never an incident, never a fine.
o.observing = false; o.cycleEvent = true; o.pendingSince = NaN;
disposer = o.holder;
cleanup = strlength(o.incidentId) > 0 || (~isnan(o.dropper) && ~isnan(disposer) && disposer ~= o.dropper);
an = scai_log(an, t, "event", o, "DISPOSED_IN_DUSTBIN", scai_pref(an, disposer));
[an, o] = scai_set_state(an, o, "DISPOSED_IN_DUSTBIN", t);
ev = scai_event("DISPOSED_IN_DUSTBIN", o, an);
ev.reasons = [string(why), "dustbin " + binRef, "PROPER WASTE DISPOSAL - no incident, no fine"];
if cleanup, ev.reasons(end + 1) = "the object belonged to an earlier suspected-littering event - recorded as cleanup"; end
ev.t = t; ev.binRef = binRef; ev.method = method; ev.verified = true; ev.isCleanup = cleanup;
ev.resolution = "DISPOSED_IN_DUSTBIN"; ev.incidentId = o.incidentId;
if isnan(disposer), ev.personRef = ""; end
end

function [an, o, ev] = scai_unverified(an, o, t, binRef)
o.observing = false; o.cycleEvent = true;
an = scai_log(an, t, "event", o, "DISPOSAL_UNVERIFIED");
[an, o] = scai_set_state(an, o, "DISPOSAL_UNVERIFIED", t);
ev = scai_event("DISPOSAL_UNVERIFIED", o, an);
ev.reasons = ["object disappeared at the front/side of the dustbin, not through its opening", ...
    "possibly hidden behind the bin or occluded - disposal NOT confirmed (UNCERTAIN)"];
ev.t = t; ev.binRef = binRef; ev.method = "VANISHED_AT_BIN_FRONT"; ev.verified = false; ev.personRef = "";
end

% ----------------------------------------------------------------- fines (backend rule)
function reason = scai_fine_block_reason(inc, db)
% Returns "" when a demonstration fine is allowed, else why it is refused.
reason = "";
if height(inc) ~= 1, reason = "incident not found"; return; end
if startsWith(inc.IncidentID, "DSP-"), reason = "proper waste disposal events can never be fined"; return; end
if inc.Status ~= "Approved", reason = "only administrator-approved incidents can be fined"; return; end
if inc.EventType ~= "SUSPECTED_LITTERING"
    reason = "no fine for a " + inc.EventType + " event - only complete SUSPECTED_LITTERING evidence can be fined"; return
end
blocked = ["DISPOSED_IN_DUSTBIN", "PROPER_WASTE_DISPOSAL", "CLEANED_BY_OTHER_PERSON", "SELF_CORRECTED", "OBJECT_PICKED_UP"];
if any(inc.Resolution == blocked)
    reason = "the AI observed " + inc.Resolution + " - no fine"; return
end
% allow-list: only when the whole correction window was watched and the object was still lying there
if inc.Resolution ~= "UNRESOLVED"
    switch inc.Resolution
        case "OBSERVING", reason = "the correction window is still open - the person may still pick it up";
        case "OBSERVATION_INTERRUPTED", reason = "monitoring stopped before the correction window ended - outcome unknown";
        case "OBJECT_LOST", reason = "the object left view during the correction window - outcome unknown";
        otherwise, reason = "AI follow-up '" + inc.Resolution + "' does not confirm littering";
    end
    return
end
if strlength(inc.PersonTrackID) == 0, reason = "unknown person - no fine"; return; end
if strlength(inc.StudentID) == 0
    reason = "no administrator-verified student is linked (an unverified association can never be fined)"; return
end
if nargin > 1 && any(db.fines.IncidentID == inc.IncidentID)
    reason = "a fine already exists for this incident (one fine per incident)"; return
end
end

function [db, ok, msg, receipt] = scai_issue_fine(db, incidentId, amount, admin, cfg)
ok = false; receipt = "";
if any(db.disposals.DisposalID == incidentId)
    msg = "proper waste disposal events can never be fined"; return
end
inc = db.incidents(db.incidents.IncidentID == incidentId, :);
msg = scai_fine_block_reason(inc, db);
if strlength(msg) > 0, return; end
if amount < cfg.fineMin || amount > cfg.fineMax
    msg = sprintf('the amount must be between %g and %g INR', cfg.fineMin, cfg.fineMax); return
end
receipt = "DEMO-RCPT-" + string(datetime('now', 'Format', 'yyyyMMdd-HHmmss')) + "-" + upper(string(dec2hex(randi(2^16), 4)));
db.fines(end + 1, :) = {receipt, incidentId, inc.StudentID, amount, datetime('now'), string(admin), "UNPAID", NaT, "", ...
    "DEMONSTRATION ONLY"};
ok = true; msg = "";
end

function out = scai_write_receipt(f, inc, st, file)
folder = fileparts(file);
if ~isfolder(folder), mkdir(folder); end
fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'centimeters', 'Position', [2 2 21 29.7]);
ax = axes(fig, 'Position', [0 0 1 1]); axis(ax, 'off'); xlim(ax, [0 1]); ylim(ax, [0 1]);
patch(ax, [0 1 1 0], [0.9 0.9 1 1], [0.06 0.16 0.29], 'EdgeColor', 'none');
text(ax, 0.06, 0.955, 'Smart Campus AI - Demonstration Fine Receipt', 'Color', 'w', 'FontSize', 18, 'FontWeight', 'bold');
text(ax, 0.5, 0.86, 'DEMONSTRATION ONLY - NOT A REAL FINE - NO PAYMENT IS DUE', 'Color', [0.7 0.1 0.1], ...
    'FontSize', 13, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
text(ax, 0.5, 0.45, 'DEMONSTRATION ONLY', 'Color', [0.85 0.3 0.3], 'FontSize', 46, 'FontWeight', 'bold', ...
    'HorizontalAlignment', 'center', 'Rotation', 35);
if height(st) == 1, nm = st.Name; dep = st.Department; else, nm = "?"; dep = "?"; end
if height(inc) == 1
    incInfo = {"Incident: " + inc.IncidentID, "Event time: " + string(inc.DateTime), "AI category: " + inc.EventType, ...
        "Object: " + inc.WasteLabel + " (" + inc.WasteCategory + ")", "Evidence: " + inc.EvidenceDir};
else
    incInfo = {"Incident: " + f.IncidentID};
end
lines = [{"Receipt: " + f.ReceiptNo, "Issued: " + string(f.IssuedAt) + " by " + f.IssuedBy, ...
    "Payment: " + f.PaymentStatus, "", "Fictional student: " + nm + " (" + f.StudentID + ")", "Department: " + dep, ""}, ...
    incInfo, {"", sprintf('Demonstration amount: INR %.2f', f.Amount), "", ...
    "Flagged by AI and approved by an administrator; the student was linked manually.", ...
    "No facial recognition was used. Evidence is stored only on this computer."}];
y = 0.80;
for i = 1:numel(lines)
    text(ax, 0.08, y, lines{i}, 'FontSize', 11, 'Interpreter', 'none', 'Color', [0.1 0.12 0.16]);
    y = y - 0.03;
end
out = string(file);
try
    exportgraphics(fig, file, 'ContentType', 'vector');
catch
    out = string(strrep(file, '.pdf', '.png'));
    exportgraphics(fig, char(out));
end
close(fig);
end

% ----------------------------------------------------------------- statistics
function s = scai_stats(db)
I = db.incidents;
s = struct();
s.objects = sum(db.sessions.ObjectsDetected);
s.suspected = sum(I.EventType == "SUSPECTED_LITTERING");
s.uncertain = sum(I.EventType ~= "SUSPECTED_LITTERING");
s.approved = sum(I.Status == "Approved");
s.rejected = sum(I.Status == "Rejected");
s.disposals = sum(db.disposals.Status == "VERIFIED");
s.selfCorrected = sum(I.Resolution == "SELF_CORRECTED");
s.cleanups = sum(I.Resolution == "CLEANED_BY_OTHER_PERSON") + sum(db.disposals.IsCleanup & db.disposals.Status == "VERIFIED");
s.fineTotal = sum(db.fines.Amount);
end

% ----------------------------------------------------------------- evidence (ring buffer + packages)
function ring = scai_ring_new()
ring = struct('t', zeros(0, 1), 'ann', {{}}, 'raw', {{}}, 'scale', zeros(0, 1));
end

function ring = scai_ring_push(ring, t, ann, raw, bufferSec)
ring.t(end + 1, 1) = t;
% stored at <= 480 px wide to bound memory; 'scale' maps frame coordinates to the stored copy
ring.ann{end + 1} = scai_limit_width(ann, 480);
ring.raw{end + 1} = scai_limit_width(raw, 480);
ring.scale(end + 1, 1) = size(ring.raw{end}, 2) / size(raw, 2);
keep = ring.t >= t - bufferSec;
ring.t = ring.t(keep); ring.ann = ring.ann(keep); ring.raw = ring.raw(keep); ring.scale = ring.scale(keep);
end

function [ann, raw, tt, scale] = scai_ring_at(ring, t)
ann = []; raw = []; tt = NaN; scale = 1;
if isempty(ring.t), return; end
[~, k] = min(abs(ring.t - t));
ann = ring.ann{k}; raw = ring.raw{k}; tt = ring.t(k); scale = ring.scale(k);
end

function scai_write_event_evidence(folder, ring, ev, t, cfg)
% Evidence AROUND a genuine event, taken from the in-memory ring buffer (nothing is saved while
% people merely hold or carry objects).
if ~isfolder(folder), mkdir(folder); end
names = ["pre_event.jpg", "release.jpg", "ground.jpg"];
times = [ev.tRelease - cfg.preSec, ev.tRelease, t];
for i = 1:3
    ann = scai_ring_at(ring, times(i));
    if ~isempty(ann), imwrite(ann, fullfile(folder, char(names(i))), 'Quality', cfg.jpegQuality); end
end
[~, raw, ~, scale] = scai_ring_at(ring, ev.tRelease);
if ~isempty(raw) && ~isempty(ev.personBBox)
    imwrite(scai_crop(raw, ev.personBBox * scale, 0.08), fullfile(folder, 'person.jpg'), 'Quality', cfg.jpegQuality);
end
[~, rawG, ~, scaleG] = scai_ring_at(ring, t);
if ~isempty(rawG) && ~isempty(ev.objBBox) && any(ev.objBBox)
    imwrite(scai_crop(rawG, ev.objBBox * scaleG, 0.6), fullfile(folder, 'object.jpg'), 'Quality', cfg.jpegQuality);
end
meta = struct('event', ev.state, 'object', ev.objRef, 'label', ev.label, 'category', ev.category, ...
    'person', ev.personRef, 'association', ev.assoc, 'confidence', ev.conf, 'reasons', strjoin(ev.reasons, " | "), ...
    'time', string(datetime('now')), 'note', "Tracking IDs are temporary and anonymous. No facial recognition.");
fid = fopen(fullfile(folder, 'metadata.json'), 'w');
if fid > 0, fprintf(fid, '%s', jsonencode(meta)); fclose(fid); end
end

function scai_write_post_evidence(p, ring, cfg)
if isempty(ring.t), return; end
folder = char(p.folder);
if ~isfolder(folder), mkdir(folder); end
k = find(ring.t >= p.tFrom);
if isempty(k), return; end
imwrite(ring.ann{k(end)}, fullfile(folder, 'post_event.jpg'), 'Quality', cfg.jpegQuality);
try
    vw = VideoWriter(fullfile(folder, 'clip.mp4'), 'MPEG-4');
catch
    vw = VideoWriter(fullfile(folder, 'clip.avi'), 'Motion JPEG AVI');
end
fps = max(2, min(30, (numel(k) - 1) / max(eps, ring.t(k(end)) - ring.t(k(1)))));
vw.FrameRate = fps;
open(vw);
sz = size(ring.ann{k(1)});
for i = k(:)'
    f = ring.ann{i};
    if ~isequal(size(f), sz), f = scai_resize(f, sz(1:2)); end
    writeVideo(vw, f);
end
close(vw);
end

function c = scai_crop(img, b, pad)
h = size(img, 1); w = size(img, 2);
bw = (b(3) - b(1)) * (1 + 2 * pad); bh = (b(4) - b(2)) * (1 + 2 * pad);
bw = max(bw, 96); bh = max(bh, 96);
cx = (b(1) + b(3)) / 2; cy = (b(2) + b(4)) / 2;
x1 = max(1, round(cx - bw / 2)); x2 = min(w, round(cx + bw / 2));
y1 = max(1, round(cy - bh / 2)); y2 = min(h, round(cy + bh / 2));
c = img(y1:y2, x1:x2, :);
end

function img = scai_limit_width(img, maxW)
if size(img, 2) > maxW
    img = scai_resize(img, [round(size(img, 1) * maxW / size(img, 2)), maxW]);
end
end

% ----------------------------------------------------------------- drawing
function img = scai_annotate(img, dets, an, cfg)
% Boxes are drawn into the pixels (so saved evidence shows them). Text is added with insertText
% when the Computer Vision Toolbox is installed; the live view always shows text labels on top.
H = size(img, 1); W = size(img, 2);
poly = cfg.groundPolygon .* [W H];
for i = 1:size(poly, 1)
    j = mod(i, size(poly, 1)) + 1;
    img = scai_draw_line(img, poly(i, :), poly(j, :), [110 110 110]);
end
for i = 1:size(cfg.binZones, 1)
    z = cfg.binZones(i, :) .* [W H W H];
    img = scai_draw_rect(img, z, [170 90 200], 1);
end
haveText = exist('insertText', 'file') == 2;
for i = 1:numel(dets)
    d = dets(i);
    img = scai_draw_rect(img, d.bbox, scai_kind_color(d.kind), 2);
    if haveText
        try
            img = insertText(img, [d.bbox(1), max(1, d.bbox(2) - 18)], char(scai_label_text(d, an)), ...
                'FontSize', 11, 'BoxColor', scai_kind_color(d.kind), 'TextColor', 'white', 'BoxOpacity', 0.8);
        catch
        end
    end
end
end

function txt = scai_label_text(d, an)
if d.kind == "person"
    txt = sprintf('PERSON %s %.2f', d.ref, d.score);
    return
end
txt = sprintf('%s %s %.2f', d.ref, d.label, d.score);
k = scai_an_find(an, d.trackId);
if k > 0
    st = an.objects(k).state;
    if any(st == ["OBJECT_HELD", "OBJECT_CARRIED"])
        txt = [txt ' | ' char(erase(st, "OBJECT_")) ' (in use)'];
    elseif st ~= "OBJECT_DETECTED"
        txt = [txt ' | ' char(st)];
    end
end
if d.lowVis, txt = [txt ' | LOW VISIBILITY']; end
if d.kind == "item", txt = [txt ' (non-waste)']; end
end

function img = scai_draw_rect(img, b, rgb, th)
H = size(img, 1); W = size(img, 2);
x1 = max(1, round(b(1))); y1 = max(1, round(b(2))); x2 = min(W, round(b(3))); y2 = min(H, round(b(4)));
if x2 <= x1 || y2 <= y1, return; end
for c = 1:3
    v = cast(rgb(c), 'like', img);
    img(y1:min(H, y1 + th - 1), x1:x2, c) = v;
    img(max(1, y2 - th + 1):y2, x1:x2, c) = v;
    img(y1:y2, x1:min(W, x1 + th - 1), c) = v;
    img(y1:y2, max(1, x2 - th + 1):x2, c) = v;
end
end

function img = scai_draw_line(img, p1, p2, rgb)
H = size(img, 1); W = size(img, 2);
n = max(2, ceil(max(abs(p2 - p1))));
x = round(linspace(p1(1), p2(1), n)); y = round(linspace(p1(2), p2(2), n));
ok = x >= 1 & x <= W & y >= 1 & y <= H;
x = x(ok); y = y(ok);
for c = 1:3
    idx = sub2ind([H W 3], y, x, c * ones(size(x)));
    img(idx) = cast(rgb(c), 'like', img);
end
end

% ----------------------------------------------------------------- small helpers
function s = scai_or(a, b)
a = string(a);
if isempty(a) || ismissing(a) || strlength(a) == 0, s = string(b); else, s = a; end
end

function v = scai_or_vec(a, b)
v = string(a);
v(ismissing(v) | strlength(v) == 0) = string(b);
end

function s = scai_mat2str(M)
if isempty(M), s = ""; return; end
rows = strings(size(M, 1), 1);
for i = 1:size(M, 1), rows(i) = strjoin(string(round(M(i, :), 4)), " "); end
s = strjoin(rows, "; ");
end

function M = scai_parse_matrix(txt, nCols)
txt = strtrim(string(txt));
M = zeros(0, nCols);
if strlength(txt) == 0, return; end
parts = split(txt, ";");
for i = 1:numel(parts)
    v = str2double(split(strtrim(replace(parts(i), ",", " "))));
    v = v(~isnan(v));
    if numel(v) ~= nCols
        error('Each entry needs %d numbers: "%s"', nCols, parts(i));
    end
    M(end + 1, :) = v(:).'; %#ok<AGROW>
end
end

% =====================================================================================
%                          DETECTION TEST ON IMAGE FILES
% =====================================================================================
function scai_detect_folder(rootDir, folder, backend)
% Runs the SAME code the live monitor uses (scai_detect -> tracker -> track-label voting) on every
% image of a folder. Each image is fed 3 times, like a still camera, so the tracker IDs and the
% voted labels are shown. Writes annotated images and detections.csv into <folder>/results_<backend>.
if nargin < 2 || strlength(string(folder)) == 0, folder = fullfile(rootDir, 'test_images'); end
cfg = scai_default_config(rootDir);
if nargin >= 3, cfg.detector = string(backend); end
tax = scai_taxonomy();
t0 = tic; det = scai_init_detector(cfg, tax); loadSec = toc(t0);
fprintf('\nDetector: %s (%s) loaded in %.2f s\n%s\n', det.type, det.status, loadSec, det.message);
if det.status ~= "ready", return; end
outDir = fullfile(char(folder), ['results_' char(det.type)]);
if ~isfolder(outDir), mkdir(outDir); end
files = [dir(fullfile(char(folder), '*.jpg')); dir(fullfile(char(folder), '*.png'))];
rows = cell(0, 10); times = [];
for f = files'
    img = imread(fullfile(f.folder, f.name));
    if size(img, 3) == 1, img = repmat(img, 1, 1, 3); end
    img = scai_limit_width(img, 960);
    t1 = tic; dets = scai_detect(det, img, cfg); ms = toc(t1) * 1000; times(end + 1) = ms; %#ok<AGROW>
    tr = scai_tracker_new(); idn = scai_identity_new(); tracked = dets;
    for k = 1:3                                            % still camera: same frame 3 times
        [tr, tracked] = scai_tracker_update(tr, dets, k / 15, cfg);
        [idn, tracked] = scai_identity_apply(idn, tracked, img, k / 15, cfg);
    end
    fprintf('\n%s  (%d detections, %.0f ms)\n', f.name, numel(dets), ms);
    for i = 1:numel(dets)
        d = dets(i); k = find(arrayfun(@(x) isequal(x.bbox, d.bbox), tracked), 1);
        if isempty(k), tid = NaN; voted = "(dropped by tracker)"; else, tid = tracked(k).trackId; voted = tracked(k).label; end
        fprintf('   %-22s model="%s" %.2f  box=[%s]  track=%d  pipeline label="%s"\n', d.label, d.modelLabel, ...
            d.score, num2str(round(d.bbox)), tid, voted);
        rows(end + 1, :) = {f.name, d.label, d.modelLabel, d.category, round(d.score, 3), ...
            mat2str(round(d.bbox)), tid, voted, round(ms), char(det.type)}; %#ok<AGROW>
        if ~isempty(k), tracked(k).ref = "#" + tid; end
    end
    for i = 1:numel(tracked), if strlength(tracked(i).ref) == 0, tracked(i).ref = "#" + tracked(i).trackId; end, end
    imwrite(scai_annotate(img, tracked, scai_analyzer_new(cfg), cfg), fullfile(outDir, f.name), 'Quality', 90);
end
T = cell2table(rows, 'VariableNames', {'image', 'label', 'model_label', 'category', 'score', 'bbox_xyxy', ...
    'track_id', 'pipeline_label', 'detect_ms', 'backend'});
writetable(T, fullfile(outDir, 'detections.csv'));
fprintf('\n%d images, %d detections. Detection time per image: mean %.0f ms, min %.0f, max %.0f (incl. first-call warm-up)\n', ...
    numel(files), height(T), mean(times), min(times), max(times));
fprintf('Annotated images + detections.csv saved in %s\n', outDir);
end

% =====================================================================================
%                                   SELF TEST
% =====================================================================================
function scai_selftest()
% Logic tests that need no camera, GUI or toolbox (synthetic trajectories, like the Python tests).
fprintf('\nSmart Campus AI - MATLAB self test\n===================================\n');
cfg = scai_default_config(tempdir);
pass = 0; fail = 0;
H = 720; W = 1280; FPS = 15;
P = @(id, x) scai_test_det("person", "person", "PERSON", [x 100 x + 260 700], id);
B = @(id, cx, by) scai_test_det("waste", "plastic bottle", "PLASTIC_WASTE", [cx - 10 by - 40 cx + 10 by], id);
BIN = scai_test_det("bin", "dustbin", "DUSTBIN", [700 450 860 700], 50);

% 1) holding still for 10 s -> held, no event
F = {};
for i = 1:150, F{end + 1} = [P(1, 400), B(7, 520, 340)]; end %#ok<AGROW>
[an, ev] = runFrames(F, cfg);
check('holding a bottle 10 s gives no event', isempty(ev) && any([an.log.value] == "OBJECT_HELD"));

% 2) slowly lowering a held bottle (hand speed) -> no release
F = {};
for i = 1:20, F{end + 1} = [P(1, 400), B(7, 520, 340)]; end %#ok<AGROW>
for i = 1:30, F{end + 1} = [P(1, 400), B(7, 520, 340 + 6 * i)]; end %#ok<AGROW>
[~, ev] = runFrames(F, cfg);
check('slowly lowering a held bottle is not a drop', isempty(ev));

% 3) walking with the bottle -> carried, no event
F = {};
for i = 1:20, F{end + 1} = [P(1, 400), B(7, 520, 340)]; end %#ok<AGROW>
for i = 1:60, F{end + 1} = [P(1, 400 + 8 * i), B(7, 520 + 8 * i, 340)]; end %#ok<AGROW>
[an, ev] = runFrames(F, cfg);
check('carrying a bottle gives no event', isempty(ev) && any([an.log.value] == "OBJECT_CARRIED"));

% 4) fast drop onto the floor -> exactly one event (UNCERTAIN by default: body association only)
F = dropFrames(400, 520, 340, 650, P, B, {});
[~, ev] = runFrames(F, cfg);
inc = ev(ismember(string({ev.state}), ["SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"]));
check('a drop raises exactly one event', numel(inc) == 1);
check('without hands the drop is UNCERTAIN (not fineable)', numel(inc) == 1 && inc(1).state == "UNCERTAIN");
cfg2 = cfg; cfg2.allowBodyAssociation = true;
[~, ev] = runFrames(F, cfg2);
inc = ev(ismember(string({ev.state}), ["SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"]));
check('with body association allowed the drop is SUSPECTED_LITTERING', numel(inc) == 1 && inc(1).state == "SUSPECTED_LITTERING");

% 5) self-correction / cleanup
F = dropFrames(400, 520, 340, 650, P, B, {});
for i = 1:15, F{end + 1} = [P(1, 400), B(7, 520, 650 - 15 * i)]; end %#ok<AGROW>
cfg3 = cfg2; cfg3.correctionWindow = 30;
[~, ev] = runFrames(F, cfg3);
res = [ev(string({ev.state}) == "RESOLUTION").resolution];
check('same person picking it up is SELF_CORRECTED', isequal(res, "SELF_CORRECTED"));
F = dropFrames(400, 520, 340, 650, P, B, {});
for i = 1:15, F{end + 1} = [P(1, 60), P(2, 420), B(7, 520, 650 - 15 * i)]; end %#ok<AGROW>
[~, ev] = runFrames(F, cfg3);
res = [ev(string({ev.state}) == "RESOLUTION").resolution];
check('another person picking it up is CLEANED_BY_OTHER_PERSON', isequal(res, "CLEANED_BY_OTHER_PERSON"));

% 6) proper disposal into a bin -> DISPOSED, no incident
F = {};
for i = 1:22, F{end + 1} = [P(1, 400), B(7, 600, 340), BIN]; end %#ok<AGROW>
pts = [650 330; 700 340; 740 380; 770 440; 780 480];
for i = 1:size(pts, 1), F{end + 1} = [P(1, 400), B(7, pts(i, 1), pts(i, 2)), BIN]; end %#ok<AGROW>
for i = 1:60, F{end + 1} = [P(1, 400), BIN]; end %#ok<AGROW>
[~, ev] = runFrames(F, cfg);
inc = ev(ismember(string({ev.state}), ["SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"]));
disp_ = ev(string({ev.state}) == "DISPOSED_IN_DUSTBIN");
check('throwing into the dustbin is PROPER disposal, no incident', isempty(inc) && numel(disp_) == 1 && disp_(1).verified);

% 7) passing in front of the bin -> nothing
F = {};
for i = 1:20, F{end + 1} = [P(1, 400), B(7, 520, 620)]; end %#ok<AGROW>
for i = 1:60, F{end + 1} = [P(1, 400 + 8 * i), B(7, 520 + 8 * i, 620), BIN]; end %#ok<AGROW>
[~, ev] = runFrames(F, cfg);
check('passing in front of a bin is not disposal', ~any(string({ev.state}) == "DISPOSED_IN_DUSTBIN"));

% 8) fall with nobody in view -> UNKNOWN_PERSON
F = {};
for i = 1:40, F{end + 1} = B(7, 520, 200); end %#ok<AGROW>
y = 200;
while y < 650, y = min(650, y + 45); F{end + 1} = B(7, 520, y); end %#ok<AGROW>
for i = 1:20, F{end + 1} = B(7, 520, 650); end %#ok<AGROW>
[~, ev] = runFrames(F, cfg);
check('a fall with nobody visible is UNKNOWN_PERSON', numel(ev) == 1 && ev(1).state == "UNKNOWN_PERSON");

% 9) fine rules (backend)
db = scai_empty_db(cfg);
mk = @(id, type, status, res, sid, pref) {id, datetime('now'), type, "plastic bottle", "PLASTIC_WASTE", pref, "W-001", ...
    "BODY", 0.5, 0.6, status, res, "test fixture", "", sid, "admin", datetime('now'), ""};
db.incidents(end + 1, :) = mk("INC-A", "SUSPECTED_LITTERING", "Approved", "UNRESOLVED", "1XX22AI001", "P-001");
db.incidents(end + 1, :) = mk("INC-B", "UNCERTAIN", "Approved", "UNRESOLVED", "1XX22AI001", "P-001");
db.incidents(end + 1, :) = mk("INC-C", "SUSPECTED_LITTERING", "Approved", "DISPOSED_IN_DUSTBIN", "1XX22AI001", "P-001");
db.incidents(end + 1, :) = mk("INC-D", "SUSPECTED_LITTERING", "Approved", "UNRESOLVED", "", "P-001");
db.incidents(end + 1, :) = mk("INC-E", "SUSPECTED_LITTERING", "Pending Review", "UNRESOLVED", "1XX22AI001", "P-001");
db.incidents(end + 1, :) = mk("INC-F", "SUSPECTED_LITTERING", "Approved", "CLEANED_BY_OTHER_PERSON", "1XX22AI001", "P-001");
db.incidents(end + 1, :) = mk("INC-G", "UNKNOWN_PERSON", "Approved", "UNRESOLVED", "1XX22AI001", "");
db.disposals(end + 1, :) = {"DSP-X", datetime('now'), "VERIFIED", "PROPER_WASTE_DISPOSAL", "ENTERED_BIN_OPENING", ...
    "plastic bottle", "PLASTIC_WASTE", "W-002", "", "B-001", false, "", ""};
[db, ok] = scai_issue_fine(db, "INC-A", 200, "admin", cfg);
check('approved suspected littering with a linked student can be fined', ok);
[~, ok2] = scai_issue_fine(db, "INC-A", 200, "admin", cfg);
check('one fine per incident', ~ok2);
names = ["INC-B", "INC-C", "INC-D", "INC-E", "INC-F", "INC-G", "DSP-X"];
why = ["uncertain", "disposed", "no student", "not approved", "cleanup", "unknown person", "disposal record"];
for i = 1:numel(names)
    [~, okX] = scai_issue_fine(db, names(i), 200, "admin", cfg);
    check("no fine for " + why(i), ~okX);
end

db.incidents(end + 1, :) = mk("INC-H", "SUSPECTED_LITTERING", "Approved", "OBSERVING", "1XX22AI001", "P-001");
db.incidents(end + 1, :) = mk("INC-I", "SUSPECTED_LITTERING", "Approved", "OBSERVATION_INTERRUPTED", "1XX22AI001", "P-001");
[~, okH] = scai_issue_fine(db, "INC-H", 200, "admin", cfg);
check('no fine while the correction window is still open', ~okH);
[~, okI] = scai_issue_fine(db, "INC-I", 200, "admin", cfg);
check('no fine when the observation was interrupted', ~okI);

% 13) object already lying on the ground, nobody dropping it -> nobody blamed, no event
F = {};
for i = 1:90, F{end + 1} = [P(1, 900), B(7, 300, 650)]; end %#ok<AGROW>
for i = 1:60, F{end + 1} = [P(1, 900 - 10 * i), B(7, 300, 650)]; end %#ok<AGROW>   % person walks past it
[~, ev] = runFrames(F, cfg);
check('object already on the ground (drop not seen) raises no event', isempty(ev));

% 14) person walks out of view while still holding the bottle -> no event
F = {};
for i = 1:20, F{end + 1} = [P(1, 800), B(7, 920, 340)]; end %#ok<AGROW>
for i = 1:30, F{end + 1} = [P(1, 800 + 15 * i), B(7, 920 + 15 * i, 340)]; end %#ok<AGROW>
for i = 1:60, F{end + 1} = scai_det_empty(); end %#ok<AGROW>   % nobody and nothing in view
[~, ev] = runFrames(F, cfg);
check('leaving the view while holding the bottle raises no event', isempty(ev));

% 15) dropper leaves, a different person arrives -> event stays with the dropper
F = dropFrames(400, 520, 340, 650, P, B, {});
F = F(1:end - 20);
for i = 1:3, F{end + 1} = [P(1, 400), B(7, 520, 650)]; end %#ok<AGROW>
for i = 1:25, F{end + 1} = [P(2, 860), B(7, 520, 650)]; end %#ok<AGROW>
[~, ev] = runFrames(F, cfg);
inc = ev(ismember(string({ev.state}), ["SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"]));
check('event is never re-assigned to a person who arrives later', numel(inc) == 1 && inc(1).personRef == "P-001");

% 16) two people, two bottles, only the second person drops -> one event, right person, right object
F = {};
for i = 1:22, F{end + 1} = [P(1, 100), B(7, 220, 340), P(2, 700), B(8, 820, 340)]; end %#ok<AGROW>
y = 340;
while y < 650, y = min(650, y + 45); F{end + 1} = [P(1, 100), B(7, 220, 340), P(2, 700), B(8, 820, y)]; end %#ok<AGROW>
for i = 1:20, F{end + 1} = [P(1, 100), B(7, 220, 340), P(2, 700), B(8, 820, 650)]; end %#ok<AGROW>
[~, ev] = runFrames(F, cfg);
inc = ev(ismember(string({ev.state}), ["SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"]));
check('two people: exactly one event, for the person who dropped', numel(inc) == 1 && inc(1).personRef == "P-002" && ...
    inc(1).objRef == "W-008");

% 17) no duplicate incident while the dropped object keeps lying there
F = dropFrames(400, 520, 340, 650, P, B, {});
for i = 1:330, F{end + 1} = [P(1, 400), B(7, 520, 650)]; end %#ok<AGROW>
cfg4 = cfg; cfg4.correctionWindow = 10;
[~, ev] = runFrames(F, cfg4);
inc = ev(ismember(string({ev.state}), ["SUSPECTED_LITTERING", "UNCERTAIN", "UNKNOWN_PERSON"]));
res = [ev(string({ev.state}) == "RESOLUTION").resolution];
check('no duplicate incident for the same dropped object', numel(inc) == 1 && isequal(res, "UNRESOLVED"));

% 18) tracker keeps two side-by-side objects apart and never mixes people with objects
tr = scai_tracker_new(); okIds = true;
for i = 1:15
    d = [scai_test_det("waste", "plastic bottle", "PLASTIC_WASTE", [100 + 4 * i 100 140 + 4 * i 180], NaN), ...
        scai_test_det("waste", "plastic bottle", "PLASTIC_WASTE", [150 + 4 * i 100 190 + 4 * i 180], NaN), ...
        scai_test_det("person", "person", "PERSON", [90 + 4 * i 60 200 + 4 * i 400], NaN)];
    [tr, d] = scai_tracker_update(tr, d, i / FPS, cfg);
    if i == 1, first = [d.trackId]; end
    okIds = okIds && numel(d) == 3 && isequal([d.trackId], first);
end
check('tracker keeps 2 nearby objects + 1 person on separate, stable IDs', okIds && numel(unique(first)) == 3);

% 10) detection decoding + NMS
Y = zeros(6, 3);                                      % 2 classes, 3 anchors
Y(:, 1) = [100 100 40 80 0.9 0.1]; Y(:, 2) = [102 101 40 80 0.8 0.1]; Y(:, 3) = [300 200 50 50 0.05 0.7];
[b, s, c] = scai_decode_yolo(Y, 2, 0.25, 0.5, 1, 0, 0, false);
check('decode keeps 2 boxes after NMS', size(b, 1) == 2 && abs(s(1) - 0.9) < 1e-9 && c(2) == 2);
[lb, r, pl, pt] = scai_letterbox(uint8(zeros(540, 960, 3)), 640);
check('letterbox geometry matches Ultralytics', isequal(size(lb), [640 640 3]) && abs(r - 640 / 960) < 1e-9 && pl == 0 && pt == 140);

% 11) tracker keeps the same ID while an object moves
tr = scai_tracker_new(); ids = zeros(1, 10);
for i = 1:10
    d = scai_test_det("waste", "plastic bottle", "PLASTIC_WASTE", [100 + 5 * i 100 140 + 5 * i 180], NaN);
    d.score = 0.6;
    [tr, d] = scai_tracker_update(tr, d, i / FPS, cfg);
    ids(i) = d.trackId;
end
check('tracker keeps one ID for a moving object', all(ids == ids(1)));

% 12) persistence round trip
f = fullfile(tempdir, 'scai_selftest_db.mat');
scai_save_db(f, db); db2 = scai_load_db(f, cfg);
check('data persists across save / load', height(db2.fines) == height(db.fines) && height(db2.students) == 5);
delete(f);

fprintf('-----------------------------------\n%d passed, %d failed\n', pass, fail);

    function check(name, cond)
        if cond, pass = pass + 1; fprintf('  PASS  %s\n', name);
        else, fail = fail + 1; fprintf('  FAIL  %s\n', name);
        end
    end

    function [an, events] = runFrames(frames, c)
        an = scai_analyzer_new(c);
        events = scai_event('NORMAL', scai_obj_template(), an); events = events([]);
        for k = 1:numel(frames)
            [an, e] = scai_analyzer_update(an, frames{k}, k / FPS, [H W 3], c);
            events = [events, e]; %#ok<AGROW>
        end
    end

    function F = dropFrames(px, ox, oy, landY, P, B, F)
        for k = 1:22, F{end + 1} = [P(1, px), B(7, ox, oy)]; end %#ok<AGROW>
        yy = oy;
        while yy < landY
            yy = min(landY, yy + 45);
            F{end + 1} = [P(1, px), B(7, ox, yy)]; %#ok<AGROW>
        end
        for k = 1:20, F{end + 1} = [P(1, px), B(7, ox, landY)]; end %#ok<AGROW>
    end
end

function d = scai_test_det(kind, label, category, bbox, id)
d = scai_det_make(bbox, 0.7, label, label, category);
d.kind = string(kind); d.trackId = id;
if ~isnan(id)
    switch string(kind)
        case "person", d.ref = sprintf("P-%03d", id);
        case "bin", d.ref = "B-001";
        otherwise, d.ref = sprintf("W-%03d", id);
    end
end
end
