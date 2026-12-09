import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from dashboards import components as ui
from dashboards import theme
from database.db import get_setting, set_setting
from services import incidents as svc

theme.hero("Administrator Console", "Live monitoring · incident management · demonstration fines")
admin = ui.require_admin()

tab_over, tab_live, tab_inc, tab_disp, tab_fines, tab_settings = st.tabs(
    ["📊 Overview", "🎥 Live Monitoring", "🧾 Incident Management", "♻️ Proper Waste Disposal",
     "💳 Fines & Receipts", "⚙️ Settings"])


def _time(iso: str | None) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %I:%M:%S %p")
    except (TypeError, ValueError):
        return iso or "-"


# --------------------------------------------------------------- overview
with tab_over:
    s = svc.stats()
    c = st.columns(5)
    theme.kpi(c[0], "Detections", f"{s['person_detections'] + s['waste_detections']:,}",
              f"{s['person_detections']:,} person · {s['waste_detections']:,} waste", True)
    theme.kpi(c[1], "Incidents", s["incidents"], "raised by AI", True)
    theme.kpi(c[2], "Awaiting", s["awaiting"], "need a decision", True)
    theme.kpi(c[3], "Confirmed", s["confirmed"], f"{s['confirmed_unassigned']} unknown student", True)
    theme.kpi(c[4], "Demo fines", f"₹{s['fines_total']:,.0f}", f"{s['fines']} receipts", True)
    st.write("")
    incs = pd.DataFrame(svc.list_incidents())
    if incs.empty:
        theme.note("No incidents yet. Start <b>Live Monitoring</b> (or the <b>AI Test Lab</b>) and stage a "
                   "bottle drop to generate one.")
    else:
        l, r = st.columns(2)
        with l:
            fig = px.pie(incs, names="status", hole=.55, color="status", color_discrete_map=theme.CHART_COLORS,
                         title="Verification status")
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), height=320, legend_title_text="")
            st.plotly_chart(fig, width="stretch")
        with r:
            incs["date"] = pd.to_datetime(incs["created_at"]).dt.date
            daily = incs.groupby(["date", "detection_category"]).size().reset_index(name="count")
            fig = px.bar(daily, x="date", y="count", color="detection_category",
                         color_discrete_map=theme.CHART_COLORS, title="Incidents per day by AI category")
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), height=320, legend_title_text="")
            st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------- live
with tab_live:
    mon = ui.monitor()
    ui.camera_controls(mon, "admin")

    @st.fragment(run_every=0.3)
    def live_view():
        snap = mon.snapshot()
        feed, side = st.columns([3, 1.2])
        with feed:
            ui.live_feed(mon, snap)
        with side:
            ui.live_stats(snap)
        if snap["events"]:
            with st.expander(f"Recent action events ({len(snap['events'])})", expanded=False):
                for e in reversed(snap["events"]):
                    st.markdown(f"{theme.badge(e['state'])} `{e['event_time']}` {e['object_label']} "
                                f"{e.get('object_ref') or ''} · possible person {e.get('person_ref') or '-'} "
                                f"(assoc {e['association_conf']:.2f}) · conf {e['confidence']:.2f}",
                                unsafe_allow_html=True)

    live_view()
    theme.note("Need to check what the AI sees object-by-object, or record scenario test results? "
               "Open the <b>AI Test Lab</b> page in the sidebar.")

# ----------------------------------------------------- incident management
VIEW_LABELS = {
    "AWAITING_VERIFICATION": "Awaiting verification",
    "CONFIRMED_UNASSIGNED": "Confirmed – Unknown Student",
    "CONFIRMED_ASSIGNED": "Confirmed – student associated",
    "CLOSED_NO_FINE": "Closed – rejected / self-corrected / cleaned",
    None: "All incidents",
}

with tab_inc:
    s = svc.stats()
    counts = {
        "AWAITING_VERIFICATION": s["awaiting"], "CONFIRMED_UNASSIGNED": s["confirmed_unassigned"],
        "CONFIRMED_ASSIGNED": s["confirmed"] - s["confirmed_unassigned"],
        "CLOSED_NO_FINE": s["rejected"] + s["self_corrected"] + s["cleaned_by_other"],
        None: s["incidents"],
    }
    view = st.radio("View", list(VIEW_LABELS), horizontal=True, key="inc_view",
                    format_func=lambda v: f"{VIEW_LABELS[v]} ({counts[v]})")
    incs = svc.list_incidents(view)
    if not incs:
        theme.note("No incidents in this view.")
    for inc in incs:
        name, usn = svc.student_display(inc)
        with st.container(border=True):
            c_p, c_o, c_info, c_btn = st.columns([1, 1, 3, 1.1])
            with c_p:
                ui.evidence_image(inc.get("person_photo_path"), "Person photo")
            with c_o:
                ui.evidence_image(inc.get("object_photo_path"), "Object photo")
            with c_info:
                st.markdown(
                    f"**{inc['id']}** &nbsp; {theme.badge(inc['status'])} {theme.badge(inc['detection_category'])}  \n"
                    f"**Person ID:** {inc.get('person_ref') or '-'} &nbsp;·&nbsp; **Student:** {name} "
                    f"&nbsp;·&nbsp; **USN:** {usn}  \n"
                    f"**Waste:** {inc['object_category'].replace('_', ' ').title()} ({inc.get('object_ref') or '-'})"
                    f" · {(inc.get('object_material') or '').replace('_', ' ').title()}"
                    f" &nbsp;·&nbsp; **Action:** {inc.get('activity') or inc['detection_category']}  \n"
                    f"**AI follow-up:** {svc.RESOLUTION_TEXT.get(inc.get('resolution'), inc.get('resolution'))}  \n"
                    f"**Time:** {_time(inc['event_time'])} &nbsp;·&nbsp; **Confidence:** {inc['confidence']:.2f}"
                    + (f" &nbsp;·&nbsp; **Fine:** {inc['receipt_no']}" if inc.get("receipt_no") else ""),
                    unsafe_allow_html=True)
            with c_btn:
                if st.button("View evidence", key=f"open_{inc['id']}", width="stretch",
                             type="primary" if st.session_state.get("sel_inc") == inc["id"] else "secondary"):
                    st.session_state["sel_inc"] = inc["id"]
                    st.rerun()

    sel = st.session_state.get("sel_inc")
    inc = svc.get_incident(sel) if sel else None
    if inc:
        st.divider()
        name, usn = svc.student_display(inc)
        theme.section(f"Evidence – {inc['id']}")
        ev_tabs = st.tabs(["👤 Person & 🧴 waste", "⏱️ Event timeline", "🎬 Video", "📋 Analysis"])
        with ev_tabs[0]:
            cp, co = st.columns(2)
            with cp:
                ui.evidence_image(inc.get("person_photo_path"), f"Person {inc.get('person_ref') or ''}")
                st.caption("Cropped at the moment of release. Identity is NOT determined by the system "
                           "(no facial recognition).")
            with co:
                ui.evidence_image(inc.get("object_photo_path"), f"Object {inc.get('object_ref') or ''}")
                st.caption("Cropped when the object lay on the ground.")
        with ev_tabs[1]:
            if inc.get("release_path") or inc.get("pre_event_path"):
                c1, c2 = st.columns(2)
                with c1:
                    ui.evidence_image(inc.get("pre_event_path"), "1 · Pre-event")
                    ui.evidence_image(inc.get("ground_path") or inc.get("screenshot_path"), "3 · Ground contact")
                with c2:
                    ui.evidence_image(inc.get("release_path"), "2 · Object released")
                    ui.evidence_image(inc.get("post_event_path"), "4 · Post-event")
            else:   # incidents recorded before the event-based evidence upgrade
                ui.evidence_image(inc.get("screenshot_path"), "Annotated frame at event time")
            if inc.get("frame_path") and Path(inc["frame_path"]).exists():
                with st.expander("Raw frame (no overlay)"):
                    st.image(inc["frame_path"], width="stretch")
        with ev_tabs[2]:
            if svc.evidence_exists(inc["clip_path"]):
                st.video(inc["clip_path"])
                st.caption("From ~2 s before the release to ~3 s after ground contact.")
            else:
                st.info("Clip is still being written (needs ~3 s of post-event frames) or the camera was stopped.")
        with ev_tabs[3]:
            for r in json.loads(inc["reasons"] or "[]"):
                st.markdown(f"- {r}")
            if inc["metadata_path"] and Path(inc["metadata_path"]).exists():
                with st.expander("Raw detection metadata"):
                    st.json(json.loads(Path(inc["metadata_path"]).read_text()), expanded=False)

        info, act = st.columns([1.2, 1])
        with info:
            theme.section("Incident information")
            st.markdown(f"""
| | |
|---|---|
| Incident ID | `{inc['id']}` |
| Person identity | **{name}** |
| Tracking ID | {inc.get('person_ref') or '-'} (association confidence {inc['association_conf'] or 0:.2f}) |
| Object | {inc['object_category'].replace('_', ' ').title()} ({inc.get('object_ref') or '-'}) – {(inc.get('object_material') or '-').replace('_', ' ').title()} |
| Action | {inc.get('activity') or inc['detection_category']} |
| Time | {_time(inc['event_time'])} |
| Evidence | {'Person photo + ' if inc.get('person_photo_path') else ''}{'object photo + ' if inc.get('object_photo_path') else ''}frame{' + video' if svc.evidence_exists(inc['clip_path']) else ''} |
| Student USN | {usn} |
| AI follow-up ({settings.action.observe_seconds:.0f}s watch) | {svc.RESOLUTION_TEXT.get(inc.get('resolution'), inc.get('resolution'))}{(' – ' + inc['resolution_notes']) if inc.get('resolution_notes') else ''} |
| Status | {inc['status'].replace('_', ' ').title()} |
""")
        with act:
            theme.section("Administrator actions")
            if inc["status"] == "AWAITING_VERIFICATION":
                theme.note("Confirm only if the video clearly shows the object being dropped. "
                           "Confirming does <b>not</b> identify anyone – the person stays <b>Unknown Student</b>.")
                if inc.get("resolution") in svc.NO_FINE_RESOLUTIONS:
                    st.info(f"The AI observed: {svc.RESOLUTION_TEXT[inc['resolution']]}. Check the video before deciding.")
                with st.form(f"review_{sel}"):
                    notes = st.text_area("Review notes", placeholder="What you saw in the evidence")
                    c1, c2 = st.columns(2)
                    ok = c1.form_submit_button("✔ Confirm incident", type="primary", width="stretch")
                    rej = c2.form_submit_button("✖ Reject incident", width="stretch")
                    c3, c4 = st.columns(2)
                    selfc = c3.form_submit_button("↩ Mark self-corrected", width="stretch")
                    clean = c4.form_submit_button("🧹 Cleaned by another person", width="stretch")
                if ok:
                    svc.confirm_incident(sel, admin, notes)
                    st.rerun()
                if rej:
                    svc.reject_incident(sel, admin, notes)
                    st.rerun()
                if selfc:
                    svc.mark_self_corrected(sel, admin, notes)
                    st.rerun()
                if clean:
                    svc.mark_cleaned_by_other(sel, admin, notes)
                    st.rerun()
            elif inc["status"] in ("REJECTED", "SELF_CORRECTED", "CLEANED_BY_OTHER"):
                st.markdown(f"**{inc['status'].replace('_', ' ').title()}** by **{inc['reviewed_by']}** at "
                            f"{_time(inc['reviewed_at'])} – closed, no fine possible.  \n"
                            f"Notes: {inc['review_notes'] or '-'}")
            else:
                st.markdown(f"Confirmed by **{inc['reviewed_by']}** at {_time(inc['reviewed_at'])}  \n"
                            f"Notes: {inc['review_notes'] or '-'}")
                if inc.get("receipt_no"):
                    st.success(f"Student: {name} ({usn}) · receipt {inc['receipt_no']} · "
                               f"₹{inc['fine_amount']:.0f} · {inc['fine_status']}")
                else:
                    theme.note("<b>Manually associate a student</b> only after you have identified the person "
                               "yourself from the photo/video and college records. The AI never does this.")
                    students = svc.list_students()
                    ids = [None] + [x["id"] for x in students]
                    by_id = {x["id"]: x for x in students}
                    cur = inc.get("assigned_student_id")
                    pick = st.selectbox("Student (fictional demo records)", ids,
                                        index=ids.index(cur) if cur in ids else 0, key=f"stu_{sel}",
                                        format_func=lambda i: "Unknown Student (not identified)" if i is None else
                                        f"{by_id[i]['usn']} · {by_id[i]['name']} · {by_id[i]['department']}")
                    if st.button("Save student association", key=f"assoc_{sel}", width="stretch",
                                 disabled=pick == cur):
                        svc.associate_student(sel, pick, admin)
                        st.rerun()
                    block = svc.fine_block_reason(inc)
                    if cur and block:
                        st.warning(f"Fine not possible (enforced by the backend): {block}")
                    elif cur:
                        with st.form(f"fine_{sel}"):
                            amt = st.number_input("Demo fine amount (INR)", min_value=settings.fine.min_amount,
                                                  max_value=settings.fine.max_amount,
                                                  value=svc.current_fine_amount(), step=50.0)
                            if st.form_submit_button("Generate DEMO fine + receipt", type="primary",
                                                     width="stretch"):
                                f = svc.issue_fine(sel, amt, admin)
                                st.success(f"Receipt {f['receipt_no']} generated")
                                st.rerun()
                    else:
                        st.caption("A demo fine can be generated once a student is associated.")

# ------------------------------------------------------- proper waste disposal
with tab_disp:
    st.markdown("Positive events: waste that went **into a dustbin**. These are stored separately from littering "
                "incidents (table `disposal_events`) and **can never be turned into a fine** - the backend and the "
                "database both refuse it.")
    s = svc.stats()
    c = st.columns(3)
    theme.kpi(c[0], "Proper disposals", s["disposals_verified"], "verified bin entries", True)
    theme.kpi(c[1], "Of which cleanups", s["disposals_cleanup"], "someone binned earlier litter", True)
    theme.kpi(c[2], "Unverified", s["disposals_unverified"], "vanished at the bin front - not confirmed", True)
    rows_d = svc.list_disposals()
    if not rows_d:
        theme.note("No dustbin disposals recorded yet. Make sure a dustbin is in view (shown as DUSTBIN B-xxx) "
                   "or mark a fixed dustbin zone in Settings.")
    else:
        df = pd.DataFrame([{
            "ID": r["id"], "time": _time(r["event_time"]), "status": r["status"],
            "classification": r["classification"], "waste": r["object_category"],
            "category": (r["object_material"] or "").replace("_", " ").title(),
            "person": r["person_ref"] or "not reliably associated", "bin": r["bin_ref"], "method": r["method"],
            "cleanup": "yes" if r["is_cleanup"] else "", "related incident": r["related_incident_id"] or "",
        } for r in rows_d])
        st.dataframe(df, hide_index=True, width="stretch")
        pick = st.selectbox("Evidence", [r["id"] for r in rows_d])
        r = next(x for x in rows_d if x["id"] == pick)
        e1, e2 = st.columns(2)
        with e1:
            ui.evidence_image(r.get("release_path"), "Object released / moving to the bin")
        with e2:
            ui.evidence_image(r.get("screenshot_path"), "Disposal moment")
        if svc.evidence_exists(r.get("clip_path")):
            st.video(r["clip_path"])
        for reason in json.loads(r["reasons"] or "[]"):
            st.markdown(f"- {reason}")

# ------------------------------------------------------------------ fines
with tab_fines:
    fines = svc.list_fines()
    if not fines:
        theme.note("No demonstration fines issued yet.")
    else:
        df = pd.DataFrame(fines)[["receipt_no", "incident_id", "usn", "student_name", "department", "amount",
                                  "status", "issued_at", "paid_at"]]
        st.dataframe(df, hide_index=True, width="stretch")
        rn = st.selectbox("Receipt", [f["receipt_no"] for f in fines])
        f = next(x for x in fines if x["receipt_no"] == rn)
        if f["receipt_path"] and Path(f["receipt_path"]).exists():
            st.download_button("⬇ Download PDF receipt", Path(f["receipt_path"]).read_bytes(),
                               file_name=f"{rn}.pdf", mime="application/pdf")

# --------------------------------------------------------------- settings
with tab_settings:
    theme.section("Demonstration fine")
    with st.form("fine_cfg"):
        amt = st.number_input("Default fine amount (INR)", min_value=settings.fine.min_amount,
                              max_value=settings.fine.max_amount, value=svc.current_fine_amount(), step=50.0)
        if st.form_submit_button("Save", type="primary"):
            set_setting("fine_amount", str(amt), actor=admin)
            st.success("Saved")
    theme.section("Detection model")
    from config import DETECTOR_MODES
    from services.benchmark import last_benchmark
    from services.pipeline import current_detector_mode
    mon = ui.monitor()
    cur_mode = current_detector_mode()
    running = mon.detector.mode if (mon.detector and mon.running) else None
    st.markdown(f"**Selected:** `{cur_mode}` – {DETECTOR_MODES[cur_mode]}  \n"
                f"**Running now:** {('`' + running + '` – ' + mon.detector.model_name) if running else 'camera stopped'}")
    weights = {
        "coco": (settings.model.person_model, "downloaded automatically from the official Ultralytics release "
                 "(github.com/ultralytics/assets) on first use"),
        "world": (settings.model.world_model, "downloaded automatically from the official Ultralytics release on "
                  "first use; the CLIP text encoder (~340 MB) is downloaded once by Ultralytics' `clip` package"),
        "custom": (str(settings.model.custom_waste_model), "NOT downloadable – train it yourself with "
                   "`python -m training.train` (see training/ANNOTATION_GUIDE.md)"),
    }
    bench = last_benchmark().get("results", {})
    with st.form("model_cfg"):
        pick = st.radio("Model", list(DETECTOR_MODES), index=list(DETECTOR_MODES).index(cur_mode),
                        format_func=lambda m: DETECTOR_MODES[m])
        for m, (path, how) in weights.items():
            ok = Path(path).exists()
            perf = bench.get(m, {})
            perf_txt = (f" · measured {perf['latency_ms']} ms / {perf['fps']} FPS on this laptop" if "fps" in perf
                        else "")
            st.caption(f"`{m}`: {Path(path).name} – {'✅ present' if ok else '❌ missing'} ({how}){perf_txt}")
        if st.form_submit_button("Save model selection", type="primary"):
            set_setting("detector_mode", pick, actor=admin)
            st.success(f"Saved. `{pick}` is used the next time the camera starts"
                       + (" – stop and start the camera to switch now." if mon.running else "."))
    theme.section("Ground zone calibration")
    import json as _json

    import cv2
    import numpy as np

    from ai.ground import DEFAULT_POLYGON, SETTING_KEY, GroundZone
    gz = GroundZone.from_settings()
    st.caption("Mark where the FLOOR is in this camera's view (objects count as 'on the ground' only when their "
               "bottom-centre is inside). Use a trapezoid to follow the floor's perspective. Corners are fractions "
               "of the frame (0 = left/top, 1 = right/bottom), in order: far-left, far-right, near-right, near-left.")
    snap = None
    if mon.latest_jpeg and mon.running:
        snap = cv2.imdecode(np.frombuffer(mon.latest_jpeg, np.uint8), cv2.IMREAD_COLOR)
    poly = list(gz.polygon) + [gz.polygon[-1]] * max(0, 4 - len(gz.polygon))
    with st.form("ground_cfg"):
        cols = st.columns(4)
        names = ["far-left", "far-right", "near-right", "near-left"]
        pts = []
        for i, col in enumerate(cols):
            with col:
                st.markdown(f"**{names[i]}**")
                x = st.slider("x", 0.0, 1.0, float(poly[i][0]), 0.01, key=f"gz_x{i}")
                y = st.slider("y", 0.0, 1.0, float(poly[i][1]), 0.01, key=f"gz_y{i}")
                pts.append((x, y))
        b1, b2 = st.columns(2)
        save_gz = b1.form_submit_button("Save ground zone", type="primary", width="stretch")
        reset_gz = b2.form_submit_button("Reset to default (bottom 45 %)", width="stretch")
    if save_gz:
        try:
            GroundZone(pts)
            set_setting(SETTING_KEY, _json.dumps([[round(x, 4), round(y, 4)] for x, y in pts]), actor=admin)
            st.success("Saved - applied the next time the camera starts.")
        except ValueError as exc:
            st.error(str(exc))
    if reset_gz:
        set_setting(SETTING_KEY, _json.dumps(DEFAULT_POLYGON), actor=admin)
        st.success("Reset - applied the next time the camera starts.")
    preview = snap if snap is not None else np.full((540, 960, 3), 235, np.uint8)
    GroundZone(pts).draw(preview, color=(0, 160, 255))
    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
             caption="Preview on the live camera frame" if snap is not None
             else "Start the camera to preview the zone on the real view", width="stretch")
    theme.section("Fixed dustbin zones")
    st.caption("Optional: mark where dustbins stand in this camera's view. Disposals into a marked zone are "
               "recognised even when the detector misses the bin or a person stands in front of it. Each zone is "
               "the bin's outline (x1, y1 = top-left, x2, y2 = bottom-right, fractions of the frame).")
    zones = json.loads(get_setting("bin_zones", "[]") or "[]")
    with st.form("bin_zones"):
        new_zones = []
        for i in range(2):
            z = zones[i] if i < len(zones) else [0.6, 0.55, 0.75, 0.95]
            on = st.checkbox(f"Dustbin zone {i + 1}", value=i < len(zones), key=f"bz_on{i}")
            cz = st.columns(4)
            vals = [cz[j].slider(lbl, 0.0, 1.0, float(z[j]), 0.01, key=f"bz{i}{j}")
                    for j, lbl in enumerate(("x1", "y1", "x2", "y2"))]
            if on and vals[2] > vals[0] and vals[3] > vals[1]:
                new_zones.append([round(v, 4) for v in vals])
        if st.form_submit_button("Save dustbin zones", type="primary"):
            set_setting("bin_zones", json.dumps(new_zones), actor=admin)
            st.success(f"Saved {len(new_zones)} zone(s) - applied the next time the camera starts.")
    theme.section("Supported classes")
    ui.supported_classes_note(mon)
    theme.section("AI thresholds (read-only - edit config.py)")
    st.json({"model": {**{k: str(v) for k, v in vars(settings.model).items()}, "thresholds": settings.model.thresholds, "imgsz": settings.model.imgsz},
             "action_analysis": vars(settings.action), "evidence": vars(settings.evidence)}, expanded=False)
    theme.section("Students (fictional)")
    st.dataframe(pd.DataFrame(svc.list_students()), hide_index=True, width="stretch")
