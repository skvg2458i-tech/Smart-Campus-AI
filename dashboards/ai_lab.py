import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboards import components as ui
from dashboards import theme
from services import incidents as svc
from services import object_tests as ot
from services.test_lab import SCENARIOS, run_result

theme.hero("AI Test Lab", "What the webcam AI really detects · object checklist · scenario tests · reports")
admin = ui.require_admin()
mon = ui.monitor()

ui.camera_controls(mon, "lab")
ui.supported_classes_note(mon)


@st.fragment(run_every=0.5)  # slower refresh leaves more CPU for YOLO
def lab_view():
    snap = mon.snapshot()
    # The controls below this fragment are drawn once per full rerun; refresh them when the
    # camera finishes starting / stops, so the record buttons and the class list stay correct.
    if st.session_state.get("lab_cam_running") != snap["running"]:
        st.session_state["lab_cam_running"] = snap["running"]
        st.rerun(scope="app")
    feed, side = st.columns([3, 1.2])
    with feed:
        ui.live_feed(mon, snap)
    with side:
        ui.live_stats(snap)
    theme.section("Detections in the current frame")
    ui.detections_table(snap)

    # ---- scenario recording window
    rec = st.session_state.get("lab_rec")
    if rec:
        left = rec["t1"] - time.time()
        if left > 0 and mon.running:
            st.warning(f"⏺ Recording scenario {rec['scenario']} – {SCENARIOS[rec['scenario']]['title']}: "
                       f"{left:4.1f} s left. Perform the scenario now.")
        else:
            st.session_state.pop("lab_rec")
            if mon.pipeline is None:
                st.error("Camera stopped before the window ended - run not recorded.")
            else:
                result = run_result(rec["scenario"], mon.pipeline, rec["t0"], min(time.time(), rec["t1"]),
                                    admin, rec.get("notes", ""))
                svc.save_test_run(result)
                st.session_state["lab_last"] = result
            st.rerun(scope="app")

    # ---- object checklist recording window
    orec = st.session_state.get("obj_rec")
    if orec:
        left = orec["t1"] - time.time()
        if left > 0 and mon.running:
            st.warning(f"⏺ Testing **{orec['item']}**: {left:4.1f} s left. Hold / place the real object in view.")
        else:
            st.session_state.pop("obj_rec")
            if mon.pipeline is None or mon.detector is None:
                st.error("Camera stopped before the window ended - test not recorded.")
            else:
                run = ot.evaluate(orec["item"], mon.pipeline, mon.detector, orec["t0"],
                                  min(time.time(), orec["t1"]), admin, orec.get("notes", ""))
                svc.save_object_test(run)
                st.session_state["obj_last"] = run
            st.rerun(scope="app")


lab_view()

st.divider()
t_obj, t_sc, t_unk, t_rep = st.tabs(["🧪 Object checklist", "🎬 Scenario tests", "❓ Unknown objects",
                                     "📄 Report & performance"])

# ------------------------------------------------------------ object checklist
with t_obj:
    st.markdown("Hold or place one **real** object in view, press **Test object**, keep it visible for the window. "
                "The verdict uses only what the running model detected. Items the model has no class for are "
                "marked **UNSUPPORTED** (record that with the second button, no camera needed).")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        item = st.selectbox("Object", [i for i, _ in ot.CHECKLIST], key="obj_item")
        st.caption(f"Counts as detected when labelled: **{', '.join(ot.expected_for(item))}**")
        if mon.detector:
            sup = ot.is_supported(item, mon.detector)
            st.markdown(("✅ supported" if sup else "⛔ not supported") + f" by the running model "
                        f"(`{mon.detector.mode}`)")
    with c2:
        secs = st.slider("Window (seconds)", 5, 30, 10, key="obj_secs")
        onotes = st.text_input("Notes", placeholder="e.g. crumpled, 1 m away, dim light", key="obj_notes")
        busy = bool(st.session_state.get("obj_rec") or st.session_state.get("lab_rec"))
        if st.button("⏺ Test object", type="primary", width="stretch", disabled=busy or not mon.running):
            now = time.time()
            st.session_state["obj_rec"] = {"item": item, "t0": now, "t1": now + secs, "notes": onotes}
            st.rerun()
        if st.button("Record as UNSUPPORTED by this model", width="stretch",
                     disabled=not (mon.detector and not ot.is_supported(item, mon.detector))):
            svc.save_object_test(ot.unsupported_run(item, mon.detector, admin))
            st.rerun()
        if not mon.running:
            st.caption("Start the camera first.")
    last = st.session_state.get("obj_last")
    if last:
        fn = {"PASS": st.success, "FAIL": st.error}.get(last["verdict"], st.info)
        fn(f"{last['item']} ({last['mode']}): **{last['verdict']}** – {last['reason']}")
        if last["observed"]:
            st.dataframe(pd.DataFrame([{"label": k, **v} for k, v in last["observed"].items()]),
                         hide_index=True, width="stretch")
    tests = svc.list_object_tests()
    if tests:
        df = pd.DataFrame(tests)
        st.dataframe(df[["id", "item", "mode", "verdict", "hit_frames", "frames", "best_conf", "reason", "started_at"]],
                     hide_index=True, width="stretch")

# ------------------------------------------------------------ scenario tests
with t_sc:
    c1, c2 = st.columns([1.4, 1])
    with c1:
        sc = st.selectbox("Scenario", list(SCENARIOS), format_func=lambda k: f"{k}. {SCENARIOS[k]['title']}")
        st.markdown(f"**How to perform:** {SCENARIOS[sc]['how']}  \n**Expected:** {SCENARIOS[sc]['expected']}")
    with c2:
        secs = st.slider("Recording window (seconds)", 8, 90, 20)
        notes = st.text_input("Notes (optional)", placeholder="e.g. lighting, distance, bottle type")
        busy = bool(st.session_state.get("obj_rec") or st.session_state.get("lab_rec"))
        if st.button("⏺ Start recording this scenario", type="primary", width="stretch",
                     disabled=busy or not mon.running):
            now = time.time()
            st.session_state["lab_rec"] = {"scenario": sc, "t0": now, "t1": now + secs, "notes": notes}
            st.rerun()
        if not mon.running:
            st.caption("Start the camera first.")
    last = st.session_state.get("lab_last")
    if last:
        (st.success if last["verdict"] == "PASS" else st.error)(
            f"{last['scenario']}: **{last['verdict']}** – {last['reason']}")
        with st.expander("What the pipeline observed in that window"):
            st.json(last["observed"], expanded=False)
    runs = svc.list_test_runs()
    if not runs:
        theme.note("No scenario runs recorded yet. Results are stored in SQLite (table <code>test_runs</code>).")
    else:
        df = pd.DataFrame(runs)
        st.dataframe(df[["id", "scenario", "verdict", "reason", "started_at", "notes"]], hide_index=True,
                     width="stretch")
        pick = st.selectbox("Inspect run", [r["id"] for r in runs])
        st.json(json.loads(next(r for r in runs if r["id"] == pick)["observed"]), expanded=False)

# ------------------------------------------------------------ unknown objects
with t_unk:
    st.markdown("Objects the detector could localise but **not name confidently** are saved here for review. "
                "They are never treated as waste. *Model hint* is the low-confidence name the model leaned towards "
                "– it is shown for transparency and is not trusted.")
    objs = svc.list_unknown_objects(30)
    if not objs:
        theme.note("No unknown objects saved yet (YOLO-World mode only).")
    for row in [objs[i:i + 3] for i in range(0, len(objs), 3)]:
        cols = st.columns(3)
        for col, o in zip(cols, row):
            with col, st.container(border=True):
                if Path(o["image_path"]).exists():
                    st.image(o["mask_path"] if o.get("mask_path") and Path(o["mask_path"]).exists()
                             else o["image_path"], width="stretch")
                st.caption(f"{o['ref']} · {o['seen_at']} · conf {o['confidence']:.2f} · model hint: "
                           f"{o['model_guess'] or '-'}" + (f" · reviewed: **{o['review_label']}**"
                                                         if o.get("review_label") else ""))
                lbl = st.text_input("What is it?", key=f"unk_lbl_{o['id']}", value=o.get("review_label") or "")
                b1, b2 = st.columns(2)
                if b1.button("Save label", key=f"unk_save_{o['id']}", width="stretch") and lbl:
                    svc.review_unknown_object(o["id"], lbl, admin)
                    st.rerun()
                if b2.button("SAM 2 outline", key=f"unk_sam_{o['id']}", width="stretch",
                             help="Segments the object's boundary with SAM 2.1-tiny (~3 s on CPU). "
                                  "Segmentation does NOT identify what the object is."):
                    from services.segmentation import outline_unknown
                    with st.spinner("Running SAM 2 (CPU)…"):
                        path = outline_unknown(o)
                    if path:
                        svc.set_unknown_mask(o["id"], path)
                    st.rerun()

# ------------------------------------------------------------ report
with t_rep:
    from services.benchmark import last_benchmark
    bench = last_benchmark()
    if bench:
        theme.section(f"Measured performance ({bench['measured_at']})")
        st.dataframe(pd.DataFrame([{"mode": m, **v} for m, v in bench["results"].items()]), hide_index=True,
                     width="stretch")
    st.caption("Re-measure with `python cli.py benchmark` while the camera is stopped.")
    theme.section("Detection test report")
    tests = svc.list_object_tests()
    md, data = ot.build_report(tests, {m: v for m, v in (bench.get("results") or {}).items() if "fps" in v})
    st.markdown(md)
    if st.button("💾 Save report to reports/", type="primary"):
        mdp, jsp = ot.save_report(md, data)
        st.success(f"Saved {Path(mdp).name} and {Path(jsp).name}")
    st.download_button("⬇ Download report (.md)", md, file_name="detection_test_report.md")
