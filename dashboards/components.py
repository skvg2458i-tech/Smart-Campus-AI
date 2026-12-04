"""Shared Streamlit pieces: admin sign-in gate, the single camera service, the live view."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboards import theme
from services import incidents as svc
from services.pipeline import MonitorService


@st.cache_resource(show_spinner=False)
def monitor() -> MonitorService:
    """One webcam service for the whole app (Admin Console and AI Test Lab share it)."""
    return MonitorService()


def require_admin() -> str:
    """Render the sign-in form and stop the page unless an administrator is signed in."""
    if not st.session_state.get("admin_user"):
        _, mid, _ = st.columns([1, 1.3, 1])
        with mid, st.form("admin_login"):
            st.subheader("Administrator sign-in")
            u = st.text_input("Username", value="admin")
            p = st.text_input("Password", type="password", help="Demo password is in README.md")
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                if svc.authenticate_admin(u, p):
                    st.session_state["admin_user"] = u
                    st.rerun()
                else:
                    st.error("Invalid credentials")
        st.stop()
    admin = st.session_state["admin_user"]
    with st.sidebar:
        st.markdown(f"🔐 Signed in as **{admin}**")
        if st.button("Sign out", width="stretch"):
            st.session_state.pop("admin_user", None)
            st.rerun()
    return admin


def camera_controls(mon: MonitorService, key: str) -> None:
    b1, b2, info = st.columns([1, 1, 3])
    # on_click callbacks fire exactly once per real click (never replayed on reruns)
    b1.button("▶ Start camera", key=f"{key}_start", type="primary", width="stretch",
              disabled=mon.running or mon.loading, on_click=mon.start)
    b2.button("■ Stop camera", key=f"{key}_stop", width="stretch",
              disabled=not (mon.running or mon.loading), on_click=mon.stop)
    info.caption("Frames are processed locally on this laptop. Nothing is uploaded.")


def live_feed(mon: MonitorService, snap: dict) -> None:
    if snap["error"]:
        st.error(f"Camera/pipeline error: {snap['error']}")
    if snap["loading"]:
        st.info("Loading YOLO model and opening the webcam…")
    if mon.latest_jpeg and snap["running"]:
        st.image(mon.latest_jpeg, width="stretch")
    elif not snap["loading"]:
        st.markdown('<div class="scai-card" style="height:360px;display:flex;align-items:center;'
                    'justify-content:center;color:#667085">Camera stopped</div>', unsafe_allow_html=True)


def live_stats(snap: dict) -> None:
    state = "🟢 LIVE" if snap["running"] else ("🟡 Starting" if snap["loading"] else "⚪ Stopped")
    st.markdown(f"**Status:** {state}")
    st.metric("FPS", snap["fps"])
    st.metric("Frames", snap["counters"].get("frames", 0))
    vis = snap.get("visible", [])
    st.metric("People in view", sum(1 for d in vis if d["category"] == "person"))
    st.metric("Waste-type objects", sum(1 for d in vis if d["category"] == "waste"))
    other = {k: sum(1 for d in vis if d["category"] == k) for k in ("item", "bin", "unknown")}
    st.caption(f"Other objects: {other['item']} · dustbins: {other['bin']} · unknown: {other['unknown']}")
    st.metric("Incidents this session", len(snap["incidents"]))
    m = snap.get("model")
    if m and m.get("classifier"):
        st.caption(f"**Crop classifier:** {m['classifier']}"
                   + (f" · {snap['classifier_latency_ms']} ms per batch" if snap.get("classifier_latency_ms") else ""))
    if m:
        st.caption(f"**Model:** {m['model']} ({m['mode']}) · {m['device']} · input {m['imgsz']} px"
                   + (f" · inference {snap['latency_ms']} ms" if snap.get("latency_ms") else ""))
    if snap.get("hands_available"):
        st.caption(f"✋ Hands in view: {snap.get('hands_in_view', 0)}"
                   + (f" · hand model {snap['hand_latency_ms']} ms" if snap.get("hand_latency_ms") else "")
                   + " (runs only when an object is near a person)")
    elif snap.get("running"):
        st.caption("✋ Hand tracking unavailable - held/released is UNCERTAIN, no SUSPECTED events")
    st.caption(f"Detection status: {snap['status']}")


def detections_table(snap: dict) -> None:
    vis = snap.get("visible", [])
    objs = {o["ref"]: o for o in snap.get("objects", {}).values()}
    if not vis:
        st.caption("Nothing detected in the current frame.")
        return
    rows = []
    for d in vis:
        o = objs.get(d["ref"] or "", {}) if d["category"] in ("waste", "item", "unknown") else {}
        status = d.get("waste_status", "")
        if o.get("state") in ("OBJECT_HELD", "OBJECT_CARRIED"):
            status = "IN USE (held - not litter)"
        rows.append({
            "track ID": d["ref"] or "-",
            "final label": d["label"] + (f" (or {d['alt_label']}?)" if d.get("alt_label") else ""),
            "identity": d.get("identity", ""),
            "classifier label": (f"{d['classifier_label']} {d['classifier_conf']:.2f}"
                                 if d.get("classifier_label") else ""),
            "raw detector label": f"{d.get('raw_label', '')} {d['conf']:.2f}",
            "category": d.get("category_display", d["category"]),
            "waste status": status,
            "visibility": "LOW: " + ", ".join(d.get("visibility_reasons", [])) if d.get("visibility") == "LOW" else "OK",
            "state": o.get("state", ""), "carried by": o.get("carrier") or "",
            "why": d.get("identity_reason", ""),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def supported_classes_note(mon: MonitorService) -> None:
    if not mon.detector:
        st.caption("Start the camera once to load the model and list the supported classes.")
        return
    from ai.taxonomy import DISPLAY
    sc = mon.detector.supported_classes()
    lines = [f"**Running:** {sc['model']} (mode `{sc['mode']}`)"]
    for cat, names in sc["by_category"].items():
        lines.append(f"**{DISPLAY.get(cat, cat)}:** {', '.join(names)}")
    lines.append("**Unknown objects:** " + ("shown as UNKNOWN OBJECT (never waste)" if sc["unknown_objects"]
                                            else "not available in this mode"))
    if sc["not_supported_in_this_mode"]:
        lines.append(f"**Not detectable in this mode:** {', '.join(sc['not_supported_in_this_mode'])}")
    with st.expander("Supported classes in the running model", expanded=False):
        st.markdown("  \n".join(lines))


def evidence_image(path: str | None, caption: str) -> None:
    if path and Path(path).exists():
        st.image(path, caption=caption, width="stretch")
    else:
        st.markdown(f'<div class="scai-card" style="height:140px;display:flex;align-items:center;'
                    f'justify-content:center;color:#98A2B3;text-align:center">{caption}<br>not available</div>',
                    unsafe_allow_html=True)
