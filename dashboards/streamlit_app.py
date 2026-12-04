from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from roaddefect import CAMERA_PRESETS, camera_from, get_pipeline
from roaddefect.service import analyze_image_and_store, decode_image, exif_gps, media_type, run_video_job
from roaddefect.storage import Store

st.set_page_config(page_title="RoadScan engineering dashboard", layout="wide")
SEV = {"low": "#E8A33D", "moderate": "#E3702B", "high": "#D2372C", "n/a": "#2E7BC4"}
st.markdown("""
<style>
h1, h2, h3 { font-family: 'Barlow Semi Condensed', 'Arial Narrow', sans-serif !important; }
.plate { background:#22292E; color:#fff; border:3px solid #F2B705; border-radius:10px; padding:14px 18px; }
.plate .s { font-size:64px; font-weight:700; line-height:1; font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif; }
.plate .r { font-size:20px; } .plate small { color:#AEB7B3; }
.lane { height:4px; margin:18px 0; background:repeating-linear-gradient(90deg,#F2B705 0 34px,transparent 34px 56px); }
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading crack, pothole and depth models…")
def resources():
    pipe = get_pipeline()
    pipe.warmup()
    return pipe, Store(pipe.s.data_dir)

pipe, store = resources()
PRESET_LABEL = {"closeup_0.5m": "Close-up straight down (0.5 m)", "topdown_1.2m": "Top-down photo (1.2 m)", "handheld_phone": "Phone, standing, tilted down",
                "dashcam": "Dashcam looking ahead", "drone_5m": "Drone, straight down (5 m)"}

with st.sidebar:
    st.title("RoadScan")
    st.caption("Engineering dashboard")
    stt = pipe.status()
    st.write(f"Device: **{stt['device']}**  \nAccuracy mode: **{stt['accuracy_mode']}**  \nDepth: **{stt['depth_backend']}**  \n"
             f"Assets: **{(stt['asset_model'] or 'off').replace('.pt', '')}**  \nRoad mask: **{stt['road_mask_backend']}**")

tab_inspect, tab_explore, tab_net = st.tabs(["Inspect", "Defect explorer", "Network analytics"])

def depth_surface(defect):
    g = defect["measurements"].get("depth_grid")
    if not g:
        return None
    z = np.array(g)
    fig = go.Figure(go.Surface(z=z, colorscale="Turbo_r", showscale=True, colorbar=dict(title="cm"),
                               cmin=float(min(z.min(), -0.5)), cmax=0.0))
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0), title=f"{defect['id']} depth surface (cm below road)",
                      scene=dict(zaxis_title="cm", xaxis_visible=False, yaxis_visible=False, aspectmode="manual",
                                 aspectratio=dict(x=1, y=1, z=0.45), camera=dict(eye=dict(x=1.25, y=1.25, z=0.85))))
    return fig

def show_scene(sc):
    if not sc:
        return
    c = st.columns(4)
    fog = sc.get("fog_level", "none")
    c[0].metric("Weather", str(sc.get("weather", "")).capitalize())
    c[1].metric("Fog", fog.capitalize(), f"visibility ~{sc['visibility_m']} m" if sc.get("visibility_m") else None, delta_color="off")
    c[2].metric("Lighting", str(sc.get("lighting", "")).capitalize())
    c[3].metric("Image quality", str(sc.get("image_quality", "")).capitalize(), ", ".join(sc.get("issues", [])) or None, delta_color="off")
    if sc.get("dehazed"):
        st.info("Fog was removed from the image before detection.")
    if sc.get("timeline"):
        tl = pd.DataFrame(sc["timeline"]).set_index("t")
        st.line_chart(tl[["fog"]], height=140, x_label="time (s)", y_label="fog score")

def show_assets(report, aid):
    assets = report.get("assets", [])
    if "assets" not in report.get("modes", []):
        return
    st.subheader("Road assets")
    if not assets:
        st.caption("No signs, lights, guardrails, crossings, manholes or speed bumps in view.")
        return
    rows = [{"ID": a["id"], "Asset": a["label"], "Condition": a["condition"], "Score": a["measurements"].get("condition_score"),
             "Findings": "; ".join(a.get("damage", [])) or "none", "Distance m": a["measurements"].get("distance_m"),
             "Conf": a["confidence"], "Action": a["repair"]} for a in assets]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    jd = Path(pipe.s.data_dir) / "jobs" / aid
    snaps = [(jd / a["snapshot"], f"{a['id']} {a['label']} ({a['condition']})") for a in assets if a.get("snapshot")]
    if snaps:
        cols = st.columns(min(6, len(snaps)))
        for i, (p, cap) in enumerate(snaps[:12]):
            if p.exists():
                cols[i % len(cols)].image(str(p), caption=cap, use_container_width=True)

def show_report(report, aid, annotated_bgr=None):
    s = report["summary"]
    show_scene(report.get("scene"))
    c1, c2 = st.columns([1.6, 1])
    with c1:
        jd = Path(pipe.s.data_dir) / "jobs" / aid
        if report["media_type"] == "video":
            vid = jd / (report.get("annotated_video") or "")
            if vid.is_file():
                st.video(str(vid))
        else:
            img = annotated_bgr if annotated_bgr is not None else cv2.imread(str(jd / "annotated.jpg"))
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
    with c2:
        st.markdown(f"""<div class="plate"><small>Road health index</small><div class="s">{s['health_score']:.0f}<small>/100</small></div>
        <div class="r">{s['rating']}</div><small>cracks −{s['deduct_cracks']:.0f} &nbsp; potholes −{s['deduct_potholes']:.0f} &nbsp; {s['surveyed_area_m2']} m² surveyed</small></div>""",
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Cracks", s["n_cracks"]); b.metric("Potholes", s["n_potholes"])
        a.metric("Crack length", f"{s['total_crack_length_m']} m"); b.metric("Widest crack", f"{s['max_crack_width_mm']} mm")
        a.metric("Pothole area", f"{s['total_pothole_area_m2']} m²"); b.metric("Deepest pothole", f"{s['max_pothole_depth_cm']} cm")
        a.metric("Pothole volume", f"{s['total_pothole_volume_l']} L"); b.metric("Patch material", f"{s['repair_material_kg']} kg")
        csvp = Path(pipe.s.data_dir) / "jobs" / aid / "defects.csv"
        if csvp.exists():
            st.download_button("Download CSV", csvp.read_bytes(), f"defects_{aid}.csv", "text/csv")
    show_assets(report, aid)
    defects = report["defects"]
    st.subheader("Road surface defects")
    if not defects:
        st.info("No cracks or potholes found on the road surface.")
        return
    rows = []
    for d in defects:
        m = d["measurements"]
        rows.append({"ID": d["id"], "Type": d["type"] + (f" ({d['subtype']})" if d["type"] == "crack" else ""),
                     "Severity": d["severity"], "Length cm": m.get("length_cm"),
                     "Width mm": round(m["mean_width_cm"] * 10, 1) if "mean_width_cm" in m else m.get("width_cm"),
                     "Area m²": m.get("area_m2", round(m.get("area_cm2", 0) / 1e4, 4)), "Depth cm": m.get("max_depth_cm"),
                     "Volume L": m.get("volume_l"), "Conf": d["confidence"], "Action": d["repair"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    pots = [d for d in defects if d["type"] == "pothole" and d["measurements"].get("depth_grid")]
    cracks = [d for d in defects if d["type"] == "crack"]
    if pots:
        st.subheader("Pothole depth")
        cols = st.columns(min(2, len(pots)))
        for i, d in enumerate(pots[:4]):
            with cols[i % len(cols)]:
                st.plotly_chart(depth_surface(d), use_container_width=True)
                prof = d["measurements"].get("depth_profile") or []
                if prof:
                    df = pd.DataFrame(prof, columns=["distance cm", "surface cm"]).set_index("distance cm")
                    st.area_chart(df, height=150)
                unc = d['measurements'].get('depth_uncertainty_cm')
                st.caption(f"max {d['measurements'].get('max_depth_cm')} cm{f' ± {unc}' if unc is not None else ''} "
                           f"({d['measurements'].get('depth_confidence', '')} confidence), mean {d['measurements'].get('mean_depth_cm')} cm, "
                           f"{d['measurements'].get('volume_l')} L, method: {d['measurements'].get('depth_method')}, severity {d['severity']}")
    if cracks:
        st.subheader("Crack width along each crack")
        df = pd.DataFrame({d["id"]: pd.Series([w * 10 for w in d["measurements"].get("width_profile_cm", [])]) for d in cracks[:8]})
        st.line_chart(df, height=220, x_label="position along crack", y_label="width mm")

with tab_inspect:
    st.header("Inspect a road")
    c1, c2, c3 = st.columns([1.3, 1, 1])
    up = c1.file_uploader("Road photo or video", type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "mov", "avi", "mkv"])
    mode = c2.radio("Look for", ["Full survey", "Cracks + potholes", "Cracks", "Potholes", "Road assets"], horizontal=False)
    preset = c3.selectbox("Capture", list(PRESET_LABEL), index=2, format_func=PRESET_LABEL.get)
    with st.expander("Calibration and location"):
        k1, k2, k3, k4 = st.columns(4)
        cmpp = k1.number_input("cm per pixel (0 = use camera)", 0.0, 10.0, 0.0, 0.01)
        h = k2.number_input("Camera height m", 0.1, 50.0, float(CAMERA_PRESETS[preset]["height_m"]))
        pitch = k3.number_input("Tilt down °", 1.0, 90.0, float(CAMERA_PRESETS[preset]["pitch_deg"]))
        fov = k4.number_input("Horizontal FOV °", 20.0, 170.0, float(CAMERA_PRESETS[preset]["hfov_deg"]))
        l1, l2, l3 = st.columns([2, 1, 1])
        road = l1.text_input("Road / section")
        lat = l2.number_input("Latitude", value=None, format="%.6f")
        lon = l3.number_input("Longitude", value=None, format="%.6f")
    modes = {"Full survey": ("crack", "pothole", "assets"), "Cracks + potholes": ("crack", "pothole"), "Cracks": ("crack",),
             "Potholes": ("pothole",), "Road assets": ("assets",)}[mode]
    if up is not None and st.button("Analyse", type="primary"):
        cam = camera_from(preset, cm_per_px=cmpp or None, height_m=h, pitch_deg=pitch, hfov_deg=fov)
        loc = {"road_name": road, "lat": lat, "lon": lon}
        data = up.getvalue()
        if media_type(up.name) == "image":
            if lat is None and (g := exif_gps(data)):
                loc["lat"], loc["lon"] = g
            with st.spinner("Detecting, measuring and estimating depth…"):
                aid, rep, ann = analyze_image_and_store(pipe, store, decode_image(data), up.name, modes, cam, loc, "streamlit")
            st.session_state["last"] = (aid, rep, ann)
        else:
            tmp = Path(tempfile.mkdtemp()) / up.name
            tmp.write_bytes(data)
            aid = store.create(up.name, "video", modes, cam.__dict__, road, lat, lon, "streamlit")
            bar = st.progress(0.0, "Processing video")
            import threading
            th = threading.Thread(target=run_video_job, args=(pipe, store, aid, tmp, modes, cam, loc), daemon=True)
            th.start()
            import time
            while th.is_alive():
                a = store.get(aid)
                bar.progress(float(a["progress"] or 0), f"Processing video: {a['message']}")
                time.sleep(1.0)
            a = store.get(aid, full=True)
            if a["status"] != "completed":
                st.error(f"Video processing failed: {a['error']}")
            else:
                st.session_state["last"] = (aid, a["report"], None)
    if "last" in st.session_state:
        st.markdown('<div class="lane"></div>', unsafe_allow_html=True)
        aid, rep, ann = st.session_state["last"]
        show_report(rep, aid, ann)

with tab_explore:
    st.header("Defect explorer")
    df = pd.DataFrame(store.defects())
    if df.empty:
        st.info("No defects logged yet. Run an inspection first.")
    else:
        f1, f2, f3 = st.columns(3)
        types = f1.multiselect("Type", sorted(df["type"].unique()), default=[t for t in df["type"].unique() if t != "joint"])
        st.caption("Assets use severity none / moderate / high for condition good / fair / poor.")
        sevs = f2.multiselect("Severity", ["low", "moderate", "high"], default=["low", "moderate", "high"])
        src = f3.multiselect("Inspection", sorted(df["source_name"].unique()))
        q = df[df["type"].isin(types) & (df["severity"].isin(sevs) | df["type"].isin(["joint", "asset"]))]
        if src:
            q = q[q["source_name"].isin(src)]
        show = q[["analysis_id", "defect_id", "source_name", "type", "subtype", "severity", "confidence", "length_cm",
                  "mean_width_mm", "area_cm2", "diameter_cm", "max_depth_cm", "volume_l", "time_s"]]
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.download_button("Download filtered CSV", show.to_csv(index=False).encode(), "defects_filtered.csv", "text/csv")
        snaps = q[q["snapshot"].notna()].head(24)
        if len(snaps):
            st.subheader("Snapshots")
            cols = st.columns(6)
            for i, (_, r) in enumerate(snaps.iterrows()):
                p = Path(pipe.s.data_dir) / "jobs" / r["analysis_id"] / r["snapshot"]
                if p.exists():
                    cols[i % 6].image(str(p), caption=f"{r['defect_id']} {r['severity']}", use_container_width=True)

with tab_net:
    st.header("Network analytics")
    s = store.stats()
    if not s["analyses"]:
        st.info("Analytics fill in after your first inspection.")
    else:
        k = st.columns(6)
        k[0].metric("Inspections", s["analyses"]); k[1].metric("Defects", s["defects"])
        k[2].metric("Average health", s["avg_health"]); k[3].metric("Crack length", f"{s['total_crack_length_m']} m")
        k[4].metric("Pothole volume", f"{s['total_pothole_volume_l']} L")
        k[5].metric("Road assets", s.get("assets", 0), f"{s.get('assets_needing_action', 0)} need attention", delta_color="inverse")
        c1, c2 = st.columns(2)
        sev = pd.DataFrame({"severity": ["low", "moderate", "high"], "count": [s["by_severity"].get(x, 0) for x in ("low", "moderate", "high")]})
        fig = go.Figure(go.Bar(x=sev["severity"], y=sev["count"], marker_color=[SEV[x] for x in sev["severity"]]))
        fig.update_layout(title="Defects by severity", height=300, margin=dict(l=10, r=10, t=40, b=10))
        c1.plotly_chart(fig, use_container_width=True)
        if s["crack_types"]:
            fig = go.Figure(go.Bar(y=list(s["crack_types"]), x=list(s["crack_types"].values()), orientation="h", marker_color="#3A444B"))
            fig.update_layout(title="Crack types", height=300, margin=dict(l=10, r=10, t=40, b=10))
            c2.plotly_chart(fig, use_container_width=True)
        c3, c4 = st.columns(2)
        if s["widths_mm"]:
            fig = go.Figure(go.Histogram(x=s["widths_mm"], xbins=dict(size=2), marker_color="#E3702B"))
            fig.add_vline(6, line_dash="dash"); fig.add_vline(19, line_dash="dash")
            fig.update_layout(title="Crack mean width (mm) with severity limits", height=300, margin=dict(l=10, r=10, t=40, b=10))
            c3.plotly_chart(fig, use_container_width=True)
        if s["depths_cm"]:
            fig = go.Figure(go.Histogram(x=s["depths_cm"], xbins=dict(size=1), marker_color="#D2372C"))
            fig.update_layout(title="Pothole max depth (cm)", height=300, margin=dict(l=10, r=10, t=40, b=10))
            c4.plotly_chart(fig, use_container_width=True)
        inv = s.get("asset_inventory") or {}
        if inv:
            names = list(inv)
            fig = go.Figure()
            for cond, col in (("good", "#2F8F5B"), ("fair", "#E8A33D"), ("poor", "#D2372C")):
                fig.add_trace(go.Bar(name=cond, x=names, y=[inv[n][cond] for n in names], marker_color=col))
            fig.update_layout(barmode="stack", title="Road asset inventory by condition", height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
        tr = pd.DataFrame(s["trend"])
        if len(tr):
            tr["when"] = pd.to_datetime(tr["t"], unit="s")
            fig = go.Figure(go.Scatter(x=tr["when"], y=tr["score"], mode="lines+markers", text=tr["name"], line_color="#22292E",
                                       marker=dict(color="#F2B705", line=dict(color="#22292E", width=1), size=9)))
            fig.update_layout(title="Road health per inspection", yaxis_range=[0, 100], height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
        if s["points"]:
            st.subheader("Defect map")
            pts = pd.DataFrame(s["points"])
            pts["color"] = pts["severity"].map(lambda x: SEV.get(x, "#2E7BC4"))
            st.map(pts, latitude="lat", longitude="lon", color="color", size=6)
        else:
            st.caption("Add latitude/longitude when inspecting (or upload geotagged photos) to see defects on a map.")
