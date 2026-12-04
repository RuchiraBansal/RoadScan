from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gradio as gr

from roaddefect import CAMERA_PRESETS, camera_from, get_pipeline
from roaddefect.service import analyze_image_and_store, run_video_job
from roaddefect.storage import Store

pipe = get_pipeline()
store = Store(pipe.s.data_dir)
MODES = {"Full survey": ("crack", "pothole", "assets"), "Cracks + potholes": ("crack", "pothole"), "Cracks": ("crack",),
         "Potholes": ("pothole",), "Road assets": ("assets",)}

def summary_md(s: dict, scene: dict | None = None) -> str:
    sc = ""
    if scene:
        sc = (f"\n\n**Conditions:** {scene.get('weather')}, {scene.get('lighting')}, fog {scene.get('fog_level')}"
              + (f" (visibility about {scene['visibility_m']} m)" if scene.get("visibility_m") else "")
              + (", dehazed before detection" if scene.get("dehazed") else ""))
    assets = (f"\n\n**Road assets:** {s.get('n_assets', 0)} checked, {s.get('assets_needing_action', 0)} need attention"
              if s.get("n_assets") else "")
    return (f"### Road health {s['health_score']:.0f}/100, {s['rating']}\n"
            f"**{s['n_cracks']}** cracks ({s['total_crack_length_m']} m, widest {s['max_crack_width_mm']} mm), "
            f"**{s['n_potholes']}** potholes ({s['total_pothole_area_m2']} m², deepest {s['max_pothole_depth_cm']} cm, "
            f"{s['total_pothole_volume_l']} L, ≈{s['repair_material_kg']} kg patch material). "
            f"Urgent: **{s['urgent']}**. Joints ignored: {s['n_joints']}." + assets + sc)

def table(defects):
    rows = []
    for d in defects:
        m = d["measurements"]
        if d["type"] == "asset":
            rows.append([d["id"], f"{d['label']} ({d['condition']})", d["severity"], None, None, m.get("area_m2"), None, None,
                         d["confidence"], "; ".join(d.get("damage", [])) or d["repair"]])
            continue
        rows.append([d["id"], d["type"] + (f" ({d['subtype']})" if d["type"] == "crack" else ""), d["severity"],
                     m.get("length_cm"), round(m["mean_width_cm"] * 10, 1) if "mean_width_cm" in m else None,
                     m.get("area_m2"), m.get("max_depth_cm"), m.get("volume_l"), d["confidence"], d["repair"]])
    return pd.DataFrame(rows, columns=["ID", "Type", "Severity", "Length cm", "Width mm", "Area m²", "Depth cm", "Volume L", "Conf", "Action"])

def depth_plot(defects):
    pots = [d for d in defects if d["type"] == "pothole" and d["measurements"].get("depth_profile")]
    if not pots:
        return None
    fig = go.Figure()
    for d in pots:
        x, y = zip(*d["measurements"]["depth_profile"])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="tozeroy", name=f"{d['id']} ({d['measurements'].get('max_depth_cm')} cm)"))
    fig.update_layout(title="Pothole cross-sections (cm, 0 = road surface)", xaxis_title="distance along pothole (cm)",
                      yaxis_title="cm", height=320, margin=dict(l=10, r=10, t=40, b=10))
    return fig

def cam_of(preset, cmpp):
    return camera_from(preset, cm_per_px=cmpp or None)

def run_image(img, mode, preset, cmpp):
    if img is None:
        raise gr.Error("Upload a road photo first.")
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    aid, rep, ann = analyze_image_and_store(pipe, store, bgr, "gradio_upload.jpg", MODES[mode], cam_of(preset, cmpp), {}, "gradio")
    csv = Path(pipe.s.data_dir) / "jobs" / aid / "defects.csv"
    return (cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), summary_md(rep["summary"], rep.get("scene")),
            table(rep["defects"] + rep.get("assets", [])), depth_plot(rep["defects"]), str(csv))

def run_video(path, mode, preset, cmpp, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload a road video first.")
    cam = cam_of(preset, cmpp)
    aid = store.create(Path(path).name, "video", MODES[mode], cam.__dict__, origin="gradio")
    import threading
    import time
    th = threading.Thread(target=run_video_job, args=(pipe, store, aid, path, MODES[mode], cam, {}), daemon=True)
    th.start()
    while th.is_alive():
        a = store.get(aid)
        progress(float(a["progress"] or 0), desc=a["message"])
        time.sleep(1)
    a = store.get(aid, full=True)
    if a["status"] != "completed":
        raise gr.Error(f"Video processing failed: {a['error']}")
    rep = a["report"]
    jd = Path(pipe.s.data_dir) / "jobs" / aid
    vid = str(jd / rep["annotated_video"]) if rep.get("annotated_video") else None
    gallery = [(str(jd / d["snapshot"]), f"{d['id']} {d.get('label', d['severity'])}") for d in rep["defects"] + rep.get("assets", []) if d.get("snapshot")]
    note = (f"\n\nConfirmed after ≥{rep['confirmation']['min_hits']} processed frames; "
            f"{rep['confirmation']['discarded_candidates']} short-lived detections discarded.")
    return (vid, summary_md(rep["summary"], rep.get("scene")) + note, table(rep["defects"] + rep.get("assets", [])),
            gallery, str(jd / "defects.csv"))

examples = sorted(str(p) for p in (ROOT / "samples").glob("*.jpg"))[:6]

import inspect

THEME = gr.themes.Base(primary_hue="yellow", neutral_hue="slate", font=[gr.themes.GoogleFont("Barlow"), "sans-serif"])
_THEME_IN_LAUNCH = "theme" in inspect.signature(gr.Blocks.launch).parameters

with gr.Blocks(title="RoadScan quick demo", **({} if _THEME_IN_LAUNCH else {"theme": THEME})) as demo:
    gr.Markdown("# RoadScan quick demo\nCracks, potholes and road assets (signs, lights, guardrails, crossings) with damage, "
                "plus fog and visibility, from a photo or drive video.")
    with gr.Row():
        mode = gr.Radio(list(MODES), value="Full survey", label="Look for")
        preset = gr.Dropdown(list(CAMERA_PRESETS), value="handheld_phone", label="Capture preset")
        cmpp = gr.Number(value=0, label="cm per pixel (0 = use preset)")
    with gr.Tab("Photo"):
        with gr.Row():
            inp = gr.Image(type="pil", label="Road photo")
            out = gr.Image(label="Detected and measured")
        btn = gr.Button("Analyse photo", variant="primary")
        md = gr.Markdown()
        df = gr.Dataframe(wrap=True)
        with gr.Row():
            plot = gr.Plot()
            csvf = gr.File(label="CSV")
        btn.click(run_image, [inp, mode, preset, cmpp], [out, md, df, plot, csvf])
        if examples:
            gr.Examples(examples, inp)
    with gr.Tab("Video"):
        with gr.Row():
            vin = gr.Video(label="Drive video")
            vout = gr.Video(label="Annotated")
        vbtn = gr.Button("Analyse video", variant="primary")
        vmd = gr.Markdown()
        vdf = gr.Dataframe(wrap=True)
        gal = gr.Gallery(label="Confirmed defect snapshots", columns=6, height=220)
        vcsv = gr.File(label="CSV")
        vbtn.click(run_video, [vin, mode, preset, cmpp], [vout, vmd, vdf, gal, vcsv])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    pipe.warmup()
    demo.queue().launch(server_name="0.0.0.0", server_port=a.port, share=a.share,
                        **({"theme": THEME} if _THEME_IN_LAUNCH else {}))
