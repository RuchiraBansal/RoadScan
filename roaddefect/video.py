from __future__ import annotations

import logging
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .camera import get_camera
from .config import CameraConfig
from .measure import REPAIR, PRIORITY, crack_severity, pothole_severity_for
from .pipeline import RoadDefectPipeline, public
from .report import summarize, write_csv
from .tracker import DefectTracker, aggregate
from .viz import ASSET_COLORS, SEV_COLORS, JOINT_COLOR, crop_snapshot, draw_defects, label_box, legend

log = logging.getLogger(__name__)

def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

def to_h264(src: Path, dst: Path) -> Path:
    exe = ffmpeg_exe()
    if not exe:
        return src
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True, timeout=1800)
        src.unlink(missing_ok=True)
        return dst
    except Exception as e:
        log.warning("ffmpeg transcode failed: %s", e)
        return src

def summarize_scene(log: list[dict], dehazed_frames: int, processed: int) -> dict | None:
    if not log:
        return None
    order = {"none": 0, "light": 1, "moderate": 2, "dense": 3}
    worst = max(log, key=lambda s: order.get(s["fog_level"], 0))
    vis = [s["visibility_m"] for s in log if s.get("visibility_m")]
    weathers = [s["weather"] for s in log]
    issues = sorted({i for s in log for i in s.get("issues", [])})
    return {
        "weather": max(set(weathers), key=weathers.count),
        "fog_level": worst["fog_level"],
        "visibility_m": min(vis) if vis else None,
        "lighting": max(set(s["lighting"] for s in log), key=[s["lighting"] for s in log].count),
        "issues": issues,
        "image_quality": "good" if not issues else ("poor" if worst["fog_level"] == "dense" else "degraded"),
        "dehazed": dehazed_frames > 0,
        "dehazed_frames_pct": round(100 * dehazed_frames / max(processed, 1)),
        "timeline": [{"t": s["t"], "fog": s["fog_score"], "visibility_m": s.get("visibility_m"), "weather": s["weather"]} for s in log],
    }

def process_video(pipe: RoadDefectPipeline, path: str | Path, out_dir: str | Path, analysis_id: str,
                  modes=("crack",), camera: CameraConfig | None = None, progress: Callable[[float, str], None] | None = None,
                  location: dict | None = None, max_width: int = 1280) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    (out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    vcfg = pipe.s.video
    camera = camera or pipe.s.camera
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("could not open video (unsupported codec or corrupt file)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = min(1.0, max_width / max(W0, 1))
    W, H = int(W0 * sc) // 2 * 2, int(H0 * sc) // 2 * 2
    stride = max(1, vcfg.frame_stride)
    limit = vcfg.max_frames or total or 10 ** 9
    min_hits = max(1, math.ceil(vcfg.confirm_seconds * fps / stride))
    tracker = None
    cam = get_camera(camera, W, H)
    diag = math.hypot(W, H)

    writer, raw_video = None, out_dir / "annotated_raw.mp4"
    if vcfg.write_video:
        writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / stride), (W, H))

    road_area_samples = []
    scene_now, scene_log, dehazed_frames = None, [], 0
    gpu = str(pipe.device).startswith("cuda")
    use_tta = vcfg.tta == "on" or (vcfg.tta == "auto" and gpu)
    saved_tta = [(d, d.tta) for d in (pipe.crack, pipe.pothole) if d is not None]
    for d, _ in saved_tta:
        d.tta = d.tta and use_tta
    asset_every = pipe.s.assets.every_n_frames or (2 if gpu else 4)
    hits = {"crack": min_hits, "joint": min_hits,
            "pothole": max(2, math.ceil(min_hits / max(1, vcfg.pothole_every))),
            "asset": max(2, math.ceil(min_hits / asset_every))}
    tracker = DefectTracker(min_hits=hits, max_missed=vcfg.max_missed)
    idx = processed = 0
    sampled_note = None
    if total and total / stride > 3000:
        sampled_note = f"long video: processing every {stride}th frame"

    def snap(frame, d):
        return {"frame": frame.copy() if d["_track"] == "pothole" else None,
                "crop": crop_snapshot(frame, d["box"]), "mask": d.get("_mask")}

    while True:
        ok, frame = cap.read()
        if not ok or idx >= limit:
            break
        if idx % stride:
            idx += 1
            continue
        if sc < 1.0:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        road = pipe.road(frame, camera.mode)
        if pipe.s.scene.enabled and (scene_now is None or processed % max(1, int(2 * fps / stride)) == 0):
            scene_now = pipe.scene(frame, cam, road)
            if scene_now:
                scene_now["t"] = round(idx / fps, 1)
                scene_log.append(scene_now)
        if scene_now and (pipe.s.scene.dehaze == "always" or (pipe.s.scene.dehaze == "auto" and scene_now["fog_level"] in ("moderate", "dense"))):
            from .scene import dehaze
            frame = dehaze(frame)
            dehazed_frames += 1
        if processed % 10 == 0:
            road_area_samples.append(float(np.nansum(cam.area[(road > 0) & cam.valid])) / 1e4)
        frame_modes = [m for m in modes if (m != "pothole" or processed % max(1, vcfg.pothole_every) == 0)
                       and (m != "assets" or processed % max(1, asset_every) == 0)]
        defects, masks, _ = pipe.detect(frame, cam, frame_modes, road, with_depth=False, id_prefix=f"f{idx}_")
        dets = []
        for d in defects:
            d["_track"] = f"asset:{d['subtype']}" if d["type"] == "asset" else d["type"]
            d["_mask"] = masks[d["id"]]
            d["frame"] = idx
            d["time_s"] = round(idx / fps, 2)
            dets.append(d)
        evaluated = set()
        if "crack" in frame_modes:
            evaluated |= {"crack", "joint"}
        if "pothole" in frame_modes:
            evaluated.add("pothole")
        if "assets" in frame_modes:
            evaluated.add("asset")
        tracker.update(idx, dets, diag, frame, snap, evaluated)

        if writer is not None:
            vis = frame.copy()
            confirmed_ids = {t.id for t in tracker.tracks if t.state == "confirmed"}
            cur = []
            for t in tracker.tracks:
                if t.last_frame == idx and t.observations:
                    d = t.observations[-1][1]
                    d2 = dict(d)
                    d2["id"] = f"#{t.id}"
                    cur.append((t, d2))
            conf_defs = [d for t, d in cur if t.id in confirmed_ids]
            vis = draw_defects(vis, conf_defs, {d["id"]: d["_mask"] for d in conf_defs}, show_depth=False)
            for t, d in cur:
                if t.id not in confirmed_ids:
                    x1, y1, x2, y2 = d["box"]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (170, 170, 170), 1)
                    label_box(vis, f"#{t.id} {t.hits}/{tracker.need(t.label)}", (x1, y1 - 2), (170, 170, 170), 0.45, 1)
            n_conf = len([t for t in tracker.finished if t.state == "confirmed"]) + len(confirmed_ids)
            label_box(vis, f"t={idx / fps:5.1f}s  confirmed defects: {n_conf}", (8, 26), (30, 30, 30), 0.6, 1)
            writer.write(vis)
        processed += 1
        idx += 1
        if progress and processed % 3 == 0:
            frac = min(0.95, idx / max(1, min(total, limit))) if total else 0.5
            progress(frac, f"frame {idx}/{total or '?'}")
    cap.release()
    for d, t in saved_tta:
        d.tta = t
    if writer is not None:
        writer.release()

    if progress:
        progress(0.96, "finalising confirmed defects")
    confirmed = tracker.flush()
    discarded = len([t for t in tracker.finished if t.state == "discarded"])
    final, counters = [], {"crack": 0, "joint": 0, "pothole": 0, "asset": 0}
    prefix = {"crack": "C", "joint": "J", "pothole": "P", "asset": "A"}
    for t in sorted(confirmed, key=lambda t: t.first_frame):
        d = aggregate(t)
        typ = d["type"]
        counters[typ] += 1
        d["id"] = f"{prefix[typ]}{counters[typ]}"
        snap_data = t.snapshot or {}
        if typ == "crack":
            sev = crack_severity(d["measurements"]["mean_width_cm"], pipe.s.crack)
            key = ("alligator" if d.get("subtype") == "alligator" else "crack", sev)
            d["severity"], d["priority"], d["repair"] = sev, PRIORITY[sev], REPAIR[key]
        if typ == "pothole" and snap_data.get("frame") is not None and snap_data.get("mask") is not None:
            fr, mk = snap_data["frame"], snap_data["mask"]
            dep = pipe.depth.pothole_depth(fr, mk, cam, pipe.s.pothole, None, None,
                                           d["measurements"].get("equivalent_diameter_cm"))
            dep.pop("_depth_map", None)
            d["measurements"].update(dep)
            m = d["measurements"]
            if m.get("volume_cm3"):
                m["repair_material_kg"] = round(m["volume_cm3"] / 1e6 * pipe.s.pothole.asphalt_density_kg_m3 * pipe.s.pothole.compaction_factor, 1)
            d["severity"], m["severity_basis"] = pothole_severity_for(m)
            d["priority"], d["repair"] = PRIORITY[d["severity"]], REPAIR[("pothole", d["severity"])]
        if snap_data.get("crop") is not None:
            crop = snap_data["crop"]
            col = (ASSET_COLORS.get(d.get("condition"), (200, 200, 200)) if typ == "asset"
                   else JOINT_COLOR if typ == "joint" else SEV_COLORS.get(d["severity"], (0, 255, 255)))
            crop = cv2.copyMakeBorder(crop, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=col)
            name = f"{d['id']}_t{d['time_s']:.1f}s.jpg"
            cv2.imwrite(str(out_dir / "snapshots" / name), crop)
            d["snapshot"] = f"snapshots/{name}"
        d["frame"] = t.best_frame
        d["time_s"] = round(t.best_frame / fps, 2)
        final.append(public(d))

    duration = (min(total, limit) if total else idx) / fps
    frame_area = float(np.median(road_area_samples)) if road_area_samples else 1.0
    if camera.mode == "perspective":
        surveyed = frame_area * max(1.0, duration / 2.0)
    else:
        speeds = [abs(t.vel[1]) for t in tracker.finished if t.hits >= 3]
        px_per_frame = float(np.median(speeds)) if speeds else 0.0
        travelled_px = px_per_frame * (idx if idx else 1)
        surveyed = frame_area * (1.0 + travelled_px / max(H, 1))
    from .pipeline import asset_summary
    defects_f = [d for d in final if d["type"] != "asset"]
    assets_f = [d for d in final if d["type"] == "asset"]
    summary = summarize(defects_f, surveyed)
    summary.update(asset_summary(assets_f))
    scene_summary = summarize_scene(scene_log, dehazed_frames, processed)
    if scene_summary:
        summary.update({k: scene_summary[k] for k in ("weather", "fog_level", "visibility_m")})
    csv_path = out_dir / "defects.csv"
    write_csv(csv_path, analysis_id, final, location)
    video_rel = None
    if writer is not None and raw_video.exists():
        vp = to_h264(raw_video, out_dir / "annotated.mp4")
        video_rel = vp.name
    if progress:
        progress(1.0, "done")
    return {
        "media_type": "video",
        "modes": list(modes),
        "video": {"fps": round(fps, 2), "frames": total, "processed_frames": processed, "stride": stride,
                  "duration_s": round(duration, 2), "size": [W, H], "note": sampled_note},
        "camera": cam.describe(),
        "confirmation": {"min_hits": min_hits, "min_hits_by_type": hits, "confirm_seconds": vcfg.confirm_seconds,
                         "confirmed": len(final), "discarded_candidates": discarded},
        "processing_s": round(time.time() - t0, 1),
        "scene": scene_summary,
        "summary": summary,
        "defects": defects_f,
        "assets": assets_f,
        "annotated_video": video_rel,
        "csv": "defects.csv",
    }
