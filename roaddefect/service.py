from __future__ import annotations

import json
import logging
import traceback
from pathlib import Path

import cv2
import numpy as np

from .config import CameraConfig
from .pipeline import RoadDefectPipeline
from .report import write_csv
from .storage import Store
from .viz import ASSET_COLORS, JOINT_COLOR, SEV_COLORS

log = logging.getLogger(__name__)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}

def media_type(name: str) -> str | None:
    ext = Path(name).suffix.lower()
    return "image" if ext in IMAGE_EXT else ("video" if ext in VIDEO_EXT else None)

def exif_gps(data: bytes) -> tuple[float, float] | None:
    try:
        import io
        from PIL import Image
        img = Image.open(io.BytesIO(data))
        gps = img.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None

        def conv(v, ref):
            d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
            return -d if ref in ("S", "W") else d
        return conv(gps[2], gps.get(1, "N")), conv(gps[4], gps.get(3, "E"))
    except Exception:
        return None

def item_snapshot(img: np.ndarray, mask: np.ndarray | None, box, col, pad_ratio: float = 0.3, min_size: int = 120) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = int((x2 - x1) * pad_ratio) + 10, int((y2 - y1) * pad_ratio) + 10
    X1, Y1, X2, Y2 = max(0, x1 - pw), max(0, y1 - ph), min(W, x2 + pw), min(H, y2 + ph)
    c = img[Y1:Y2, X1:X2].copy()
    if mask is not None:
        m = mask[Y1:Y2, X1:X2]
        c[m] = (0.7 * c[m] + 0.3 * np.array(col)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(c, cnts, -1, col, 2)
    if min(c.shape[:2]) < min_size:
        s = min_size / max(1, min(c.shape[:2]))
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=col)

def decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image")
    return img

def analyze_image_and_store(pipe: RoadDefectPipeline, store: Store, img: np.ndarray, name: str, modes,
                            camera: CameraConfig, location: dict | None = None, origin: str = "api",
                            with_depth: bool = True) -> tuple[str, dict, np.ndarray]:
    location = location or {}
    aid = store.create(name, "image", modes, camera.__dict__, location.get("road_name", ""),
                       location.get("lat"), location.get("lon"), origin)
    jd = store.job_dir(aid)
    try:
        store.update(aid, status="processing", message="running models")
        res = pipe.analyze_image(img, modes, camera, with_depth=with_depth)
        cv2.imwrite(str(jd / "input.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(jd / "annotated.jpg"), res.annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (jd / "snapshots").mkdir(exist_ok=True)
        for d in res.report["defects"] + res.report.get("assets", []):
            col = (ASSET_COLORS.get(d.get("condition"), (200, 200, 200)) if d["type"] == "asset"
                   else JOINT_COLOR if d["type"] == "joint" else SEV_COLORS.get(d["severity"], (0, 255, 255)))
            crop = item_snapshot(res.work if res.work is not None else img, res.masks.get(d["id"]), d["box"], col)
            cv2.imwrite(str(jd / "snapshots" / f"{d['id']}.jpg"), crop)
            d["snapshot"] = f"snapshots/{d['id']}.jpg"
            if d["id"] in res.depth_maps:
                dm = res.depth_maps[d["id"]]
                x1, y1, x2, y2 = d["box"]
                sub = dm[y1:y2, x1:x2]
                mx = max(1e-3, float(sub.max()))
                heat = cv2.applyColorMap((np.clip(sub / mx, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                heat[sub <= 0] = img[y1:y2, x1:x2][sub <= 0]
                cv2.imwrite(str(jd / "snapshots" / f"{d['id']}_depth.jpg"), heat)
                d["depth_snapshot"] = f"snapshots/{d['id']}_depth.jpg"
            if location.get("lat") is not None:
                d["lat"], d["lon"] = location["lat"], location["lon"]
        write_csv(jd / "defects.csv", aid, res.report["defects"] + res.report.get("assets", []), location)
        res.report.update({"analysis_id": aid, "source_name": name, "annotated": "annotated.jpg", "csv": "defects.csv",
                           "location": location})
        (jd / "report.json").write_text(json.dumps(res.report, indent=2))
        store.complete(aid, res.report, "annotated.jpg", "defects.csv")
        return aid, res.report, res.annotated
    except Exception as e:
        store.fail(aid, f"{e}\n{traceback.format_exc()}")
        raise

def run_video_job(pipe: RoadDefectPipeline, store: Store, aid: str, path: str | Path, modes, camera: CameraConfig,
                  location: dict | None = None):
    from .video import process_video
    location = location or {}
    jd = store.job_dir(aid)
    try:
        store.update(aid, status="processing", message="starting")

        def prog(p, msg):
            store.update(aid, progress=round(float(p), 3), message=msg)

        rep = process_video(pipe, path, jd, aid, modes, camera, prog, location)
        if location.get("lat") is not None:
            for d in rep["defects"] + rep.get("assets", []):
                d["lat"], d["lon"] = location["lat"], location["lon"]
        rep.update({"analysis_id": aid, "source_name": Path(path).name, "annotated": rep.get("annotated_video"),
                    "location": location})
        (jd / "report.json").write_text(json.dumps(rep, indent=2))
        store.complete(aid, rep, rep.get("annotated_video"), "defects.csv")
        return rep
    except Exception as e:
        log.exception("video job failed")
        store.fail(aid, f"{e}")
        raise
