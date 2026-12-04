from __future__ import annotations

import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from roaddefect import CAMERA_PRESETS, camera_from, get_pipeline
from roaddefect.service import analyze_image_and_store, decode_image, exif_gps, media_type, run_video_job
from roaddefect.storage import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

pipe = get_pipeline()
store = Store(pipe.s.data_dir)
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-job")
_ready = {"models": False, "error": None}

app = FastAPI(title="Road Defect Detection & Measurement API", version="1.0.0",
              description="Crack & pothole segmentation with physical measurement, road-asset inventory with condition "
                          "assessment (YOLOE-26 + CLIP), fog / visibility analysis with dehazing, multi-frame video confirmation.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
(Path(pipe.s.data_dir) / "jobs").mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=str(Path(pipe.s.data_dir) / "jobs")), name="files")

@app.on_event("startup")
def _warm():
    def go():
        try:
            pipe.warmup()
            _ready["models"] = True
            log.info("models ready: %s", pipe.status())
        except Exception as e:
            _ready["error"] = str(e)
            log.exception("model warm-up failed")
    threading.Thread(target=go, daemon=True).start()

def _camera(preset, cm_per_px, height_m, pitch_deg, hfov_deg):
    try:
        return camera_from(preset or None, cm_per_px=cm_per_px, height_m=height_m, pitch_deg=pitch_deg, hfov_deg=hfov_deg)
    except Exception as e:
        raise HTTPException(422, f"bad camera parameters: {e}")

async def _read_limited(f: UploadFile, limit_mb: int) -> bytes:
    data = await f.read(limit_mb * 1024 * 1024 + 1)
    if len(data) > limit_mb * 1024 * 1024:
        raise HTTPException(413, f"file too large (max {limit_mb} MB)")
    if not data:
        raise HTTPException(400, "empty file")
    return data

async def _handle(modes, file, preset, cm_per_px, height_m, pitch_deg, hfov_deg, road_name, lat, lon, with_depth=True):
    kind = media_type(file.filename or "")
    if kind is None:
        raise HTTPException(415, "unsupported file type - use an image (jpg/png/bmp/webp/tif) or video (mp4/avi/mov/mkv/webm)")
    if "crack" in modes and pipe.crack is None:
        raise HTTPException(503, "crack model weights not found (weights/crack_seg.pt)")
    if "pothole" in modes and pipe.pothole is None:
        raise HTTPException(503, "pothole model weights not found (weights/pothole_seg.pt)")
    if "assets" in modes and pipe.assets is None:
        raise HTTPException(503, "asset model unavailable (weights/yoloe-26l-seg.pt; run scripts/download_models.py)")
    cam = _camera(preset, cm_per_px, height_m, pitch_deg, hfov_deg)
    loc = {"road_name": road_name or "", "lat": lat, "lon": lon}
    if kind == "image":
        data = await _read_limited(file, pipe.s.max_image_mb)
        if lat is None:
            gps = exif_gps(data)
            if gps:
                loc["lat"], loc["lon"] = gps
        try:
            img = decode_image(data)
        except ValueError as e:
            raise HTTPException(422, str(e))
        from starlette.concurrency import run_in_threadpool
        with_infer = lambda: analyze_image_and_store(pipe, store, img, file.filename, modes, cam, loc, "api", with_depth)
        aid, report, _ = await run_in_threadpool(with_infer)
        report["status"] = "completed"
        report["files_base"] = f"/files/{aid}/"
        return report
    data = await _read_limited(file, pipe.s.max_video_mb)
    aid = store.create(file.filename, "video", modes, cam.__dict__, loc["road_name"], lat, lon, "api")
    path = store.job_dir(aid) / ("input" + Path(file.filename).suffix.lower())
    path.write_bytes(data)
    executor.submit(run_video_job, pipe, store, aid, path, modes, cam, loc)
    return JSONResponse({"job_id": aid, "status": "queued", "poll": f"/api/jobs/{aid}"}, status_code=202)

@app.get("/api/health")
def health():
    st = pipe.status() if _ready["models"] else {}
    return {"status": "ok" if _ready["models"] else ("error" if _ready["error"] else "loading"),
            "error": _ready["error"], **st, "queue": executor._work_queue.qsize()}

@app.get("/api/config")
def config():
    s = pipe.s
    return {"camera_presets": CAMERA_PRESETS, "default_camera": s.camera.__dict__,
            "crack": s.crack.__dict__, "pothole": s.pothole.__dict__, "video": s.video.__dict__,
            "limits": {"max_image_mb": s.max_image_mb, "max_video_mb": s.max_video_mb}}

def _endpoint(modes):
    async def ep(file: UploadFile = File(...), preset: str | None = Form(None), cm_per_px: float | None = Form(None),
                 height_m: float | None = Form(None), pitch_deg: float | None = Form(None), hfov_deg: float | None = Form(None),
                 road_name: str | None = Form(None), lat: float | None = Form(None), lon: float | None = Form(None),
                 depth: bool = Form(True)):
        return await _handle(modes, file, preset, cm_per_px, height_m, pitch_deg, hfov_deg, road_name, lat, lon, depth)
    return ep

app.post("/api/detect/pothole", summary="Pothole detection + area/diameter/depth/volume (image: sync)")(_endpoint(("pothole",)))
app.post("/api/detect/crack", summary="Crack detection + width/length/type (image: sync, video: async job)")(_endpoint(("crack",)))
app.post("/api/detect/combined", summary="Cracks + potholes in one report (image: sync, video: async job)")(_endpoint(("crack", "pothole")))
app.post("/api/detect/assets", summary="Road assets (signs, lights, streetlights, guardrails, crosswalks, manholes, speed bumps) + condition")(_endpoint(("assets",)))
app.post("/api/detect/full", summary="Full survey: cracks, potholes and road assets, with weather / fog / visibility")(_endpoint(("crack", "pothole", "assets")))

@app.get("/api/jobs/{aid}")
def job(aid: str):
    a = store.get(aid, full=True)
    if not a:
        raise HTTPException(404, "job not found")
    out = {"job_id": aid, "status": a["status"], "progress": a["progress"], "message": a["message"], "error": a["error"],
           "media_type": a["media_type"], "source_name": a["source_name"]}
    if a["status"] == "completed":
        out["result"] = a["report"]
        out["files_base"] = f"/files/{aid}/"
    return out

@app.get("/api/analyses")
def analyses(limit: int = 200):
    return store.list(limit)

@app.get("/api/analyses/{aid}")
def analysis(aid: str):
    a = store.get(aid, full=True)
    if not a:
        raise HTTPException(404, "not found")
    a["files_base"] = f"/files/{aid}/"
    return a

@app.delete("/api/analyses/{aid}")
def delete(aid: str):
    store.delete(aid)
    return {"deleted": aid}

@app.get("/api/analyses/{aid}/csv")
def csv(aid: str):
    p = Path(pipe.s.data_dir) / "jobs" / aid / "defects.csv"
    if not p.exists():
        raise HTTPException(404, "CSV not available")
    return FileResponse(p, media_type="text/csv", filename=f"defects_{aid}.csv")

@app.get("/api/analyses/{aid}/report.html", response_class=HTMLResponse)
def printable(aid: str):
    from roaddefect.printable import inspection_sheet
    a = store.get(aid, full=True)
    if not a or a["status"] != "completed":
        raise HTTPException(404, "no completed analysis with this id")
    return inspection_sheet(a, f"/files/{aid}/")

@app.get("/api/stats")
def stats():
    return store.stats()

@app.get("/api/defects")
def defects(analysis_id: str | None = None):
    return store.defects(analysis_id)

DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(DIST / "assets")), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
