from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraModel, get_camera
from .config import CameraConfig, Settings, load_settings
from .depth import DepthEstimator
from .detector import SegDetector, select_device
from .measure import PRIORITY, REPAIR, measure_crack, pothole_geometry, pothole_severity_for
from .report import summarize
from .road_mask import RoadSegmenter
from .viz import draw_defects, legend

DEFECT_VERIFY = {
    "crack": (["a photo of a crack in asphalt", "a photo of a cracked road surface", "a photo of a crack in concrete"],
              ["a photo of tram rails in a road", "a photo of a painted white lane marking", "a photo of a yellow road line",
               "a photo of a shadow on a road", "a photo of a curb edge", "a photo of a car", "a photo of a building",
               "a photo of a smooth undamaged road", "a photo of tyre marks on a road", "a photo of a tree branch"]),
    "pothole": (["a photo of a pothole in a road", "a photo of a damaged road with a hole"],
                ["a photo of a manhole cover", "a photo of a shadow on a road", "a photo of a drain grate",
                 "a photo of a car", "a photo of a smooth undamaged road", "a photo of a building", "a photo of grass"]),
}

ASSET_SEVERITY = {"good": "none", "fair": "moderate", "poor": "high"}
ASSET_PRIORITY = {"good": "-", "fair": "P2 - schedule", "poor": "P1 - urgent"}

def _exists(weights: str) -> bool:
    parts = [p.strip() for p in str(weights).split(",") if p.strip()]
    return bool(parts) and all(Path(p).exists() for p in parts)

log = logging.getLogger(__name__)

@dataclass
class ImageResult:
    report: dict
    annotated: np.ndarray
    masks: dict = field(default_factory=dict)
    depth_maps: dict = field(default_factory=dict)
    road_mask: np.ndarray | None = None
    work: np.ndarray | None = None

def public(d: dict) -> dict:
    out = {k: v for k, v in d.items() if not k.startswith("_")}
    if "measurements" in out:
        out["measurements"] = {k: v for k, v in out["measurements"].items() if not k.startswith("_")}
    return out

class RoadDefectPipeline:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or load_settings()
        self.device = select_device(self.s.models.device)
        self._crack = self._pothole = self._depth = self._road = None
        self._clip = self._assets = None
        self._clip_failed = self._assets_failed = False
        self._lock = threading.RLock()

    @property
    def crack(self) -> SegDetector | None:
        with self._lock:
            if self._crack is None and _exists(self.s.models.crack_weights):
                m = self.s.models
                self._crack = SegDetector(m.crack_weights, "crack", self.device, m.crack_conf, m.iou, m.imgsz,
                                          m.tile_size, m.tile_overlap, merge="union", tta=m.accuracy == "high")
            return self._crack

    @property
    def pothole(self) -> SegDetector | None:
        with self._lock:
            if self._pothole is None and _exists(self.s.models.pothole_weights):
                m = self.s.models
                self._pothole = SegDetector(m.pothole_weights, "pothole", self.device, m.pothole_conf, m.iou, m.imgsz,
                                            m.tile_size, m.tile_overlap, merge="instances", tta=m.accuracy == "high")
            return self._pothole

    @property
    def depth(self) -> DepthEstimator:
        with self._lock:
            if self._depth is None:
                self._depth = DepthEstimator(self.s.models.depth_backend, self.device)
            return self._depth

    @property
    def road(self) -> RoadSegmenter:
        with self._lock:
            if self._road is None:
                self._road = RoadSegmenter(self.s.models.road_mask, self.s.models.road_weights, self.device)
            return self._road

    @property
    def clip(self):
        with self._lock:
            if self._clip is None and not self._clip_failed:
                try:
                    from .clip_model import ClipScorer
                    self._clip = ClipScorer(device=self.device)
                except Exception as e:
                    self._clip_failed = True
                    log.warning("CLIP unavailable (%s): asset verification/condition and weather use indicators only", e)
            return self._clip

    @property
    def assets(self):
        with self._lock:
            if self._assets is None and not self._assets_failed:
                try:
                    from .assets import AssetDetector
                    a = self.s.assets
                    self._assets = AssetDetector(a.model, self.device, a.imgsz, a.verify, self.clip)
                except Exception as e:
                    self._assets_failed = True
                    log.warning("asset detector unavailable: %s", e)
            return self._assets

    def warmup(self, assets: bool = True):
        _ = self.crack, self.pothole, self.depth, self.road, self.clip
        if assets:
            _ = self.assets
        return self.status()

    def status(self) -> dict:
        def names(w):
            return ", ".join(Path(p).name for p in str(w).split(",") if p.strip()) if _exists(w) else None
        return {
            "device": self.device,
            "accuracy_mode": self.s.models.accuracy,
            "crack_model": names(self.s.models.crack_weights),
            "pothole_model": names(self.s.models.pothole_weights),
            "asset_model": self._assets.model_name if self._assets else None,
            "vision_language": "clip-vit-b32" if self._clip else None,
            "depth_backend": (self._depth.flavour if self._depth.backend == "midas" else self._depth.backend) if self._depth else self.s.models.depth_backend,
            "road_mask_backend": self._road.backend if self._road else self.s.models.road_mask,
        }

    def verified(self, img: np.ndarray, kind: str, box, conf: float) -> bool:
        if not self.s.models.verify_defects or self.clip is None or conf >= 0.7:
            return True
        from .assets import _crop
        crop = _crop(img, box, 0.25)
        if min(crop.shape[:2]) < 20:
            return True
        pos, neg = DEFECT_VERIFY[kind]
        p = self.clip.probs(crop, {"yes": pos, **{f"n{i}": [n] for i, n in enumerate(neg)}})
        return p["yes"] >= (0.25 if conf >= 0.4 else 0.4)

    def detect_assets(self, img: np.ndarray, cam: CameraModel, id_prefix: str = "") -> tuple[list[dict], dict]:
        from .assets import ASSET_LABEL, assess
        out, masks = [], {}
        if self.assets is None:
            return out, masks
        allowed = set(self.s.assets.classes)
        H, W = img.shape[:2]
        n = 0
        for a in self.assets.detect(img):
            if a.cls not in allowed:
                continue
            r = assess(img, a, self.clip, cam)
            n += 1
            did = f"{id_prefix}A{n}"
            meas = {k: v for k, v in r.items() if k not in ("condition", "damage", "action", "indicators")}
            meas.update(r["indicators"])
            d = {"id": did, "type": "asset", "subtype": a.cls, "label": ASSET_LABEL[a.cls], "confidence": round(a.conf, 3),
                 "box": [int(v) for v in a.box], "condition": r["condition"], "damage": r["damage"],
                 "severity": ASSET_SEVERITY[r["condition"]], "priority": ASSET_PRIORITY[r["condition"]],
                 "repair": r["action"], "measurements": meas, "polygon": _polygon(a.mask),
                 "_touches_edge": a.box[0] <= 2 or a.box[1] <= 2 or a.box[2] >= W - 2 or a.box[3] >= H - 2}
            out.append(d)
            masks[did] = a.mask
        return out, masks

    def detect(self, img: np.ndarray, cam: CameraModel, modes=("crack", "pothole"), road_mask=None,
               with_depth: bool = True, id_prefix: str = "") -> tuple[list[dict], dict, dict]:
        H, W = img.shape[:2]
        defects, masks, depth_maps = [], {}, {}
        ccfg, pcfg = self.s.crack, self.s.pothole
        nc = nj = npot = 0

        def edge(box):
            return box[0] <= 2 or box[1] <= 2 or box[2] >= W - 2 or box[3] >= H - 2

        if "crack" in modes and self.crack is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for inst in self.crack.predict(img, road_mask):
                m = measure_crack(inst.mask, cam, ccfg, gray)
                if m is None:
                    continue
                if m["straightness"] >= 0.985 and m["length_cm"] >= 250 and not m["is_joint"]:
                    continue
                if cam.cfg.mode == "perspective" and m["length_cm"] < 15:
                    continue
                elong = m["length_cm"] / max(m["mean_width_cm"], 1e-3)
                if elong < (8 if cam.cfg.mode == "perspective" else 4) and m["crack_type"] != "alligator":
                    continue
                if not self.verified(img, "crack", inst.box, inst.conf):
                    continue
                skel = m.pop("_skeleton")
                ref = m.pop("_refined")
                if m["is_joint"]:
                    nj += 1
                    did, typ, sev = f"{id_prefix}J{nj}", "joint", "low"
                else:
                    nc += 1
                    did, typ, sev = f"{id_prefix}C{nc}", "crack", m["severity"]
                key = ("alligator" if m["crack_type"] == "alligator" else "crack", sev)
                x1, y1, x2, y2 = inst.box
                ys, xs = np.nonzero(inst.mask)
                xy = cam.road_xy(ys, xs)
                xy = xy[np.all(np.isfinite(xy), 1)]
                if len(xy):
                    m["bbox_area_m2"] = round(float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1])) / 1e4, 4)
                d = {
                    "id": did, "type": typ, "subtype": m["crack_type"], "confidence": round(inst.conf, 3),
                    "box": [int(v) for v in inst.box], "severity": sev if typ == "crack" else "n/a",
                    "priority": PRIORITY[sev] if typ == "crack" else "-", "repair": REPAIR.get(key, "") if typ == "crack" else "Joint - no action",
                    "measurements": m, "_skeleton": skel, "_touches_edge": edge(inst.box),
                    "polygon": _polygon(inst.mask),
                }
                if ref is not None:
                    full = np.zeros_like(inst.mask)
                    r_, (oy, ox) = ref
                    full[oy:oy + r_.shape[0], ox:ox + r_.shape[1]] = r_
                    d["_refined_mask"] = full
                defects.append(d)
                masks[did] = inst.mask

        if "pothole" in modes and self.pothole is not None:
            insts = self.pothole.predict(img, road_mask, min_road_frac=0.3)
            disp = None
            for inst in insts:
                g = pothole_geometry(inst.mask, cam)
                if g is None or g["area_cm2"] < pcfg.min_area_cm2:
                    continue
                if not self.verified(img, "pothole", inst.box, inst.conf):
                    continue
                npot += 1
                did = f"{id_prefix}P{npot}"
                dep = {}
                if with_depth:
                    dep = self.depth.pothole_depth(img, inst.mask, cam, pcfg, disp, road_mask, g["equivalent_diameter_cm"])
                    dmap = dep.pop("_depth_map", None)
                    if dmap is not None:
                        depth_maps[did] = dmap
                g.update(dep)
                if g.get("volume_cm3"):
                    g["repair_material_kg"] = round(g["volume_cm3"] / 1e6 * pcfg.asphalt_density_kg_m3 * pcfg.compaction_factor, 1)
                sev, g["severity_basis"] = pothole_severity_for(g)
                d = {
                    "id": did, "type": "pothole", "subtype": "pothole", "confidence": round(inst.conf, 3),
                    "box": [int(v) for v in inst.box], "severity": sev, "priority": PRIORITY[sev],
                    "repair": REPAIR[("pothole", sev)], "measurements": g, "_touches_edge": edge(inst.box),
                    "polygon": _polygon(inst.mask),
                }
                defects.append(d)
                masks[did] = inst.mask
        if "assets" in modes:
            ad, am = self.detect_assets(img, cam, id_prefix)
            defects += ad
            masks.update(am)
        return defects, masks, depth_maps

    def scene(self, img: np.ndarray, cam: CameraModel, road=None) -> dict | None:
        if not self.s.scene.enabled:
            return None
        from .scene import analyze
        return analyze(img, cam, road, self.clip if self.s.scene.clip_weather else None)

    def prepare(self, img: np.ndarray, cam: CameraModel, road=None) -> tuple[np.ndarray, dict | None]:
        sc = self.scene(img, cam, road)
        mode = self.s.scene.dehaze
        if sc is not None and (mode == "always" or (mode == "auto" and sc["fog_level"] in ("moderate", "dense"))):
            from .scene import dehaze
            sc["dehazed"] = True
            return dehaze(img), sc
        if sc is not None:
            sc["dehazed"] = False
        return img, sc

    def analyze_image(self, img: np.ndarray, modes=("crack", "pothole"), camera: CameraConfig | None = None,
                      with_depth: bool = True, show_road: bool = False) -> ImageResult:
        t0 = time.time()
        camera = camera or self.s.camera
        H, W = img.shape[:2]
        cam = get_camera(camera, W, H)
        road = self.road(img, camera.mode)
        work, scene = self.prepare(img, cam, road)
        found, masks, dmaps = self.detect(work, cam, modes, road, with_depth)
        defects = [d for d in found if d["type"] != "asset"]
        assets = [d for d in found if d["type"] == "asset"]
        surveyed = float(np.nansum(cam.area[(road > 0) & cam.valid])) / 1e4
        summary = summarize(defects, surveyed)
        summary.update(asset_summary(assets))
        if scene:
            summary.update({"weather": scene["weather"], "fog_level": scene["fog_level"], "visibility_m": scene["visibility_m"]})
        ann = draw_defects(work, found, masks, road, dmaps, show_road=show_road)
        legend(ann, summary, scene)
        report = {
            "media_type": "image",
            "modes": list(modes),
            "image_size": [W, H],
            "camera": cam.describe(),
            "road_mask": self.road.resolve(camera.mode),
            "accuracy_mode": self.s.models.accuracy,
            "depth_backend": (self.depth.flavour if self.depth.backend == "midas" else self.depth.backend) if (with_depth and "pothole" in modes) else "off",
            "processing_s": round(time.time() - t0, 2),
            "scene": scene,
            "summary": summary,
            "defects": [public(d) for d in defects],
            "assets": [public(d) for d in assets],
        }
        return ImageResult(report, ann, masks, dmaps, road, work)

def asset_summary(assets: list[dict]) -> dict:
    by_cls, cond = {}, {"good": 0, "fair": 0, "poor": 0}
    for a in assets:
        by_cls[a["subtype"]] = by_cls.get(a["subtype"], 0) + 1
        cond[a["condition"]] = cond.get(a["condition"], 0) + 1
    return {"n_assets": len(assets), "asset_classes": by_cls, "asset_condition": cond,
            "assets_needing_action": cond["fair"] + cond["poor"]}

def _polygon(mask: np.ndarray, max_pts: int = 80):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    eps = 0.5
    while len(c) > max_pts:
        c = cv2.approxPolyDP(c, eps, True)
        eps *= 1.6
    return c.reshape(-1, 2).astype(int).tolist()

_PIPE: RoadDefectPipeline | None = None

def get_pipeline() -> RoadDefectPipeline:
    global _PIPE
    if _PIPE is None:
        _PIPE = RoadDefectPipeline()
    return _PIPE
