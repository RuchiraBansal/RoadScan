from __future__ import annotations

import hashlib
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .clip_model import ClipScorer, TextEncoder, ensure_weight
from .config import ROOT

log = logging.getLogger(__name__)

ASSET_PROMPTS: dict[str, list[str]] = {
    "signboard": ["traffic sign", "road sign", "signboard", "stop sign", "speed limit sign", "direction sign board"],
    "traffic_light": ["traffic light", "traffic signal"],
    "streetlight": ["street light", "street lamp", "lamp post"],
    "guardrail": ["guardrail", "crash barrier", "metal highway guard rail"],
    "crosswalk": ["crosswalk", "zebra crossing", "pedestrian crossing markings"],
    "manhole": ["manhole cover"],
    "speed_bump": ["speed bump", "speed breaker"],
}
ASSET_LABEL = {"signboard": "Signboard", "traffic_light": "Traffic light", "streetlight": "Streetlight",
               "guardrail": "Guardrail", "crosswalk": "Crosswalk", "manhole": "Manhole cover", "speed_bump": "Speed bump"}
CLASS_CONF = {"signboard": 0.25, "traffic_light": 0.25, "streetlight": 0.22, "guardrail": 0.2, "crosswalk": 0.2,
              "manhole": 0.25, "speed_bump": 0.25}

VERIFY = {
    "signboard": ["a photo of a road sign", "a photo of a traffic sign", "a photo of a signboard"],
    "traffic_light": ["a photo of a traffic light"],
    "streetlight": ["a photo of a street light", "a photo of a street lamp on a pole"],
    "guardrail": ["a photo of a metal guardrail", "a photo of a highway crash barrier"],
    "crosswalk": ["a photo of a zebra crossing", "a photo of a pedestrian crosswalk painted on a road"],
    "manhole": ["a photo of a manhole cover", "a photo of a round metal cover in the road"],
    "speed_bump": ["a photo of a speed bump", "a photo of a speed breaker on a road"],
}
HARD_NEGATIVES = {
    "crosswalk": ["a photo of a road with a yellow center line", "a photo of lane markings on a highway", "a photo of a road edge line"],
    "guardrail": ["a photo of the hood of a car", "a photo of an asphalt road surface", "a photo of a road with lane lines"],
    "speed_bump": ["a photo of a sidewalk curb", "a photo of the side of a car", "a photo of a pavement"],
    "manhole": ["a photo of a pothole", "a photo of a road surface"],
    "streetlight": ["a photo of a utility pole with wires", "a photo of a tree trunk"],
    "signboard": ["a photo of a shop sign on a building", "a photo of a billboard advertisement"],
    "traffic_light": ["a photo of a street lamp"],
}
DISTRACTORS = ["a photo of a building", "a photo of a tree", "a photo of a car", "a photo of the sky",
               "a photo of an empty asphalt road", "a photo of a person", "a photo of a brick wall", "a photo of grass",
               "a photo of a window", "a photo of a shop front"]

CONDITION = {
    "signboard": {
        "good": ["a clean intact road sign in good condition", "a clearly readable traffic sign"],
        "bent or knocked": ["a bent damaged road sign", "a knocked over traffic sign", "a tilted crooked road sign"],
        "faded": ["a faded sun-bleached road sign", "an unreadable washed out traffic sign"],
        "vandalised": ["a road sign covered in graffiti and stickers", "a vandalized traffic sign"],
        "rusty": ["a rusty corroded road sign"],
        "obstructed": ["a road sign hidden behind tree branches", "a traffic sign blocked by leaves"],
    },
    "traffic_light": {
        "good": ["a working traffic light in good condition"],
        "damaged": ["a broken damaged traffic light", "a smashed traffic signal"],
        "leaning": ["a leaning bent traffic light pole"],
    },
    "streetlight": {
        "good": ["a straight street light pole in good condition", "a modern street lamp"],
        "leaning": ["a leaning tilted street light pole", "a bent lamp post"],
        "broken": ["a broken street lamp", "a damaged street light with missing lamp"],
        "rusty": ["a rusty corroded lamp post"],
    },
    "guardrail": {
        "good": ["an intact straight metal guardrail", "a new highway crash barrier"],
        "bent or crashed": ["a bent crashed guardrail", "a damaged deformed crash barrier after an accident"],
        "missing sections": ["a broken guardrail with missing sections"],
        "rusty": ["a rusty corroded guardrail"],
    },
    "crosswalk": {
        "good": ["a freshly painted zebra crossing with bright white stripes"],
        "faded": ["a faded worn out zebra crossing", "a crosswalk with peeling barely visible paint"],
    },
    "manhole": {
        "good": ["a manhole cover flush with the road surface"],
        "broken or sunken": ["a broken cracked manhole cover", "a sunken manhole cover below the road surface"],
        "open": ["an open manhole without a cover"],
    },
    "speed_bump": {
        "good": ["a clearly painted speed bump"],
        "faded or broken": ["a faded speed bump without paint", "a broken crumbling speed bump"],
    },
}

ACTIONS = {
    "signboard": {"fair": "Clean sign face; check fixing and retroreflectivity", "poor": "Straighten / re-sheet or replace sign"},
    "traffic_light": {"fair": "Inspect signal head and pole", "poor": "Repair signal head / pole - urgent"},
    "streetlight": {"fair": "Inspect pole base and lamp", "poor": "Pole stability check; replace lamp or pole"},
    "guardrail": {"fair": "Treat rust; tighten bolts", "poor": "Replace damaged rail section"},
    "crosswalk": {"fair": "Schedule repainting", "poor": "Repaint crossing (thermoplastic)"},
    "manhole": {"fair": "Inspect frame and seating", "poor": "Replace / reseat cover - urgent"},
    "speed_bump": {"fair": "Repaint markings", "poor": "Rebuild hump and repaint"},
}

@dataclass
class AssetInstance:
    cls: str
    mask: np.ndarray
    conf: float
    box: tuple

def _box(m):
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

class AssetDetector:
    def __init__(self, model_name: str = "auto", device: str = "cpu", imgsz: int = 960, verify: bool = True,
                 clip: ClipScorer | None = None):
        from ultralytics import YOLOE
        if model_name == "auto":
            model_name = "yoloe-26x-seg.pt" if str(device).startswith("cuda") else "yoloe-26l-seg.pt"
        self.model_name = model_name
        path = Path(model_name)
        path = path if path.is_absolute() or path.exists() else (ROOT / model_name if (ROOT / model_name).exists() else ensure_weight(model_name))
        self.model = YOLOE(str(path))
        self.device, self.imgsz, self.verify = device, imgsz, verify
        self.clip = clip
        names = list(getattr(self.model, "names", {}).values()) if isinstance(getattr(self.model, "names", None), dict) else []
        if names and all(n in ASSET_PROMPTS for n in names):
            self.prompts, self.prompt_cls = names, names
        else:
            self.prompts, self.prompt_cls = [], []
            for c, ps in ASSET_PROMPTS.items():
                self.prompts += ps
                self.prompt_cls += [c] * len(ps)
            self._set_prompts()
        self._lock = threading.Lock()

    def _set_prompts(self):
        import torch
        key = hashlib.md5(("|".join(self.prompts) + self.model_name).encode()).hexdigest()[:10]
        cache = ROOT / "weights" / f"prompts_{Path(self.model_name).stem}_{key}.pt"
        if cache.exists():
            pe = torch.load(cache, map_location="cpu", weights_only=True)
        else:
            te = TextEncoder("mobileclip2_b.ts", "cpu")
            feats = te(self.prompts).reshape(1, len(self.prompts), -1)
            head = self.model.model.model[-1]
            with torch.no_grad():
                pe = head.get_tpe(feats.to(next(self.model.model.parameters()).dtype))
            torch.save(pe.cpu(), cache)
            del te
        self.model.set_classes(self.prompts, pe)

    def detect(self, img: np.ndarray, min_conf: float | None = None) -> list[AssetInstance]:
        H, W = img.shape[:2]
        with self._lock:
            r = self.model.predict(img, imgsz=self.imgsz, conf=min(CLASS_CONF.values()) if min_conf is None else min_conf,
                                   iou=0.6, device=self.device, retina_masks=True, verbose=False)[0]
        if r.masks is None or len(r.masks) == 0:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        cand = []
        for m, c, k in zip(masks, confs, clss):
            cls = self.prompt_cls[k]
            if c < CLASS_CONF[cls] or m.sum() < 40:
                continue
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            cand.append(AssetInstance(cls, m, float(c), _box(m)))
        cand.sort(key=lambda a: -a.conf)
        out: list[AssetInstance] = []
        for a in cand:
            dup = False
            for b in out:
                if b.cls != a.cls:
                    continue
                inter = (a.mask & b.mask).sum()
                if inter and (inter / min(a.mask.sum(), b.mask.sum()) > 0.6):
                    b.mask |= a.mask
                    b.box = _box(b.mask)
                    dup = True
                    break
            if not dup:
                out.append(a)
        out = [a for a in out if _plausible(a, H, W, img)]
        if self.verify and self.clip is not None:
            out = [a for a in out if self._verified(img, a)]
        return out

    def _verified(self, img, a: AssetInstance) -> bool:
        crop = _crop(img, a.box, 0.15)
        if min(crop.shape[:2]) < 16:
            return a.conf >= 0.35
        negs = HARD_NEGATIVES.get(a.cls, []) + DISTRACTORS
        p = self.clip.probs(crop, {"asset": VERIFY[a.cls], **{f"d{i}": [d] for i, d in enumerate(negs)}})
        a.verify_p = p["asset"]
        if a.conf >= 0.6:
            return p["asset"] >= 0.10
        return p["asset"] >= 0.35 or (a.conf >= 0.4 and p["asset"] >= 0.2)

def _stripe_count(img, mask) -> int:
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    ev = np.linalg.eigh(np.cov((pts - c).T))[1][:, 1]
    proj = (pts - c) @ ev
    bins = np.linspace(proj.min(), proj.max(), 120)
    idx = np.clip(np.digitize(proj, bins) - 1, 0, len(bins) - 2)
    prof = np.bincount(idx, weights=v[ys, xs].astype(np.float64), minlength=len(bins) - 1) / np.maximum(
        np.bincount(idx, minlength=len(bins) - 1), 1)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    thr = (np.percentile(prof, 85) + np.percentile(prof, 15)) / 2
    b = prof > thr
    return int(np.sum(b[1:] & ~b[:-1]) + (1 if b[0] else 0))

def _plausible(a: AssetInstance, H: int, W: int, img) -> bool:
    x1, y1, x2, y2 = a.box
    area = a.mask.sum() / float(H * W)
    bw, bh = (x2 - x1) / W, (y2 - y1) / H
    touches_bottom = y2 >= H - 3
    if a.cls in ("guardrail", "crosswalk", "speed_bump") and touches_bottom and bw > 0.45 and area > 0.12:
        return False
    if a.cls == "guardrail":
        _, elong = _lean_deg(a.mask)
        return elong > 3.0 and area < 0.2
    if a.cls == "crosswalk":
        return _stripe_count(img, a.mask) >= 3 and bw > 2 * bh * 0.5
    if a.cls == "speed_bump":
        return a.conf >= 0.45 and bw > bh
    if a.cls in ("signboard", "traffic_light", "manhole"):
        return area < 0.15
    return True

def _crop(img, box, pad=0.1):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = int((x2 - x1) * pad) + 2, int((y2 - y1) * pad) + 2
    return img[max(0, y1 - ph):min(H, y2 + ph), max(0, x1 - pw):min(W, x2 + pw)]

def _lean_deg(mask) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    pts -= pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov(pts.T))
    elong = math.sqrt(ev[1] / max(ev[0], 1e-6))
    v = evec[:, 1]
    return math.degrees(math.atan2(abs(v[0]), abs(v[1]))), elong

def _rust_ratio(img, mask) -> float:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0][mask], hsv[..., 1][mask] / 255.0, hsv[..., 2][mask] / 255.0
    rust = (h >= 5) & (h <= 22) & (s > 0.35) & (v > 0.15) & (v < 0.75)
    return float(rust.mean()) if len(h) else 0.0

def _paint(img, mask) -> tuple[float, float]:
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2][mask].astype(np.uint8)
    if len(v) < 30:
        return 0.0, 0.0
    t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = v > t
    if bright.all() or not bright.any():
        return float(bright.mean()), 0.0
    return float(bright.mean()), float((v[bright].mean() - v[~bright].mean()) / 255.0)

def _rail_shape(mask) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    x1, x2 = xs.min(), xs.max()
    cols = np.arange(x1, x2 + 1)
    tops, heights, have = [], [], []
    for x in cols[:: max(1, len(cols) // 200)]:
        col = np.nonzero(mask[:, x])[0]
        have.append(len(col) > 0)
        if len(col):
            tops.append((x, col.min()))
            heights.append(col.max() - col.min() + 1)
    continuity = float(np.mean(have)) if have else 0.0
    if len(tops) < 8:
        return 0.0, continuity
    t = np.array(tops, np.float64)
    coef = np.polyfit(t[:, 0], t[:, 1], 2)
    res = np.abs(t[:, 1] - np.polyval(coef, t[:, 0]))
    k = 5
    med = np.array([np.median(res[max(0, i - k // 2): i + k // 2 + 1]) for i in range(len(res))])
    return float(med.max() / max(np.median(heights), 1.0)), continuity

def _colour_fade(img, mask) -> tuple[float, float]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1][mask] / 255.0
    v = hsv[..., 2][mask] / 255.0
    return float(s.mean()), float(v.std())

def assess(img: np.ndarray, a: AssetInstance, clip: ClipScorer | None, cam=None) -> dict:
    ind, flags = {}, []
    score = 0.0
    m = a.mask
    if a.cls in ("streetlight", "traffic_light"):
        lean, elong = _lean_deg(m)
        if elong > 3.0 and lean < 30:
            ind["lean_deg"] = round(lean, 1)
            if lean > 5:
                flags.append(f"leaning {lean:.0f}°")
                score = max(score, min(1.0, (lean - 3) / 10))
    if a.cls == "signboard":
        x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            (_, _), (rw, rh), ang = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
            rect_fill = m.sum() / max(rw * rh, 1)
            rot = ((ang + 45) % 90) - 45
            if rect_fill > 0.85 and max(rw, rh) / max(min(rw, rh), 1) > 1.15:
                ind["plate_rotation_deg"] = round(rot, 1)
                if abs(rot) > 8:
                    flags.append(f"plate rotated {abs(rot):.0f}°")
                    score = max(score, min(1.0, (abs(rot) - 5) / 20))
        sat, contrast = _colour_fade(img, m)
        ind["colour_saturation"], ind["contrast"] = round(sat, 2), round(contrast, 2)
        bright = float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2][m].mean()) / 255
        big = min(a.box[2] - a.box[0], a.box[3] - a.box[1]) >= 48
        if big and bright > 0.35 and sat < 0.18 and contrast < 0.12:
            flags.append("low colour and contrast (faded?)")
            score = max(score, 0.5)
    if a.cls in ("guardrail", "streetlight", "manhole"):
        r = _rust_ratio(img, m)
        ind["rust_ratio"] = round(r, 3)
        if r > 0.12:
            flags.append(f"rust {r * 100:.0f}% of surface")
            score = max(score, min(1.0, r * 2.5))
    if a.cls == "guardrail":
        dev, cont = _rail_shape(m)
        ind["deformation"], ind["continuity"] = round(dev, 2), round(cont, 2)
        if dev > 0.8:
            flags.append("deformed rail profile")
            score = max(score, min(1.0, dev / 2))
        if cont < 0.85:
            flags.append(f"gap: {100 * (1 - cont):.0f}% of length missing")
            score = max(score, min(1.0, (1 - cont) * 2.5))
    if a.cls in ("crosswalk", "speed_bump"):
        cov, con = _paint(img, m)
        ind["paint_coverage"], ind["paint_contrast"] = round(cov, 2), round(con, 2)
        wear = 0.6 * float(np.clip(1 - cov / 0.42, 0, 1)) + 0.4 * float(np.clip(1 - con / 0.35, 0, 1))
        ind["marking_wear_pct"] = round(100 * wear)
        if wear > 0.35:
            flags.append(f"marking worn {100 * wear:.0f}%")
        score = max(score, wear)
    clip_p, clip_type = None, None
    crop = _crop(img, a.box, 0.12)
    if clip is not None and min(crop.shape[:2]) >= 40:
        groups = CONDITION[a.cls]
        p_all = clip.probs(crop, groups)
        clip_type = max((k for k in p_all if k != "good"), key=lambda k: p_all[k])
        p2 = clip.probs(crop, {"good": groups["good"], "damaged": groups[clip_type]})
        clip_p = p2["damaged"]
        ind["clip_damage_prob"] = round(clip_p, 2)
    if clip_p is None:
        dmg = score
        conf = "low"
    else:
        clip_ev = float(np.clip((clip_p - 0.5) / 0.4, 0, 1))
        if score > 0:
            dmg = max(score, 0.5 * score + 0.5 * clip_ev)
        else:
            strong = clip_p > 0.9 and min(crop.shape[:2]) >= 96
            dmg = 0.85 * clip_ev if strong else min(0.6, 0.85 * clip_ev)
        conf = "high" if (score > 0.4) == (clip_p > 0.7) else "medium"
        if clip_p > 0.75 and clip_type and not any(clip_type.split()[0] in f for f in flags):
            flags.append(f"{clip_type} (visual)")
    cond = "good" if dmg < 0.4 else ("fair" if dmg < 0.65 else "poor")
    out = {"condition": cond, "condition_score": round(100 * (1 - dmg)), "damage": flags,
           "assessment_confidence": conf, "indicators": ind,
           "action": "No action" if cond == "good" else ACTIONS[a.cls][cond]}
    if cam is not None and cam.cfg.mode == "perspective":
        ys, xs = np.nonzero(m)
        yb = ys.max()
        xb = int(np.median(xs[ys >= yb - 2]))
        P = cam.P[min(yb, cam.H - 1), min(xb, cam.W - 1)]
        if np.all(np.isfinite(P)):
            out["distance_m"] = round(float(np.linalg.norm(P)) / 100, 1)
    if a.cls in ("crosswalk", "speed_bump", "manhole") and cam is not None:
        area = float(np.nansum(cam.area[m & cam.valid])) / 1e4
        if area > 0:
            out["area_m2"] = round(area, 2)
    return out
