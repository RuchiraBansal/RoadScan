from __future__ import annotations

import cv2
import numpy as np

WEATHER = {
    "clear": ["a photo of a road on a clear day", "a sunny street scene with good visibility"],
    "fog": ["a photo of a road in thick fog", "a foggy hazy street with poor visibility", "a road covered in mist"],
    "rain": ["a photo of a road in heavy rain", "a wet rainy street with raindrops"],
    "snow": ["a photo of a snowy road", "a street covered in snow"],
    "night": ["a photo of a road at night", "a dark street at night with street lights"],
}

def _dark_channel(img01: np.ndarray, patch: int) -> np.ndarray:
    return cv2.erode(img01.min(axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))

def _atmosphere(img01, dark):
    n = max(1, int(dark.size * 0.001))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = img01.reshape(-1, 3)[idx].max(0)
    return np.clip(A, 0.6, 1.0)

def _guided(I, p, r, eps):
    mI = cv2.boxFilter(I, -1, (r, r))
    mp = cv2.boxFilter(p, -1, (r, r))
    cov = cv2.boxFilter(I * p, -1, (r, r)) - mI * mp
    var = cv2.boxFilter(I * I, -1, (r, r)) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, (r, r)) * I + cv2.boxFilter(b, -1, (r, r))

def transmission(img_bgr: np.ndarray, omega: float = 0.95):
    H, W = img_bgr.shape[:2]
    sc = min(1.0, 640 / max(H, W))
    small = cv2.resize(img_bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    patch = max(7, int(15 * small.shape[1] / 640) | 1)
    dark = _dark_channel(small, patch)
    A = _atmosphere(small, dark)
    t = 1 - omega * _dark_channel(small / A, patch)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    t = np.clip(_guided(gray, t.astype(np.float32), max(8, patch * 3), 1e-3), 0.02, 1)
    return cv2.resize(t, (W, H), interpolation=cv2.INTER_LINEAR), A

def dehaze(img_bgr: np.ndarray, t0: float = 0.15, strength: float = 1.0) -> np.ndarray:
    t, A = transmission(img_bgr, omega=0.95 * strength)
    I = img_bgr.astype(np.float32) / 255
    J = (I - A) / np.maximum(t, t0)[..., None] + A
    J = np.clip(J, 0, 1)
    lo, hi = np.percentile(J, 0.5), np.percentile(J, 99.5)
    J = np.clip((J - lo) / max(hi - lo, 1e-3), 0, 1)
    return (J * 255).astype(np.uint8)

def sky_mask(img_bgr: np.ndarray) -> np.ndarray:
    H, W = img_bgr.shape[:2]
    sc = 320 / W
    s = cv2.resize(img_bgr, (320, max(8, int(H * sc))))
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    cand = ((hsv[..., 2] > 140) & (cv2.blur(grad, (5, 5)) < 25)).astype(np.uint8)
    cand[int(cand.shape[0] * 0.65):] = 0
    n, lab = cv2.connectedComponents(cand)
    top = set(np.unique(lab[0])) - {0}
    m = np.isin(lab, list(top)).astype(np.uint8) if top else np.zeros_like(cand)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)

def analyze(img_bgr: np.ndarray, cam=None, road_mask: np.ndarray | None = None, clip=None) -> dict:
    H, W = img_bgr.shape[:2]
    sc = min(1.0, 640 / max(H, W))
    small = cv2.resize(img_bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32) / 255
    sky = cv2.resize(sky_mask(img_bgr).astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    ns = ~sky if (~sky).sum() > 0.2 * sky.size else np.ones_like(sky)

    t_full, A = transmission(img_bgr)
    t = cv2.resize(t_full, (small.shape[1], small.shape[0]))
    haze = float(np.mean(1 - t[ns]))
    contrast = float(gray[ns].std())
    sat = float(hsv[..., 1][ns].mean())
    lum = float(gray.mean())
    dcp_score = float(0.35 * np.clip((haze - 0.25) / 0.3, 0, 1) + 0.15 * np.clip((0.22 - contrast) / 0.12, 0, 1)
                      + 0.5 * np.clip((0.16 - sat) / 0.12, 0, 1))
    out = {"haze_density": round(haze, 3), "rms_contrast": round(contrast, 3), "mean_saturation": round(sat, 3),
           "mean_luminance": round(lum, 3)}

    weather_p = None
    scene_view = cam is None or cam.cfg.mode == "perspective"
    if clip is not None and scene_view:
        weather_p = clip.probs(img_bgr, WEATHER)
        out["weather_probabilities"] = {k: round(v, 3) for k, v in weather_p.items()}
    fog = dcp_score if weather_p is None else 0.65 * dcp_score + 0.35 * weather_p["fog"]
    if weather_p is not None and weather_p["fog"] < 0.1:
        fog = min(fog, 0.24)
    out["fog_score"] = round(fog, 3)
    out["fog_level"] = "none" if fog < 0.25 else ("light" if fog < 0.45 else ("moderate" if fog < 0.65 else "dense"))

    if cam is not None and cam.cfg.mode == "perspective" and fog >= 0.25:
        dist = np.linalg.norm(np.nan_to_num(cam.P, nan=0), axis=2) / 100.0
        sel = cam.valid & (dist > 3) & (dist < 80) & (t_full > 0.03) & (t_full < 0.99)
        if road_mask is not None:
            sel &= road_mask > 0
        if sel.sum() > 200:
            d, y = dist[sel], -np.log(t_full[sel])
            edges = np.quantile(d, np.linspace(0, 1, 13))
            xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                b = (d >= lo) & (d < hi)
                if b.sum() > 20:
                    xs.append(np.median(d[b]))
                    ys.append(np.median(y[b]))
            if len(xs) >= 4 and np.ptp(xs) > 3:
                beta = float(np.polyfit(xs, ys, 1)[0])
                out["visibility_m"] = int(round(min(5000, 2.996 / beta), -1)) if beta > 6e-4 else 5000
    if "visibility_m" not in out:
        out["visibility_m"] = None

    if not scene_view:
        out["weather"] = "n/a (close-up)"
        fog = 0.0
        out["fog_score"], out["fog_level"], out["visibility_m"] = 0.0, "none", None
    elif weather_p is not None:
        out["weather"] = max(weather_p, key=weather_p.get)
        if out["weather"] == "fog" and fog < 0.3:
            out["weather"] = "clear"
    else:
        out["weather"] = "fog" if fog >= 0.5 else ("night" if lum < 0.18 else "clear")
    night = lum < 0.2 or (weather_p is not None and weather_p["night"] > 0.5)
    out["lighting"] = "night" if night else ("low light" if lum < 0.3 else "daylight")
    sat_px = float((gray > 0.97).mean())
    out["glare"] = bool(sat_px > 0.06 and not (sky.mean() > 0.25 and sat_px < 0.2))
    out["overexposed_pct"] = round(100 * sat_px, 1)
    lap = float(cv2.Laplacian((gray * 255).astype(np.uint8), cv2.CV_64F).var())
    out["sharpness"] = round(lap, 1)
    out["blur"] = bool(lap < 60 and fog < 0.45)
    issues = [k for k, v in (("fog", fog >= 0.5), ("night", night), ("glare", out["glare"]), ("blur", out["blur"]),
                              ("rain", out["weather"] == "rain"), ("snow", out["weather"] == "snow")) if v]
    out["issues"] = issues
    out["image_quality"] = "good" if not issues else ("poor" if len(issues) >= 2 or fog >= 0.7 else "degraded")
    return out

def add_fog(img_bgr: np.ndarray, depth_m: np.ndarray, visibility_m: float, airlight: float = 0.88) -> np.ndarray:
    beta = 2.996 / visibility_m
    t = np.exp(-beta * depth_m)[..., None]
    J = img_bgr.astype(np.float32) / 255
    I = J * t + airlight * (1 - t)
    return (np.clip(I, 0, 1) * 255).astype(np.uint8)
