from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .camera import CameraModel
from .config import CrackConfig, PotholeConfig

SEV_ORDER = {"low": 0, "moderate": 1, "high": 2}

def _crop(mask: np.ndarray, pad: int = 3):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y1, y2 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
    x1, x2 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
    return y1, y2, x1, x2

_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

def trace_paths(skel: np.ndarray) -> list[list[tuple[int, int]]]:
    H, W = skel.shape
    pts = set(zip(*np.nonzero(skel)))
    if not pts:
        return []

    def nbrs(p):
        y, x = p
        return [(y + dy, x + dx) for dy, dx in _NB if (y + dy, x + dx) in pts]

    deg = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p, d in deg.items() if d != 2}
    visited, paths, seen_pairs = set(), [], set()
    for n in nodes:
        for q in nbrs(n):
            if q in nodes:
                key = tuple(sorted((n, q)))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    paths.append([n, q])
                continue
            if q in visited:
                continue
            path, prev, cur = [n, q], n, q
            visited.add(q)
            while True:
                cand = [r for r in nbrs(cur) if r != prev and r not in visited and r not in path[-3:]]
                nxt_nodes = [r for r in cand if r in nodes]
                nxt = [r for r in cand if r not in nodes]
                if nxt_nodes and (not nxt or len(path) > 2):
                    path.append(nxt_nodes[0])
                    break
                if not nxt:
                    break
                nxt.sort(key=lambda r: abs(r[0] - cur[0]) + abs(r[1] - cur[1]))
                prev, cur = cur, nxt[0]
                visited.add(cur)
                path.append(cur)
            paths.append(path)
    for p in pts - visited - nodes:
        if p in visited:
            continue
        path, prev, cur = [p], None, p
        visited.add(p)
        while True:
            nxt = [r for r in nbrs(cur) if r != prev and r not in visited]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            visited.add(cur)
            path.append(cur)
        path.append(p)
        paths.append(path)
    return paths

def _smooth_len(P3: np.ndarray, win: int = 7) -> float:
    P3 = P3[np.all(np.isfinite(P3), 1)]
    n = len(P3)
    if n < 2:
        return 0.0
    w = min(win, n if n % 2 else n - 1)
    if w >= 3:
        k = np.ones(w) / w
        pad = w // 2
        ext = np.vstack([np.repeat(P3[:1], pad, 0), P3, np.repeat(P3[-1:], pad, 0)])
        sm = np.stack([np.convolve(ext[:, i], k, mode="valid") for i in range(3)], 1)
        sm[0], sm[-1] = P3[0], P3[-1]
    else:
        sm = P3
    return float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum())

def _skeleton_length(skel: np.ndarray, P: np.ndarray) -> tuple[float, int]:
    paths = trace_paths(skel)
    total = 0.0
    for path in paths:
        ys, xs = np.array(path).T
        total += _smooth_len(P[ys, xs].astype(np.float64))
    return total, len(paths)

def _neighbour_count(skel: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    return cv2.filter2D(skel.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT).astype(np.int32)

def _count_clusters(points_mask: np.ndarray) -> int:
    if not points_mask.any():
        return 0
    m = cv2.dilate(points_mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    n, _ = cv2.connectedComponents(m)
    return n - 1

def crack_severity(mean_width_cm: float, cfg: CrackConfig) -> str:
    w_mm = mean_width_cm * 10.0
    lo, hi = cfg.severity_mm
    return "low" if w_mm <= lo else ("moderate" if w_mm <= hi else "high")

def refine_crack_pixels(gray: np.ndarray, m: np.ndarray) -> np.ndarray | None:
    region = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool)
    if region.sum() < 30:
        return None
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    k = int(np.clip(4 * dt.max() + 3, 9, 61)) | 1
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    vals = bh[region]
    if vals.max() - vals.min() < 8:
        return None
    t, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ref = ((bh > t) & region).astype(np.uint8)
    ref = cv2.morphologyEx(ref, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ref = cv2.morphologyEx(ref, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    sk = skeletonize(m.astype(bool))
    near = cv2.dilate(ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(dt.max()) + 3,) * 2)).astype(bool)
    if sk.sum() == 0 or (near & sk).sum() / sk.sum() < 0.5 or ref.sum() < 0.08 * m.sum():
        return None
    return ref

def measure_crack(mask: np.ndarray, cam: CameraModel, cfg: CrackConfig, gray: np.ndarray | None = None) -> dict | None:
    box = _crop(mask)
    if box is None:
        return None
    y1, y2, x1, x2 = box
    m = mask[y1:y2, x1:x2].astype(np.uint8)
    if cfg.gap_close_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.gap_close_px, cfg.gap_close_px))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    P = cam.P[y1:y2, x1:x2]
    scale = cam.scale[y1:y2, x1:x2]
    area = cam.area[y1:y2, x1:x2]
    valid = cam.valid[y1:y2, x1:x2]
    if (m.astype(bool) & valid).sum() < 0.5 * m.sum():
        return None

    skel = skeletonize(m.astype(bool)) & valid
    if skel.sum() < 3:
        return None
    refined = refine_crack_pixels(gray[y1:y2, x1:x2], m) if gray is not None else None
    wm = refined if refined is not None else m
    wskel = skeletonize(wm.astype(bool)) & valid if refined is not None else skel
    if wskel.sum() < 3:
        wm, wskel, refined = m, skel, None
    dt = cv2.distanceTransform(wm, cv2.DIST_L2, 5)
    w_px = np.maximum(1.0, 2.0 * dt[wskel] - 1.0)
    w_cm = w_px * scale[wskel]
    w_cm = w_cm[np.isfinite(w_cm)]
    if len(w_cm) == 0:
        return None
    core = w_cm[(w_cm >= np.percentile(w_cm, 10))] if len(w_cm) > 10 else w_cm
    mean_w = float(np.mean(core))
    length, n_branches = _skeleton_length(skel, P)
    if length < cfg.min_length_cm:
        return None

    ys, xs = np.nonzero(skel)
    xy = np.stack([cam.lat[y1:y2, x1:x2][ys, xs], cam.lon[y1:y2, x1:x2][ys, xs]], 1)
    xy = xy[np.all(np.isfinite(xy), 1)]
    xy_c = xy - xy.mean(0)
    cov = np.cov(xy_c.T) if len(xy_c) > 2 else np.eye(2)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    angle = math.degrees(math.atan2(abs(major[0]), abs(major[1])))
    extent = float(np.ptp(xy_c @ major)) if len(xy_c) else 0.0
    minor_extent = float(np.ptp(xy_c @ evecs[:, 0])) if len(xy_c) else 0.0
    straightness = min(1.0, extent / length) if length > 0 else 0.0

    nb = _neighbour_count(skel)
    junctions = _count_clusters(skel & (nb >= 3))
    endpoints = int((skel & (nb == 1)).sum())
    n_cc, _ = cv2.connectedComponents(m)
    inv = (1 - m).astype(np.uint8)
    n_bg, lab_bg, st_bg, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border_labels = set(np.unique(np.concatenate([lab_bg[0], lab_bg[-1], lab_bg[:, 0], lab_bg[:, -1]])))
    holes = sum(1 for i in range(1, n_bg) if i not in border_labels and st_bg[i, cv2.CC_STAT_AREA] >= 6)

    if holes >= cfg.alligator_min_holes or (
        junctions >= cfg.alligator_min_junctions and minor_extent > 0.35 * max(extent, 1e-6)
    ):
        ctype = "alligator"
    elif angle <= cfg.longitudinal_max_deg:
        ctype = "longitudinal"
    elif angle >= cfg.transverse_min_deg:
        ctype = "transverse"
    else:
        ctype = "diagonal"

    width_cv = float(np.std(core) / mean_w) if mean_w > 0 else 1.0
    is_joint = (
        ctype in ("longitudinal", "transverse")
        and cfg.joint_min_width_cm <= mean_w <= cfg.joint_max_width_cm
        and straightness >= cfg.joint_min_straightness
        and width_cv <= cfg.joint_max_width_cv
        and length >= cfg.joint_min_length_cm
    )
    area_cm2 = float(np.nansum(area[m.astype(bool)]))
    res = {
        "length_cm": round(length, 1),
        "mean_width_cm": round(mean_w, 2),
        "median_width_cm": round(float(np.median(w_cm)), 2),
        "max_width_cm": round(float(np.percentile(w_cm, 95)), 2),
        "width_cv": round(width_cv, 3),
        "area_cm2": round(area_cm2, 1),
        "orientation_deg": round(angle, 1),
        "straightness": round(straightness, 3),
        "junctions": int(junctions),
        "branches": int(n_branches),
        "endpoints": endpoints,
        "holes": int(holes),
        "crack_type": ctype,
        "is_joint": bool(is_joint),
        "severity": crack_severity(mean_w, cfg),
        "skeleton_px": int(skel.sum()),
    }
    wys, wxs = np.nonzero(wskel)
    pix = np.stack([wxs, wys], 1).astype(np.float64)
    pix -= pix.mean(0)
    pax = np.linalg.eigh(np.cov(pix.T))[1][:, 1] if len(pix) > 2 else np.array([1.0, 0.0])
    order = np.argsort(pix @ pax)
    wp = (np.maximum(1.0, 2.0 * dt[wys, wxs] - 1.0) * scale[wys, wxs])[order]
    if len(wp) > 60:
        idx = np.linspace(0, len(wp) - 1, 60).astype(int)
        wp = wp[idx]
    res["width_profile_cm"] = [round(float(v), 2) for v in wp if np.isfinite(v)]
    res["width_refined"] = refined is not None
    res["_skeleton"] = (skel, (y1, x1))
    res["_refined"] = (refined.astype(bool), (y1, x1)) if refined is not None else None
    return res

def pothole_geometry(mask: np.ndarray, cam: CameraModel) -> dict | None:
    box = _crop(mask)
    if box is None:
        return None
    y1, y2, x1, x2 = box
    m = mask[y1:y2, x1:x2]
    valid = cam.valid[y1:y2, x1:x2]
    if (m & valid).sum() < 0.6 * m.sum():
        return None
    area = float(np.nansum(cam.area[y1:y2, x1:x2][m]))
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    cy_, cx_ = c[:, 1] + y1, c[:, 0] + x1
    pts3 = cam.P[cy_, cx_]
    ok = np.all(np.isfinite(pts3), 1)
    pts3 = pts3[ok]
    perim = float(np.linalg.norm(np.diff(np.vstack([pts3, pts3[:1]]), axis=0), axis=1).sum()) if len(pts3) > 2 else 0.0
    xy = np.stack([cam.lat[cy_, cx_], cam.lon[cy_, cx_]], 1)[ok].astype(np.float32)
    if len(xy) >= 3:
        x_, y_ = xy[:, 0].astype(np.float64), xy[:, 1].astype(np.float64)
        poly_area = 0.5 * abs(np.dot(x_, np.roll(y_, 1)) - np.dot(y_, np.roll(x_, 1)))
        area = 0.5 * (area + poly_area)
    if len(xy) >= 5:
        (_, _), (a, b), _ = cv2.minAreaRect(xy)
        major, minor = max(a, b), min(a, b)
    else:
        major = minor = 0.0
    eq_d = math.sqrt(4 * area / math.pi) if area > 0 else 0.0
    circ = (4 * math.pi * area / perim ** 2) if perim > 0 else 0.0
    return {
        "area_cm2": round(area, 1),
        "area_m2": round(area / 1e4, 4),
        "perimeter_cm": round(perim, 1),
        "equivalent_diameter_cm": round(eq_d, 1),
        "length_cm": round(float(major), 1),
        "width_cm": round(float(minor), 1),
        "circularity": round(min(1.0, circ), 3),
    }

def pothole_severity(depth_cm: float | None, diameter_cm: float) -> str:
    d_mm = (depth_cm or 0.0) * 10.0
    dia_mm = diameter_cm * 10.0
    if dia_mm > 750:
        return "moderate" if d_mm <= 25 else "high"
    col = 0 if dia_mm <= 200 else (1 if dia_mm <= 450 else 2)
    if depth_cm is None:
        return ["low", "low", "moderate"][col]
    row = 0 if d_mm <= 25 else (1 if d_mm <= 50 else 2)
    table = [["low", "low", "moderate"], ["low", "moderate", "high"], ["moderate", "moderate", "high"]]
    return table[row][col]

def pothole_severity_for(m: dict) -> tuple[str, str]:
    dia = m.get("equivalent_diameter_cm", 0.0)
    if m.get("max_depth_cm") is not None and m.get("depth_confidence") != "low":
        return pothole_severity(m["max_depth_cm"], dia), "depth x diameter (ASTM D6433)"
    return pothole_severity(None, dia), "diameter only - depth unverified, measure on site"

REPAIR = {
    ("crack", "low"): "Monitor; seal at next routine maintenance",
    ("crack", "moderate"): "Crack sealing / filling",
    ("crack", "high"): "Crack filling with partial-depth patch",
    ("alligator", "low"): "Surface seal (slurry / chip seal)",
    ("alligator", "moderate"): "Partial-depth patch",
    ("alligator", "high"): "Full-depth patch / reconstruction",
    ("pothole", "low"): "Partial-depth patch (cold mix)",
    ("pothole", "moderate"): "Partial-depth patch (hot mix)",
    ("pothole", "high"): "Full-depth patch - urgent",
}

PRIORITY = {"high": "P1 - urgent", "moderate": "P2 - schedule", "low": "P3 - monitor"}
