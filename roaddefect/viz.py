from __future__ import annotations

import cv2
import numpy as np

SEV_COLORS = {
    "low": (60, 200, 255),
    "moderate": (0, 140, 255),
    "high": (40, 40, 230),
}
JOINT_COLOR = (230, 160, 40)
ASSET_COLORS = {"good": (91, 143, 47), "fair": (61, 163, 232), "poor": (44, 55, 210)}
POTHOLE_EDGE = (255, 255, 255)

def _font(img):
    s = max(img.shape[:2]) / 1000.0
    return max(0.4, 0.55 * s * 1.4), max(1, int(round(1.6 * s)))

def label_box(img, text, org, color, fs, th):
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    x, y = int(org[0]), int(org[1])
    x = min(max(0, x), img.shape[1] - tw - 6)
    y = max(tht + 6, y)
    cv2.rectangle(img, (x, y - tht - 6), (x + tw + 6, y + base - 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0) if lum > 140 else (255, 255, 255), th, cv2.LINE_AA)

def draw_defects(img: np.ndarray, defects: list[dict], masks: dict, road_mask=None, depth_maps: dict | None = None,
                 show_depth: bool = True, show_road: bool = False) -> np.ndarray:
    out = img.copy()
    fs, th = _font(img)
    if show_road and road_mask is not None:
        edge = cv2.Canny(road_mask, 50, 150)
        out[cv2.dilate(edge, np.ones((3, 3), np.uint8)) > 0] = (120, 220, 120)
    overlay = out.copy()
    for d in defects:
        m = masks.get(d["id"])
        if m is None:
            continue
        sev = d.get("severity", "low")
        col = JOINT_COLOR if d["type"] == "joint" else SEV_COLORS.get(sev, (0, 255, 255))
        if d["type"] == "asset":
            col = ASSET_COLORS.get(d.get("condition"), (200, 200, 200))
            overlay[m] = (0.55 * overlay[m] + 0.45 * np.array(col)).astype(np.uint8)
            continue
        if d.get("_refined_mask") is not None:
            overlay[m] = (0.6 * overlay[m] + 0.4 * np.array(col)).astype(np.uint8)
            overlay[d["_refined_mask"]] = col
        elif d["type"] == "pothole" and show_depth and depth_maps and d["id"] in depth_maps:
            dm = depth_maps[d["id"]]
            mx = max(1e-3, float(dm.max()))
            heat = cv2.applyColorMap((np.clip(dm / mx, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            overlay[m] = heat[m]
        else:
            overlay[m] = col
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for d in defects:
        m = masks.get(d["id"])
        if m is None:
            continue
        sev = d.get("severity", "low")
        col = JOINT_COLOR if d["type"] == "joint" else SEV_COLORS.get(sev, (0, 255, 255))
        if d["type"] == "asset":
            col = ASSET_COLORS.get(d.get("condition"), (200, 200, 200))
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, POTHOLE_EDGE if d["type"] == "pothole" else col, max(1, th))
        sk = d.get("_skeleton")
        if sk is not None:
            s, (oy, ox) = sk
            ys, xs = np.nonzero(s)
            out[ys + oy, xs + ox] = (255, 255, 255)
        x1, y1, x2, y2 = d["box"]
        mm = d.get("measurements", {})
        if d["type"] == "asset":
            txt = f"{d['id']} {d.get('label', d.get('subtype', ''))} {d.get('condition', '')}"
        elif d["type"] == "pothole":
            txt = f"{d['id']} {mm.get('area_m2', 0):.3f}m2"
            if mm.get("max_depth_cm") is not None:
                txt += f" d{mm['max_depth_cm']:.1f}cm"
        elif d["type"] == "joint":
            txt = f"{d['id']} joint {mm.get('length_cm', 0):.0f}cm"
        else:
            txt = f"{d['id']} {d.get('subtype', '')[:5]} L{mm.get('length_cm', 0):.0f} W{mm.get('mean_width_cm', 0) * 10:.1f}mm"
        label_box(out, txt, (x1, y1 - 2), col, fs, th)
    return out

def legend(img: np.ndarray, summary: dict | None = None, scene: dict | None = None) -> np.ndarray:
    fs, th = _font(img)
    fs *= 0.85
    items = [("low", SEV_COLORS["low"]), ("moderate", SEV_COLORS["moderate"]), ("high", SEV_COLORS["high"]), ("joint", JOINT_COLOR)]
    sizes = [cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0] for n, _ in items]
    sw = sizes[0][1] + 2
    total_w = sum(w + sw + 18 for w, _ in sizes) + 6
    hgt = max(h for _, h in sizes) + 14
    y2 = img.shape[0] - 6
    cv2.rectangle(img, (6, y2 - hgt), (6 + total_w, y2), (34, 41, 46), -1)
    x = 14
    for (name, col), (w, h) in zip(items, sizes):
        cv2.rectangle(img, (x, y2 - hgt // 2 - sw // 2), (x + sw, y2 - hgt // 2 + sw // 2), col, -1)
        cv2.putText(img, name, (x + sw + 6, y2 - hgt // 2 + h // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (240, 240, 240), th, cv2.LINE_AA)
        x += w + sw + 18
    if summary:
        txt = f"Road health {summary.get('health_score', 0):.0f}/100  cracks {summary.get('n_cracks', 0)}  potholes {summary.get('n_potholes', 0)}"
        if summary.get("n_assets"):
            txt += f"  assets {summary['n_assets']}"
        label_box(img, txt, (8, int(28 * fs * 1.8)), (34, 41, 46), fs, th)
    if scene and (scene.get("issues") or scene.get("dehazed")):
        bits = []
        if scene.get("fog_level") not in (None, "none"):
            v = scene.get("visibility_m")
            bits.append(f"fog {scene['fog_level']}" + (f", visibility ~{v} m" if v else ""))
        bits += [i for i in scene.get("issues", []) if i != "fog"]
        if scene.get("dehazed"):
            bits.append("dehazed for detection")
        label_box(img, "  ".join(bits), (8, int(28 * fs * 1.8) * 2), (120, 90, 40), fs, th)
    return img

def crop_snapshot(frame: np.ndarray, box, pad_ratio: float = 0.25, min_size: int = 96) -> np.ndarray:
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = int((x2 - x1) * pad_ratio) + 8, int((y2 - y1) * pad_ratio) + 8
    x1, y1, x2, y2 = max(0, x1 - pw), max(0, y1 - ph), min(W, x2 + pw), min(H, y2 + ph)
    crop = frame[y1:y2, x1:x2]
    if min(crop.shape[:2]) < min_size and min(crop.shape[:2]) > 0:
        s = min_size / min(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return crop
