from __future__ import annotations

import csv
import math
from pathlib import Path

CSV_COLUMNS = [
    "analysis_id", "defect_id", "type", "subtype", "severity", "priority", "confidence",
    "frame", "time_s", "frames_seen",
    "length_cm", "mean_width_mm", "max_width_mm", "area_cm2", "equivalent_diameter_cm",
    "max_depth_cm", "depth_uncertainty_cm", "depth_confidence", "mean_depth_cm", "volume_l", "repair_material_kg", "orientation_deg",
    "depth_method", "severity_basis", "condition", "condition_score", "damage_findings", "distance_m",
    "repair", "snapshot",
    "chainage", "section_code", "lane_no", "lat", "lon",
]

RATING_BANDS = [(86, "Good"), (71, "Satisfactory"), (56, "Fair"), (41, "Poor"), (26, "Very poor"), (11, "Serious"), (0, "Failed")]
CRACK_SEV_W = {"low": 1.0, "moderate": 2.0, "high": 3.5}
POT_SEV_W = {"low": 1.0, "moderate": 2.5, "high": 5.0}

def rating(score: float) -> str:
    for lo, name in RATING_BANDS:
        if score >= lo:
            return name
    return "Failed"

def summarize(defects: list[dict], surveyed_m2: float) -> dict:
    cracks = [d for d in defects if d["type"] == "crack"]
    joints = [d for d in defects if d["type"] == "joint"]
    pots = [d for d in defects if d["type"] == "pothole"]
    A = max(surveyed_m2, 0.25)
    crack_len_m = sum(d["measurements"].get("length_cm", 0) for d in cracks) / 100
    weighted = 0.0
    for d in cracks:
        m = d["measurements"]
        w = CRACK_SEV_W.get(d["severity"], 1)
        if d.get("subtype") == "alligator":
            weighted += max(m.get("length_cm", 0) / 100, 4 * m.get("bbox_area_m2", m.get("area_cm2", 0) / 1e4)) * w * 1.5
        else:
            weighted += m.get("length_cm", 0) / 100 * w
    crack_density = weighted / A
    dc = 45.0 * (1 - math.exp(-crack_density / 1.0))
    pw = sum(POT_SEV_W.get(d["severity"], 1) for d in pots)
    pd = pw / A * 10.0
    dp = 55.0 * (1 - math.exp(-pd / 4.0))
    score = round(max(0.0, 100.0 - (dc + dp - dc * dp / 100.0)))
    sev_counts = {s: 0 for s in ("low", "moderate", "high")}
    for d in cracks + pots:
        sev_counts[d["severity"]] = sev_counts.get(d["severity"], 0) + 1
    types = {}
    for d in cracks:
        types[d["subtype"]] = types.get(d["subtype"], 0) + 1
    out = {
        "n_defects": len(cracks) + len(pots),
        "n_cracks": len(cracks),
        "n_potholes": len(pots),
        "n_joints": len(joints),
        "crack_types": types,
        "severity_counts": sev_counts,
        "total_crack_length_m": round(crack_len_m, 2),
        "max_crack_width_mm": round(max([d["measurements"].get("max_width_cm", 0) * 10 for d in cracks] or [0]), 1),
        "total_pothole_area_m2": round(sum(d["measurements"].get("area_m2", 0) for d in pots), 3),
        "max_pothole_depth_cm": round(max([d["measurements"].get("max_depth_cm") or 0 for d in pots] or [0]), 1),
        "total_pothole_volume_l": round(sum(d["measurements"].get("volume_l") or 0 for d in pots), 2),
        "repair_material_kg": round(sum(d["measurements"].get("repair_material_kg") or 0 for d in pots), 1),
        "surveyed_area_m2": round(surveyed_m2, 2),
        "crack_density_m_per_m2": round(crack_len_m / A, 3),
        "health_score": round(score, 1),
        "rating": rating(score),
        "deduct_cracks": round(dc, 1),
        "deduct_potholes": round(dp, 1),
    }
    out["urgent"] = sum(1 for d in cracks + pots if d["severity"] == "high")
    return out

def write_csv(path: str | Path, analysis_id: str, defects: list[dict], location: dict | None = None):
    location = location or {}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for d in defects:
            m = d.get("measurements", {})
            w.writerow({
                "analysis_id": analysis_id, "defect_id": d["id"], "type": d["type"], "subtype": d.get("subtype", ""),
                "severity": d.get("severity", ""), "priority": d.get("priority", ""), "confidence": d.get("confidence", ""),
                "frame": d.get("frame", ""), "time_s": d.get("time_s", ""), "frames_seen": d.get("frames_seen", ""),
                "length_cm": m.get("length_cm", ""),
                "mean_width_mm": round(m["mean_width_cm"] * 10, 1) if "mean_width_cm" in m else "",
                "max_width_mm": round(m["max_width_cm"] * 10, 1) if "max_width_cm" in m else "",
                "area_cm2": m.get("area_cm2", ""), "equivalent_diameter_cm": m.get("equivalent_diameter_cm", ""),
                "max_depth_cm": m.get("max_depth_cm", ""), "depth_uncertainty_cm": m.get("depth_uncertainty_cm", ""),
                "depth_confidence": m.get("depth_confidence", ""), "mean_depth_cm": m.get("mean_depth_cm", ""),
                "volume_l": m.get("volume_l", ""), "repair_material_kg": m.get("repair_material_kg", ""),
                "orientation_deg": m.get("orientation_deg", ""), "depth_method": m.get("depth_method", ""),
                "severity_basis": m.get("severity_basis", ""),
                "condition": d.get("condition", ""), "condition_score": m.get("condition_score", ""),
                "damage_findings": "; ".join(d.get("damage", [])), "distance_m": m.get("distance_m", ""),
                "repair": d.get("repair", ""), "snapshot": d.get("snapshot", ""),
                "chainage": location.get("chainage", ""), "section_code": location.get("section_code", ""),
                "lane_no": location.get("lane_no", ""), "lat": d.get("lat", location.get("lat", "")),
                "lon": d.get("lon", location.get("lon", "")),
            })
