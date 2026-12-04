from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY, created_at REAL, source_name TEXT, media_type TEXT, modes TEXT,
    status TEXT, progress REAL DEFAULT 0, message TEXT, error TEXT,
    camera TEXT, summary TEXT, report TEXT, annotated TEXT, csv TEXT,
    road_name TEXT, lat REAL, lon REAL, origin TEXT
);
CREATE TABLE IF NOT EXISTS defects (
    analysis_id TEXT, defect_id TEXT, type TEXT, subtype TEXT, severity TEXT, confidence REAL,
    length_cm REAL, mean_width_mm REAL, max_width_mm REAL, area_cm2 REAL, diameter_cm REAL,
    max_depth_cm REAL, volume_l REAL, time_s REAL, snapshot TEXT, lat REAL, lon REAL, created_at REAL,
    PRIMARY KEY (analysis_id, defect_id)
);
CREATE INDEX IF NOT EXISTS ix_def_type ON defects(type);
"""

class Store:
    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "roaddefect.db"
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    def job_dir(self, aid: str) -> Path:
        p = self.dir / "jobs" / aid
        p.mkdir(parents=True, exist_ok=True)
        return p

    def create(self, source_name: str, media_type: str, modes, camera: dict, road_name: str = "",
               lat=None, lon=None, origin: str = "api") -> str:
        aid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO analyses (id, created_at, source_name, media_type, modes, status, progress, message, camera, road_name, lat, lon, origin)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (aid, time.time(), source_name, media_type, ",".join(modes), "queued", 0.0, "queued", json.dumps(camera),
                 road_name, lat, lon, origin),
            )
        return aid

    def update(self, aid: str, **kw):
        if not kw:
            return
        for k in ("summary", "report", "camera"):
            if k in kw and not isinstance(kw[k], str):
                kw[k] = json.dumps(kw[k])
        cols = ", ".join(f"{k}=?" for k in kw)
        with self._lock, self._conn() as c:
            c.execute(f"UPDATE analyses SET {cols} WHERE id=?", (*kw.values(), aid))

    def complete(self, aid: str, report: dict, annotated: str | None, csv: str | None):
        lat_lon = self.get(aid) or {}
        with self._lock, self._conn() as c:
            c.execute(
                "UPDATE analyses SET status='completed', progress=1, message='done', summary=?, report=?, annotated=?, csv=? WHERE id=?",
                (json.dumps(report["summary"]), json.dumps(report), annotated, csv, aid),
            )
            c.execute("DELETE FROM defects WHERE analysis_id=?", (aid,))
            for d in report["defects"] + report.get("assets", []):
                m = d.get("measurements", {})
                c.execute(
                    "INSERT INTO defects VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (aid, d["id"], d["type"], d.get("subtype"), d.get("severity"), d.get("confidence"),
                     m.get("length_cm"), (m.get("mean_width_cm") or 0) * 10 if "mean_width_cm" in m else None,
                     (m.get("max_width_cm") or 0) * 10 if "max_width_cm" in m else None, m.get("area_cm2"),
                     m.get("equivalent_diameter_cm"), m.get("max_depth_cm"), m.get("volume_l"), d.get("time_s"),
                     d.get("snapshot"), d.get("lat", lat_lon.get("lat")), d.get("lon", lat_lon.get("lon")), time.time()),
                )

    def fail(self, aid: str, error: str):
        self.update(aid, status="failed", error=error[:2000], message="failed")

    def get(self, aid: str, full: bool = False) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM analyses WHERE id=?", (aid,)).fetchone()
        return self._row(r, full) if r else None

    def list(self, limit: int = 200, full: bool = False) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r, full) for r in rows]

    def defects(self, analysis_id: str | None = None) -> list[dict]:
        q = "SELECT d.*, a.source_name, a.road_name, a.media_type FROM defects d JOIN analyses a ON a.id = d.analysis_id"
        args = ()
        if analysis_id:
            q += " WHERE d.analysis_id=?"
            args = (analysis_id,)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY d.created_at DESC", args).fetchall()]

    def delete(self, aid: str):
        import shutil
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM defects WHERE analysis_id=?", (aid,))
            c.execute("DELETE FROM analyses WHERE id=?", (aid,))
        shutil.rmtree(self.dir / "jobs" / aid, ignore_errors=True)

    @staticmethod
    def _row(r, full):
        d = dict(r)
        for k in ("summary", "camera", "report"):
            if d.get(k):
                try:
                    d[k] = json.loads(d[k])
                except Exception:
                    pass
        if not full:
            d.pop("report", None)
        return d

    def stats(self) -> dict:
        with self._conn() as c:
            an = [dict(r) for r in c.execute("SELECT id, created_at, source_name, media_type, summary, road_name FROM analyses WHERE status='completed' ORDER BY created_at").fetchall()]
            defs = [dict(r) for r in c.execute("SELECT * FROM defects").fetchall()]
        for a in an:
            a["summary"] = json.loads(a["summary"]) if a["summary"] else {}
        by_type, by_sev, by_sub = {}, {}, {}
        asset_cls: dict = {}
        cond_name = {"none": "good", "moderate": "fair", "high": "poor"}
        for d in defs:
            if d["type"] == "asset":
                row = asset_cls.setdefault(d["subtype"], {"good": 0, "fair": 0, "poor": 0})
                row[cond_name.get(d["severity"], "good")] += 1
                continue
            by_type[d["type"]] = by_type.get(d["type"], 0) + 1
            if d["type"] != "joint":
                by_sev[d["severity"]] = by_sev.get(d["severity"], 0) + 1
            if d["type"] == "crack":
                by_sub[d["subtype"]] = by_sub.get(d["subtype"], 0) + 1
        scores = [a["summary"].get("health_score") for a in an if a["summary"].get("health_score") is not None]
        return {
            "analyses": len(an),
            "defects": len([d for d in defs if d["type"] not in ("joint", "asset")]),
            "assets": sum(sum(v.values()) for v in asset_cls.values()),
            "asset_inventory": asset_cls,
            "assets_needing_action": sum(v["fair"] + v["poor"] for v in asset_cls.values()),
            "by_type": by_type, "by_severity": by_sev, "crack_types": by_sub,
            "avg_health": round(sum(scores) / len(scores), 1) if scores else None,
            "total_crack_length_m": round(sum((d["length_cm"] or 0) for d in defs if d["type"] == "crack") / 100, 2),
            "total_pothole_area_m2": round(sum((d["area_cm2"] or 0) for d in defs if d["type"] == "pothole") / 1e4, 3),
            "total_pothole_volume_l": round(sum((d["volume_l"] or 0) for d in defs if d["type"] == "pothole"), 2),
            "trend": [{"id": a["id"], "t": a["created_at"], "name": a["source_name"], "score": a["summary"].get("health_score"),
                       "cracks": a["summary"].get("n_cracks", 0), "potholes": a["summary"].get("n_potholes", 0),
                       "assets": a["summary"].get("n_assets", 0), "fog": a["summary"].get("fog_level")} for a in an],
            "weather": {w: sum(1 for a in an if a["summary"].get("weather") == w) for w in
                        sorted({a["summary"].get("weather") for a in an if a["summary"].get("weather")})},
            "widths_mm": [d["mean_width_mm"] for d in defs if d["type"] == "crack" and d["mean_width_mm"]],
            "depths_cm": [d["max_depth_cm"] for d in defs if d["type"] == "pothole" and d["max_depth_cm"] is not None],
            "points": [{"lat": d["lat"], "lon": d["lon"], "type": d["type"] if d["type"] != "asset" else d["subtype"], "severity": d["severity"], "id": d["defect_id"],
                        "analysis": d["analysis_id"]} for d in defs if d["lat"] is not None and d["lon"] is not None],
        }
