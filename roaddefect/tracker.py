from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

@dataclass
class Track:
    id: int
    label: str
    box: tuple
    first_frame: int
    last_frame: int
    hits: int = 1
    missed: int = 0
    state: str = "candidate"
    observations: list = field(default_factory=list)
    best_score: float = -1.0
    best: dict | None = None
    best_frame: int = -1
    snapshot: object = None
    vel: tuple = (0.0, 0.0)

    def predicted(self, frame_idx: int) -> tuple:
        dt = frame_idx - self.last_frame
        dx, dy = self.vel[0] * dt, self.vel[1] * dt
        b = self.box
        return (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)

def category(label: str) -> str:
    return label.split(":")[0]

class DefectTracker:
    def __init__(self, min_hits: int | dict = 5, max_missed: int = 3, iou_thr: float = 0.15, dist_ratio: float = 0.12):
        self.min_hits_map = min_hits if isinstance(min_hits, dict) else {}
        self.min_hits = max(1, min_hits if isinstance(min_hits, int) else max(min_hits.values()))
        self.max_missed = max_missed
        self.iou_thr, self.dist_ratio = iou_thr, dist_ratio
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next = 1

    def need(self, label: str) -> int:
        return max(1, self.min_hits_map.get(category(label), self.min_hits))

    def update(self, frame_idx: int, detections: list[dict], frame_diag: float, frame=None, snap_fn=None,
               evaluated: set | None = None):
        for d in detections:
            d.setdefault("_track", d.get("label"))
        newly = []
        active = [t for t in self.tracks]
        used = set()
        pairs = []
        for ti, t in enumerate(active):
            for di, d in enumerate(detections):
                if d["_track"] != t.label:
                    continue
                pb = t.predicted(frame_idx)
                s = max(iou(pb, d["box"]), iou(t.box, d["box"]))
                if s < self.iou_thr:
                    ca = np.array([(pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2])
                    cb = np.array([(d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2])
                    dist = np.linalg.norm(ca - cb) / frame_diag
                    if dist > self.dist_ratio:
                        continue
                    s = 0.5 * (1 - dist / self.dist_ratio) * self.iou_thr
                pairs.append((s, ti, di))
        pairs.sort(reverse=True)
        matched_t = set()
        for s, ti, di in pairs:
            if ti in matched_t or di in used:
                continue
            matched_t.add(ti)
            used.add(di)
            t, d = active[ti], detections[di]
            dt = max(1, frame_idx - t.last_frame)
            c_old = ((t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2)
            c_new = ((d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2)
            v = ((c_new[0] - c_old[0]) / dt, (c_new[1] - c_old[1]) / dt)
            t.vel = v if t.hits == 1 else (0.5 * t.vel[0] + 0.5 * v[0], 0.5 * t.vel[1] + 0.5 * v[1])
            t.box, t.last_frame, t.hits, t.missed = d["box"], frame_idx, t.hits + 1, 0
            self._observe(t, frame_idx, d, frame, snap_fn)
            if t.state != "confirmed":
                t.state = "confirming"
                if t.hits >= self.need(t.label):
                    t.state = "confirmed"
                    newly.append(t)
        for ti, t in enumerate(active):
            if ti not in matched_t and (evaluated is None or category(t.label) in evaluated):
                t.missed += 1
        for di, d in enumerate(detections):
            if di in used:
                continue
            t = Track(self._next, d["_track"], d["box"], frame_idx, frame_idx)
            self._next += 1
            self._observe(t, frame_idx, d, frame, snap_fn)
            if self.need(t.label) <= 1:
                t.state = "confirmed"
                newly.append(t)
            self.tracks.append(t)
        keep = []
        for t in self.tracks:
            if t.missed > self.max_missed:
                if t.state != "confirmed":
                    t.state = "discarded"
                self.finished.append(t)
            else:
                keep.append(t)
        self.tracks = keep
        return newly

    def _observe(self, t: Track, frame_idx, d, frame, snap_fn):
        t.observations.append((frame_idx, d))
        b = d["box"]
        touches_edge = d.get("_touches_edge", False)
        score = (b[2] - b[0]) * (b[3] - b[1]) * d.get("confidence", 0.5) * (0.5 if touches_edge else 1.0)
        if score > t.best_score:
            t.best_score, t.best, t.best_frame = score, d, frame_idx
            if snap_fn is not None and frame is not None:
                t.snapshot = snap_fn(frame, d)

    def flush(self):
        for t in self.tracks:
            if t.state != "confirmed":
                t.state = "discarded"
            self.finished.append(t)
        self.tracks = []
        return [t for t in self.finished if t.state == "confirmed"]

    def active_states(self):
        return {t.id: t.state for t in self.tracks}

def aggregate(t: Track) -> dict:
    obs = [d for _, d in t.observations if not d.get("_touches_edge")] or [d for _, d in t.observations]
    out = dict(t.best)
    meas = dict(out.get("measurements", {}))
    for k, v in list(meas.items()):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = [o["measurements"].get(k) for o in obs if isinstance(o.get("measurements", {}).get(k), (int, float))]
            if vals:
                q = 75 if any(s in k for s in ("length", "area", "diameter", "volume", "perimeter")) else 50
                meas[k] = round(float(np.percentile(vals, q)), 2)
    out["measurements"] = meas
    out["track_id"] = t.id
    out["first_frame"], out["last_frame"], out["frames_seen"] = t.first_frame, t.last_frame, t.hits
    out["confidence"] = round(float(np.mean([o.get("confidence", 0) for o in obs])), 3)
    return out
