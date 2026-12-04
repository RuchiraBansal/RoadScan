from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .config import CameraConfig

class CameraModel:
    def __init__(self, cfg: CameraConfig, width: int, height: int):
        self.cfg = cfg
        self.W, self.H = int(width), int(height)
        self.flat = cfg.mode == "scale" and cfg.cm_per_px
        hfov = math.radians(cfg.hfov_deg)
        self.f = (self.W / 2.0) / math.tan(hfov / 2.0)
        self.cx, self.cy = self.W / 2.0, self.H / 2.0
        if self.flat:
            self.h = (cfg.cm_per_px / 100.0) * self.f
            self.theta = math.pi / 2
        else:
            self.h = cfg.height_m
            self.theta = math.radians(90.0 if cfg.mode == "topdown" else cfg.pitch_deg)
        self.g = np.array([0.0, math.cos(self.theta), math.sin(self.theta)])
        self.x_axis = np.array([1.0, 0.0, 0.0])
        self.fwd = np.cross(self.x_axis, self.g)
        self._build()

    def _build(self):
        H, W = self.H, self.W
        if self.flat:
            s = float(self.cfg.cm_per_px)
            u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            self.lat = (u - self.cx) * s
            self.lon = (self.cy - v) * s
            self.P = np.dstack([self.lat, -self.lon, np.full_like(u, self.h * 100.0)])
            self.Z = np.full((H, W), self.h, np.float32)
            self.area = np.full((H, W), s * s, np.float32)
            self.scale = np.full((H, W), s, np.float32)
            self.valid = np.ones((H, W), bool)
            self.rays = np.dstack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)])
            return
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        rays = np.dstack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)])
        denom = rays @ self.g
        valid = denom > 1e-6
        t = np.where(valid, self.h / np.maximum(denom, 1e-6), np.nan)
        P = rays * t[..., None]
        dist = np.linalg.norm(P, axis=2)
        valid &= np.nan_to_num(dist, nan=np.inf) < self.cfg.max_range_m
        P = np.where(valid[..., None], P, np.nan) * 100.0
        dPu = np.gradient(P, axis=1)
        dPv = np.gradient(P, axis=0)
        area = np.linalg.norm(np.cross(dPu, dPv), axis=2)
        area = np.where(valid & np.isfinite(area), area, np.nan)
        self.rays = rays.astype(np.float32)
        self.P = P.astype(np.float32)
        self.Z = np.where(valid, t, np.nan).astype(np.float32)
        self.area = area.astype(np.float32)
        self.scale = np.sqrt(self.area).astype(np.float32)
        self.valid = valid & np.isfinite(self.area)
        self.lat = (P @ self.x_axis).astype(np.float32)
        self.lon = (P @ self.fwd).astype(np.float32)

    def road_xy(self, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        return np.stack([self.lat[ys, xs], self.lon[ys, xs]], axis=1)

    def points(self, ys, xs) -> np.ndarray:
        return self.P[ys, xs]

    def describe(self) -> dict:
        c = self.cfg
        out = {"mode": c.mode, "height_m": round(self.h, 3), "pitch_deg": round(math.degrees(self.theta), 1),
               "hfov_deg": c.hfov_deg}
        mid = self.scale[int(self.H * 0.75), self.W // 2]
        if np.isfinite(mid):
            out["cm_per_px_at_lower_centre"] = round(float(mid), 4)
        return out

@lru_cache(maxsize=3)
def _cached(key):
    cfg_items, W, H = key
    return CameraModel(CameraConfig(**dict(cfg_items)), W, H)

def get_camera(cfg: CameraConfig, width: int, height: int) -> CameraModel:
    from dataclasses import asdict
    return _cached((tuple(sorted(asdict(cfg).items())), int(width), int(height)))
