from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraModel
from .config import ROOT, PotholeConfig

log = logging.getLogger(__name__)
DEPTH_ANYTHING = "depth-anything/Depth-Anything-V2-Small-hf"

class DepthEstimator:
    def __init__(self, backend: str = "auto", device: str = "cpu", weights: str | None = None, input_size: int = 384):
        self.backend = "none"
        self.device = device
        self.input_size = input_size
        self.ensemble_sizes = (320, 448, 576)
        self.model = None
        self.flavour = "midas-small"
        self._lock = threading.Lock()
        weights = weights or str(ROOT / "weights" / "midas_v21_small_256.pt")
        self.hf_model = None
        if backend in ("auto", "depth_anything"):
            try:
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                name = DEPTH_ANYTHING
                self.hf_proc = AutoImageProcessor.from_pretrained(name)
                self.hf_model = AutoModelForDepthEstimation.from_pretrained(name).eval().to(device)
                self.backend = "midas"
                self.flavour = "depth-anything-v2"
            except Exception as e:
                log.info("Depth Anything V2 not available (%s) - trying MiDaS", str(e).splitlines()[0][:120])
        if self.hf_model is None and backend in ("auto", "midas", "depth_anything") and Path(weights).exists():
            try:
                import torch
                from .midas_small import load_midas_small
                self.model = load_midas_small(weights, device)
                self.backend = "midas"
                self.flavour = "midas-small"
            except Exception as e:
                log.warning("MiDaS unavailable (%s) - using shading heuristic", e)
        if self.backend == "none" and backend != "none":
            self.backend = "shading"

    def disparity(self, img_bgr: np.ndarray, size: int | None = None) -> np.ndarray | None:
        if self.backend != "midas":
            return None
        import torch
        H, W = img_bgr.shape[:2]
        if self.hf_model is not None:
            from PIL import Image
            inp = self.hf_proc(images=Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)), return_tensors="pt").to(self.device)
            with self._lock, torch.no_grad():
                d = self.hf_model(**inp).predicted_depth
                d = torch.nn.functional.interpolate(d.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False)
            return d.squeeze().cpu().numpy().astype(np.float32)
        sc = (size or self.input_size) / max(H, W)
        h = max(32, int(round(H * sc / 32)) * 32)
        w = max(32, int(round(W * sc / 32)) * 32)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_CUBIC)
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with self._lock, torch.no_grad():
            d = self.model(t)
            d = torch.nn.functional.interpolate(d.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False)
        return d.squeeze().cpu().numpy().astype(np.float32)

    def disparity_crop(self, img_bgr: np.ndarray, mask: np.ndarray, pad_ratio: float = 0.9, size: int | None = None) -> np.ndarray | None:
        if self.backend != "midas":
            return None
        ys, xs = np.nonzero(mask)
        H, W = mask.shape
        y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = int(pad_ratio * max(y2 - y1, x2 - x1)) + 8
        Y1, Y2, X1, X2 = max(0, y1 - pad), min(H, y2 + pad), max(0, x1 - pad), min(W, x2 + pad)
        out = np.full((H, W), np.nan, np.float32)
        out[Y1:Y2, X1:X2] = self.disparity(img_bgr[Y1:Y2, X1:X2], size)
        return out

    def pothole_depth(self, img_bgr, mask: np.ndarray, cam: CameraModel, cfg: PotholeConfig,
                      disparity: np.ndarray | None = None, road_mask: np.ndarray | None = None,
                      eq_diameter_cm: float | None = None, metric_depth: np.ndarray | None = None) -> dict:
        if self.backend == "none":
            return {"depth_method": "none"}
        ys, xs = np.nonzero(mask)
        if len(ys) < 20:
            return {"depth_method": self.backend}
        r_px = max(4, int(cfg.ring_ratio * np.sqrt(len(ys) / np.pi)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
        k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m8 = mask.astype(np.uint8)
        ring = cv2.dilate(m8, k).astype(bool) & ~cv2.dilate(m8, k_in).astype(bool) & cam.valid
        if road_mask is not None:
            ring &= road_mask.astype(bool)
        inside = mask.astype(bool) & cam.valid
        if ring.sum() < 15 or inside.sum() < 15:
            return {"depth_method": self.backend}

        iyx = np.nonzero(inside)
        spread = None
        if metric_depth is not None:
            depth = self._depth_from_Z(metric_depth, ring, inside, cam)
            method = "metric-sensor"
        elif self.backend == "midas":
            if disparity is not None:
                disps = [disparity]
            elif self.hf_model is not None:
                disps = [self.disparity_crop(img_bgr, mask)]
            else:
                disps = [self.disparity_crop(img_bgr, mask, size=sz) for sz in self.ensemble_sizes]
            runs = []
            for disp in disps:
                rg = ring & np.isfinite(disp)
                Zp, ok = self._metric_from_disparity(disp, rg, inside, cam)
                if ok:
                    dv = self._depth_from_Z(Zp, rg, inside, cam)
                    if dv is not None:
                        runs.append(dv)
            if not runs:
                return {"depth_method": self.flavour, "depth_note": "could not calibrate (degenerate ring)"}
            stack = np.stack(runs)
            depth = np.median(stack, 0)
            if len(runs) > 1:
                spread = stack
            method = f"{self.flavour}-monocular"
        else:
            return self._shading(img_bgr, mask, ring, cam, cfg, eq_diameter_cm)
        if depth is None:
            return {"depth_method": method}
        depth = np.where(np.isfinite(depth), depth, 0)
        dtm = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)[iyx]
        core = dtm >= 0.2 * max(float(dtm.max()), 1e-6)
        if core.sum() < 10:
            core = np.ones_like(core)
        cap = cfg.max_depth_cm
        if eq_diameter_cm:
            cap = min(cap, 0.6 * eq_diameter_cm)
        clipped = bool(np.percentile(depth[core], 95) > cap)
        if spread is not None:
            p95s = np.percentile(np.minimum(np.nan_to_num(spread[:, core]), cap), 95, axis=1)
            spread = float((p95s.max() - p95s.min()) / 2)
        if method.endswith("-monocular") and np.percentile(depth[core], 95) < cfg.min_visible_depth_cm and img_bgr is not None:
            sh = self._shading(img_bgr, mask, ring, cam, cfg, eq_diameter_cm)
            sh["depth_method"] = "shading-heuristic (monocular depth saw no depression)"
            sh["depth_confidence"] = "low"
            return sh
        depth = np.minimum(depth, cap)
        depth *= cfg.depth_scale
        px_area = np.nan_to_num(cam.area[iyx])
        vol = float(np.sum(depth * px_area))
        out = {
            "depth_method": method,
            "max_depth_cm": round(float(np.percentile(depth[core], 95)), 1),
            "mean_depth_cm": round(float(depth.mean()), 1),
            "volume_cm3": round(vol, 0),
            "volume_l": round(vol / 1000.0, 2),
            "depth_clipped": clipped,
            "depth_confidence": "low" if clipped else "medium",
        }
        if spread is not None:
            out["depth_uncertainty_cm"] = round(spread * cfg.depth_scale, 1)
            if spread > max(1.0, 0.5 * out["max_depth_cm"]):
                out["depth_confidence"] = "low"
        if clipped:
            out["depth_note"] = "depth capped - water reflection or deep shadow likely; measure on site"
        dmap = np.zeros(mask.shape, np.float32)
        dmap[iyx] = depth
        out["_depth_map"] = dmap
        out["depth_profile"] = self._profile(dmap, mask, cam)
        out["depth_grid"] = self._grid(dmap, mask)
        return out

    def _depth_from_Z(self, Zp, ring, inside, cam: CameraModel):
        hgt = self._height_map(Zp, cam)
        hr = hgt[ring]
        ryx = np.nonzero(ring)
        A = np.c_[cam.lat[ryx], cam.lon[ryx], np.ones(len(hr))]
        okr = np.all(np.isfinite(A), 1) & np.isfinite(hr)
        if okr.sum() < 10:
            return None
        coef, *_ = np.linalg.lstsq(A[okr], hr[okr], rcond=None)
        res = hr[okr] - A[okr] @ coef
        keep = np.abs(res) < 2 * (np.std(res) + 1e-6)
        if keep.sum() > 10:
            coef, *_ = np.linalg.lstsq(A[okr][keep], hr[okr][keep], rcond=None)
        iyx = np.nonzero(inside)
        plane_in = np.c_[cam.lat[iyx], cam.lon[iyx], np.ones(len(iyx[0]))] @ coef
        d = np.clip(plane_in - hgt[iyx], 0, None)
        return np.where(np.isfinite(d), d, 0)

    def _metric_from_disparity(self, disp, ring, inside, cam: CameraModel):
        Zr = cam.Z[ring].astype(np.float64)
        dr = disp[ring].astype(np.float64)
        ok = np.isfinite(Zr) & np.isfinite(dr) & (Zr > 0)
        Zr, dr = Zr[ok], dr[ok]
        if len(Zr) < 10:
            return None, False
        invZ = 1.0 / Zr
        spread = np.percentile(invZ, 90) / max(np.percentile(invZ, 10), 1e-9)
        if spread > 1.08:
            A = np.c_[invZ, np.ones_like(invZ)]
            (s, t), *_ = np.linalg.lstsq(A, dr, rcond=None)
            if s <= 0:
                s, t = float(np.median(dr * Zr)), 0.0
        else:
            s, t = float(np.median(dr * Zr)), 0.0
        Z = np.full(disp.shape, np.nan, np.float32)
        sel = inside | ring
        dd = disp[sel].astype(np.float64) - t
        dd = np.maximum(dd, 1e-6)
        Z[sel] = (s / dd).astype(np.float32)
        return Z, True

    @staticmethod
    def _height_map(Z: np.ndarray, cam: CameraModel) -> np.ndarray:
        P = cam.rays * Z[..., None]
        return (cam.h - P @ cam.g) * 100.0

    def _shading(self, img, mask, ring, cam, cfg, eq_d):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        r = max(2, int(0.10 * np.sqrt(mask.sum())))
        g = cv2.GaussianBlur(g, (2 * r + 1, 2 * r + 1), 0)
        ref = float(np.median(g[ring]))
        inside = mask.astype(bool)
        dark = np.clip((ref - g[inside]) / max(ref, 1.0), 0, 1)
        dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        rim = np.clip(dt[inside] / max(1.0, 0.35 * dt.max()), 0, 1)
        dark = dark * np.sqrt(rim)
        scale = min(cfg.max_depth_cm, 0.25 * (eq_d or 30.0))
        depth = dark * scale * cfg.depth_scale
        iyx = np.nonzero(inside)
        vol = float(np.sum(depth * np.nan_to_num(cam.area[iyx])))
        dmap = np.zeros(mask.shape, np.float32)
        dmap[iyx] = depth
        return {
            "depth_method": "shading-heuristic", "depth_confidence": "low",
            "max_depth_cm": round(float(np.percentile(depth, 95)), 1),
            "mean_depth_cm": round(float(depth.mean()), 1),
            "volume_cm3": round(vol, 0), "volume_l": round(vol / 1000.0, 2),
            "_depth_map": dmap, "depth_profile": self._profile(dmap, mask, cam), "depth_grid": self._grid(dmap, mask),
        }

    @staticmethod
    def _profile(dmap, mask, cam: CameraModel, n=40):
        ys, xs = np.nonzero(mask)
        pts = np.stack([xs, ys], 1).astype(np.float64)
        c = pts.mean(0)
        ev = np.linalg.eigh(np.cov((pts - c).T))[1][:, 1] if len(pts) > 2 else np.array([1.0, 0.0])
        proj = (pts - c) @ ev
        lo, hi = proj.min() * 1.25, proj.max() * 1.25
        out = []
        H, W = mask.shape
        p0 = None
        for t in np.linspace(lo, hi, n):
            x, y = c + t * ev
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < W and 0 <= yi < H):
                continue
            P = cam.P[yi, xi]
            if not np.all(np.isfinite(P)):
                continue
            if p0 is None:
                p0 = P
            out.append([round(float(np.linalg.norm(P - p0)), 1), round(-float(dmap[yi, xi]), 2)])
        return out

    @staticmethod
    def _grid(dmap, mask, n=32):
        ys, xs = np.nonzero(mask)
        y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad_y, pad_x = max(2, (y2 - y1) // 6), max(2, (x2 - x1) // 6)
        y1, x1 = max(0, y1 - pad_y), max(0, x1 - pad_x)
        y2, x2 = min(mask.shape[0], y2 + pad_y), min(mask.shape[1], x2 + pad_x)
        crop = dmap[y1:y2, x1:x2]
        small = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA)
        return [[round(-float(v), 2) for v in row] for row in small]
