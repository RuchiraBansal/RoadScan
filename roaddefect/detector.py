from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

def select_device(pref: str = "auto") -> str:
    if pref and pref != "auto":
        return pref
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"

@dataclass
class Instance:
    mask: np.ndarray
    conf: float
    box: tuple
    label: str

def make_tiles(H: int, W: int, tile: int, overlap: float):
    step = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, max(1, H - tile) + 1, step))
    xs = list(range(0, max(1, W - tile) + 1, step))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    return [(x, y, min(W, x + tile), min(H, y + tile)) for y in ys for x in xs]

def _box(mask):
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

class SegDetector:

    def __init__(self, weights: str, label: str, device: str = "cpu", conf: float = 0.25, iou: float = 0.5,
                 imgsz: int = 640, tile_size: int = 640, tile_overlap: float = 0.2, merge: str = "union", tta: bool = False):
        from ultralytics import YOLO
        paths = [w.strip() for w in str(weights).split(",") if w.strip()]
        missing = [p for p in paths if not Path(p).exists()]
        if missing or not paths:
            raise FileNotFoundError(f"model weights not found: {missing or weights}")
        self.models = [YOLO(p, task="segment") for p in paths]
        self.label, self.device, self.conf, self.iou = label, device, conf, iou
        self.imgsz, self.tile, self.overlap, self.merge, self.tta = imgsz, tile_size, tile_overlap, merge, tta
        self.weights = weights
        self._lock = threading.Lock()

    def _run(self, model, images: list[np.ndarray], imgsz: int, conf: float):
        with self._lock:
            return model.predict(images, imgsz=imgsz, conf=conf, iou=self.iou, device=self.device,
                                 retina_masks=True, verbose=False)

    def _single_pass(self, model, img, road_mask, flip: bool, scale: float, conf: float):
        H, W = img.shape[:2]
        src = img[:, ::-1].copy() if flip else img
        raw: list[tuple[np.ndarray, float]] = []
        if max(H, W) <= self.tile * 1.25:
            sz = int(min(self.imgsz * scale, max(320, int(np.ceil(max(H, W) * scale / 32) * 32))))
            sz = int(np.ceil(sz / 32) * 32)
            for r in self._run(model, [src], sz, conf):
                raw += self._collect(r, 0, 0, H, W)
        else:
            tiles = make_tiles(H, W, self.tile, self.overlap)
            if road_mask is not None:
                rm = road_mask[:, ::-1] if flip else road_mask
                tiles = [t for t in tiles if (rm[t[1]:t[3], t[0]:t[2]] > 0).mean() > 0.03]
            for i in range(0, len(tiles), 8):
                batch = tiles[i:i + 8]
                res = self._run(model, [src[y1:y2, x1:x2] for x1, y1, x2, y2 in batch], self.tile, conf)
                for (x1, y1, x2, y2), r in zip(batch, res):
                    raw += self._collect(r, x1, y1, H, W)
        if flip:
            raw = [(m[:, ::-1].copy(), c) for m, c in raw]
        return raw

    def predict(self, img: np.ndarray, road_mask: np.ndarray | None = None, min_road_frac: float = 0.4) -> list[Instance]:
        H, W = img.shape[:2]
        augs = [(False, 1.0)]
        if self.tta:
            augs.append((True, 1.0))
            if max(H, W) <= self.tile * 1.25:
                augs.append((False, 1.3))
        n_pass = len(augs) * len(self.models)
        pass_conf = self.conf if n_pass == 1 else max(0.05, self.conf * 0.6)
        passes = [self._single_pass(m, img, road_mask, f, sc, pass_conf) for m in self.models for f, sc in augs]
        if road_mask is not None:
            road = cv2.dilate((road_mask > 0).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            passes = [[(m & road, c) for m, c in raw if m.sum() and (m & road).sum() / m.sum() >= min_road_frac] for raw in passes]
        if not any(passes):
            return []
        if n_pass == 1:
            raw = passes[0]
            return self._merge_union(raw, H, W) if self.merge == "union" else self._merge_instances(raw)
        return self._fuse_union(passes, H, W) if self.merge == "union" else self._fuse_instances(passes)

    def _collect(self, r, ox, oy, H, W):
        out = []
        if r.masks is None or len(r.masks) == 0:
            return out
        md = r.masks.data.cpu().numpy() > 0.5
        confs = r.boxes.conf.cpu().numpy()
        th, tw = md.shape[1:]
        for m, c in zip(md, confs):
            if m.sum() < 12:
                continue
            full = np.zeros((H, W), bool)
            full[oy:oy + th, ox:ox + tw] = m[: H - oy, : W - ox]
            out.append((full, float(c)))
        return out

    def _merge_union(self, raw, H, W, gap: int = 3, min_px: int = 30):
        conf_map = np.zeros((H, W), np.float32)
        for m, c in raw:
            np.maximum(conf_map, np.where(m, c, 0), out=conf_map)
        return self._components(conf_map, conf_map > 0, gap, min_px)

    def _components(self, conf_map, keep, gap=3, min_px=30):
        u = keep.astype(np.uint8)
        joined = cv2.dilate(u, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1)))
        n, lab = cv2.connectedComponents(joined, connectivity=8)
        out = []
        for i in range(1, n):
            m = (lab == i) & (u > 0)
            if m.sum() < min_px:
                continue
            out.append(Instance(m, float(conf_map[m].max()), _box(m), self.label))
        return out

    def _merge_instances(self, raw):
        raw = sorted(raw, key=lambda x: -x[1])
        merged: list[list] = []
        for m, c in raw:
            for g in merged:
                inter = (g[0] & m).sum()
                if inter and (inter / min(g[0].sum(), m.sum()) > 0.6 or inter / (g[0] | m).sum() > 0.3):
                    g[0] |= m
                    g[1] = max(g[1], c)
                    break
            else:
                merged.append([m.copy(), c])
        return [Instance(m, c, _box(m), self.label) for m, c in merged]

    def _fuse_union(self, passes, H, W):
        acc = np.zeros((H, W), np.float32)
        for raw in passes:
            cm = np.zeros((H, W), np.float32)
            for m, c in raw:
                np.maximum(cm, np.where(m, c, 0), out=cm)
            acc += cm
        acc /= len(passes)
        return [i for i in self._components(acc, acc >= self.conf * 0.75) if i.conf >= self.conf]

    def _fuse_instances(self, passes):
        items = [(i.mask, i.conf, k) for k, raw in enumerate(passes) for i in self._merge_instances(raw)]
        items.sort(key=lambda x: -x[1])
        clusters: list[dict] = []
        for m, c, k in items:
            for cl in clusters:
                inter = (cl["union"] & m).sum()
                if inter and inter / (cl["union"] | m).sum() > 0.4:
                    cl["members"].append((m, c, k))
                    cl["union"] |= m
                    break
            else:
                clusters.append({"union": m.copy(), "members": [(m, c, k)]})
        out = []
        n = len(passes)
        for cl in clusters:
            best = {}
            for m, c, k in cl["members"]:
                if c > best.get(k, (None, -1))[1]:
                    best[k] = (m, c)
            score = sum(c for _, c in best.values()) / n
            if score < self.conf * 0.75:
                continue
            votes = sum(m.astype(np.uint8) for m, _ in best.values())
            mask = votes >= max(1, int(np.ceil(len(best) / 2)))
            if mask.sum() < 30:
                continue
            top = float(max(c for _, c in best.values()))
            if top >= self.conf:
                out.append(Instance(mask, top, _box(mask), self.label))
        return out
