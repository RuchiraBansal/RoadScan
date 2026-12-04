from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

class RoadSegmenter:
    def __init__(self, backend: str = "auto", weights: str | None = None, device: str = "cpu", road_class: int = 1):
        self.backend = backend
        self.device = device
        self.road_class = road_class
        self.model = None
        if backend in ("auto", "deeplab") and weights and Path(weights).exists():
            try:
                import torch
                from torchvision.models.segmentation import deeplabv3_resnet101
                m = deeplabv3_resnet101(weights=None, weights_backbone=None, num_classes=2, aux_loss=None)
                sd = torch.load(weights, map_location="cpu", weights_only=True)
                sd = sd.get("model", sd) if isinstance(sd, dict) else sd
                m.load_state_dict(sd, strict=False)
                self.model = m.eval().to(device)
                self.backend = "deeplab"
            except Exception as e:
                log.warning("DeepLabV3 road model could not be loaded (%s); using heuristic", e)
        if self.backend == "deeplab" and self.model is None:
            self.backend = "heuristic"

    def resolve(self, camera_mode: str) -> str:
        if self.backend == "auto":
            return "heuristic" if camera_mode == "perspective" else "none"
        return self.backend

    def __call__(self, img: np.ndarray, camera_mode: str = "perspective") -> np.ndarray:
        b = self.resolve(camera_mode)
        H, W = img.shape[:2]
        if b == "none":
            return np.full((H, W), 255, np.uint8)
        if b == "deeplab" and self.model is not None:
            return self._deeplab(img)
        return heuristic_road_mask(img)

    def _deeplab(self, img):
        import torch
        H, W = img.shape[:2]
        sc = 520 / max(H, W)
        x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (int(W * sc), int(H * sc))).astype(np.float32) / 255
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        t = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(t)["out"].argmax(1)[0].cpu().numpy().astype(np.uint8)
        m = (out == self.road_class).astype(np.uint8) * 255
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

def heuristic_road_mask(img: np.ndarray, horizon_ratio: float = 0.35, tol: float = 3.0) -> np.ndarray:
    H, W = img.shape[:2]
    sc = 320 / W
    small = cv2.resize(img, (320, max(8, int(H * sc))), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    sy1, sy2 = int(h * 0.72), int(h * 0.9)
    sx1, sx2 = int(w * 0.3), int(w * 0.7)
    seed = lab[sy1:sy2, sx1:sx2].reshape(-1, 3)
    med = np.median(seed, 0)
    mad = np.median(np.abs(seed - med), 0) * 1.4826 + np.array([4.0, 2.5, 2.5])
    dist = np.sqrt((((lab - med) / mad) ** 2).sum(2))
    m = (dist < tol).astype(np.uint8)
    m[: int(h * horizon_ratio)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab_cc = cv2.connectedComponents(m)
    keep = set(np.unique(lab_cc[sy1:sy2, sx1:sx2])) - {0}
    m = np.isin(lab_cc, list(keep)).astype(np.uint8) if keep else m
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    for c in cnts:
        if cv2.contourArea(c) > 0.01 * h * w:
            cv2.drawContours(filled, [cv2.convexHull(c)], -1, 1, -1)
    if filled.sum() < 0.05 * h * w:
        filled[:] = 0
        pts = np.array([[0, h], [w, h], [int(w * 0.62), int(h * 0.45)], [int(w * 0.38), int(h * 0.45)]])
        cv2.fillPoly(filled, [pts], 1)
    return cv2.resize(filled * 255, (W, H), interpolation=cv2.INTER_NEAREST)
