from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT

log = logging.getLogger(__name__)
ASSET_BASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"

def ensure_weight(name: str) -> Path:
    p = ROOT / "weights" / name
    if not p.exists():
        import urllib.request
        p.parent.mkdir(exist_ok=True)
        log.info("downloading %s (first run only)", name)
        tmp = p.with_suffix(p.suffix + ".part")
        urllib.request.urlretrieve(ASSET_BASE + name, tmp)
        tmp.rename(p)
    return p

_TOK = None

def tokenize(texts: list[str]):
    global _TOK
    if _TOK is None:
        from open_clip.tokenizer import SimpleTokenizer
        _TOK = SimpleTokenizer()
    return _TOK(texts)

class TextEncoder:
    def __init__(self, name: str = "mobileclip2_b.ts", device: str = "cpu"):
        import torch
        self.device = device
        self.model = torch.jit.load(str(ensure_weight(name)), map_location=device).float().eval()

    def __call__(self, texts: list[str]):
        import torch
        with torch.no_grad():
            return self.model(tokenize(texts).to(self.device)).float()

class ClipScorer:
    def __init__(self, name: str = "clip_b32_datacomp.ts", device: str = "cpu"):
        import torch
        self.device = device
        self.model = torch.jit.load(str(ensure_weight(name)), map_location=device).float().eval()
        self._cache: dict[str, "torch.Tensor"] = {}
        self._lock = threading.Lock()

    def text(self, prompts: list[str]):
        import torch
        missing = [p for p in prompts if p not in self._cache]
        if missing:
            with torch.no_grad():
                e = self.model(tokenize(missing).to(self.device)).float()
            e = e / e.norm(dim=-1, keepdim=True)
            for p, v in zip(missing, e):
                self._cache[p] = v
        return torch.stack([self._cache[p] for p in prompts])

    def image(self, crops_bgr: list[np.ndarray]):
        import torch
        arr = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
               for c in crops_bgr]
        x = torch.from_numpy(np.stack(arr).transpose(0, 3, 1, 2)).to(self.device)
        with self._lock, torch.no_grad():
            f = self.model.encode_image(x).float()
        return f / f.norm(dim=-1, keepdim=True)

    def probs(self, crop_bgr: np.ndarray, groups: dict[str, list[str]], temperature: float = 100.0) -> dict[str, float]:
        import torch
        names = list(groups)
        embs = []
        for n in names:
            e = self.text(groups[n]).mean(0)
            embs.append(e / e.norm())
        T = torch.stack(embs)
        f = self.image([crop_bgr])
        p = (temperature * f @ T.T).softmax(-1)[0].tolist()
        return dict(zip(names, p))
