from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

@dataclass
class CameraConfig:
    mode: str = "topdown"
    cm_per_px: float | None = None
    height_m: float = 1.2
    pitch_deg: float = 90.0
    hfov_deg: float = 60.0
    max_range_m: float = 25.0

CAMERA_PRESETS: dict[str, dict] = {
    "closeup_0.5m": dict(mode="topdown", height_m=0.5, pitch_deg=90.0, hfov_deg=60.0),
    "topdown_1.2m": dict(mode="topdown", height_m=1.2, pitch_deg=90.0, hfov_deg=60.0),
    "handheld_phone": dict(mode="perspective", height_m=1.5, pitch_deg=50.0, hfov_deg=65.0),
    "dashcam": dict(mode="perspective", height_m=1.3, pitch_deg=12.0, hfov_deg=90.0),
    "drone_5m": dict(mode="topdown", height_m=5.0, pitch_deg=90.0, hfov_deg=78.0),
}

@dataclass
class ModelConfig:
    crack_weights: str = str(ROOT / "weights" / "crack_seg.pt")
    pothole_weights: str = str(ROOT / "weights" / "pothole_seg.pt")
    road_weights: str = str(ROOT / "weights" / "road_deeplabv3.pth")
    device: str = "auto"
    crack_conf: float = 0.25
    pothole_conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    tile_size: int = 640
    tile_overlap: float = 0.2
    road_mask: str = "auto"
    depth_backend: str = "auto"
    verify_defects: bool = True
    accuracy: str = "high"

@dataclass
class CrackConfig:
    min_length_cm: float = 5.0
    gap_close_px: int = 3
    severity_mm: tuple = (6.0, 19.0)
    joint_min_width_cm: float = 1.5
    joint_max_width_cm: float = 4.0
    joint_min_straightness: float = 0.97
    joint_max_width_cv: float = 0.25
    joint_min_length_cm: float = 80.0
    longitudinal_max_deg: float = 25.0
    transverse_min_deg: float = 65.0
    alligator_min_holes: int = 2
    alligator_min_junctions: int = 4

@dataclass
class PotholeConfig:
    min_area_cm2: float = 50.0
    max_depth_cm: float = 30.0
    ring_ratio: float = 0.35
    min_visible_depth_cm: float = 0.5
    depth_scale: float = 1.0
    asphalt_density_kg_m3: float = 2350.0
    compaction_factor: float = 1.25

@dataclass
class VideoConfig:
    frame_stride: int = 2
    confirm_seconds: float = 1.0
    max_missed: int = 3
    pothole_every: int = 1
    max_frames: int = 0
    tta: str = "auto"
    write_video: bool = True

@dataclass
class AssetConfig:
    model: str = "auto"
    imgsz: int = 1280
    verify: bool = True
    classes: tuple = ("signboard", "traffic_light", "streetlight", "guardrail", "crosswalk", "manhole", "speed_bump")
    every_n_frames: int = 0

@dataclass
class SceneConfig:
    enabled: bool = True
    dehaze: str = "auto"
    clip_weather: bool = True

@dataclass
class Settings:
    models: ModelConfig = field(default_factory=ModelConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    crack: CrackConfig = field(default_factory=CrackConfig)
    pothole: PotholeConfig = field(default_factory=PotholeConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    assets: AssetConfig = field(default_factory=AssetConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    data_dir: str = str(ROOT / "runtime")
    max_image_mb: int = 25
    max_video_mb: int = 500

    def to_dict(self):
        return asdict(self)

def _merge(dc, values: dict):
    for f in fields(dc):
        if f.name in values:
            cur = getattr(dc, f.name)
            v = values[f.name]
            if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
                _merge(cur, v)
            else:
                setattr(dc, f.name, tuple(v) if isinstance(cur, tuple) else v)
    return dc

def camera_from(preset: str | None = None, **overrides) -> CameraConfig:
    cam = CameraConfig()
    if preset and preset in CAMERA_PRESETS:
        _merge(cam, CAMERA_PRESETS[preset])
    clean = {k: v for k, v in overrides.items() if v is not None and v != ""}
    if clean.get("cm_per_px"):
        clean["mode"] = "scale"
    _merge(cam, clean)
    return cam

def load_settings(path: str | os.PathLike | None = None) -> Settings:
    s = Settings()
    path = Path(path or os.environ.get("ROADDEFECT_CONFIG", ROOT / "config.yaml"))
    if path.exists():
        _merge(s, yaml.safe_load(path.read_text()) or {})
    if os.environ.get("ROADDEFECT_DEVICE"):
        s.models.device = os.environ["ROADDEFECT_DEVICE"]
    if os.environ.get("ROADDEFECT_DATA"):
        s.data_dir = os.environ["ROADDEFECT_DATA"]
    for attr in ("crack_weights", "pothole_weights", "road_weights"):
        v = getattr(s.models, attr)
        if v:
            parts = [p.strip() for p in str(v).split(",") if p.strip()]
            setattr(s.models, attr, ",".join(p if Path(p).is_absolute() else str(ROOT / p) for p in parts))
    if not Path(s.data_dir).is_absolute():
        s.data_dir = str(ROOT / s.data_dir)
    Path(s.data_dir).mkdir(parents=True, exist_ok=True)
    return s
