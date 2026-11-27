"""TOML configuration. Unknown keys are errors so typos never go unnoticed."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class CameraCfg:
    index: int = 0
    device: str = ""  # a stable path like /dev/v4l/by-id/usb-...-video-index0; overrides `index`, survives re-plugging
    width: int = 1280
    height: int = 720
    fps: int = 30
    # Sharper moving faces: automatic exposure on the laptop webcam is about 35 ms (nearly a whole 30 fps frame), which
    # smears a small face when you move; a 4 px smear drops a 30 px face from ~85% recognised to ~5% (measured).
    exposure_ms: float = 0.0   # 0 = leave the camera on automatic; try 8 for a 3-4x shorter exposure (image gets darker)
    gain: int = 0              # 0 = leave alone; the camera's own gain goes up to 8 (helps a short exposure)
    digital_gain: float = 1.0  # software brightening after capture (e.g. 1.6 with exposure_ms = 8, gain = 8)

    def __post_init__(self) -> None:
        if self.exposure_ms < 0 or self.gain < 0 or self.digital_gain < 1.0:
            raise ValueError("camera.exposure_ms and camera.gain must be >= 0 and camera.digital_gain >= 1.0")


@dataclass(frozen=True)
class ModelCfg:
    package: str = "cheetah_l"
    providers: list[str] = field(default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    person: dict = field(default_factory=dict)  # forwarded to insightface PersonConfig
    blur_references: bool = True  # also match against motion-blurred copies of each photo (identity.BLUR_LENGTHS)


@dataclass(frozen=True)
class LivenessCfg:
    enabled: bool = True
    threshold: float = 0.8
    min_face_px: int = 60  # smaller faces get no verdict (neither live nor spoof): the model cannot judge them


@dataclass(frozen=True)
class TrackerCfg:
    iou_min: float = 0.3
    max_age_s: float = 5.0  # a person the detector loses for up to this long keeps their identity when it finds them again
    min_face_votes: int = 2
    min_body_votes: int = 3
    # A new track with no face yet may be named from the outfit learned from your live face earlier THIS run (forgotten
    # at exit). Stricter than min_body_votes: about 0.4 s of agreement at 20 fps. 0 = never name anyone by body alone.
    min_body_only_votes: int = 8
    # How alike a body must be to the outfit learned this run to vote for that person. Measured 2026-11-25: walking in,
    # the user's own outfit scored about 0.65-0.75 (the matcher's general body line, 0.85, almost never passed).
    outfit_similarity: float = 0.70
    present_timeout_s: float = 30.0  # not seen this long = left (arrival/departure and "who's here")
    unknown_after_s: float = 3.0     # a person still unnamed after this long is logged once as "unknown", with the reason


@dataclass(frozen=True)
class NotifyCfg:
    server: str = "https://ntfy.sh"
    topic: str = ""
    cooldown_s: float = 300.0
    snapshot_push: bool = False
    retention_days: float = 7.0  # sessions, event lines, traces and snapshots older than this are deleted at startup
    #                              unless their session is marked Keep in the dashboard; 0 = keep everything
    aliases: dict = field(default_factory=dict)  # real name -> nickname used in pushes


@dataclass(frozen=True)
class EnrollCfg:
    # Thresholds are first guesses, not tuned on real faces: watch the on-screen readout and adjust.
    per_pose: int = 3
    step_timeout_s: float = 40.0
    min_face_px: int = 90          # shorter side of the face box
    min_det_score: float = 0.8
    min_sharpness: float = 40.0    # variance of the Laplacian on a 112x112 grey face crop
    min_interval_s: float = 0.8
    dup_similarity: float = 0.97   # embeddings this similar to an earlier photo = near-duplicate
    yaw_front: float = 0.12        # |nose offset / eye distance| for "looking straight"
    yaw_turn: float = 0.22         # nose offset needed for a left/right 3/4 turn
    yaw_turn_max: float = 0.60     # beyond this the landmarks (and recognition) get unreliable
    pitch_delta: float = 0.10      # change in nose position between eyes and mouth for up/down

    def __post_init__(self) -> None:
        if self.per_pose < 1:
            raise ValueError("enroll.per_pose must be at least 1")


@dataclass(frozen=True)
class ZoomCfg:
    """Second look: when the first pass cannot confirm a face, crop and zoom at full resolution and try again."""
    enabled: bool = True
    interval_s: float = 0.5    # per person; doubles/triples after misses so a person facing away is not retried every frame
    max_per_frame: int = 1     # each second look costs about 30-35 ms (a crop is no cheaper than a full frame)
    near_miss: float = 0.30    # an unmatched face at least this similar to an enrolled person gets a second look
    max_face_px: int = 112     # faces already this big have nothing more to gain from zooming
    body_top: float = 0.40     # body-only: look at the top 40% of the body box for the face
    min_crop_px: int = 48      # do not bother with crops smaller than this


@dataclass(frozen=True)
class DisplayCfg:
    enabled: bool = True
    max_width: int = 1280
    far_face_px: int = 60  # measured on a 720p webcam: faces narrower than this were never recognised (0 of 462 frames)


@dataclass(frozen=True)
class Config:
    people_dir: Path = Path("people")
    events_dir: Path = Path("events")
    camera: CameraCfg = CameraCfg()
    model: ModelCfg = ModelCfg()
    liveness: LivenessCfg = LivenessCfg()
    tracker: TrackerCfg = TrackerCfg()
    notify: NotifyCfg = NotifyCfg()
    display: DisplayCfg = DisplayCfg()
    enroll: EnrollCfg = EnrollCfg()
    zoom: ZoomCfg = ZoomCfg()


_SECTION_CLASSES = {"camera": CameraCfg, "model": ModelCfg, "liveness": LivenessCfg,
                    "tracker": TrackerCfg, "notify": NotifyCfg, "display": DisplayCfg,
                    "enroll": EnrollCfg, "zoom": ZoomCfg}


def load_config(path: str | Path | None = None) -> Config:
    """Load `path` (or defaults when None/missing-by-choice). Relative dirs resolve beside the file."""
    raw: dict = {}
    base = Path.cwd()
    if path is not None:
        p = Path(path)
        try:
            with p.open("rb") as handle:
                raw = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"cannot read config {p}: {exc}") from exc
        base = p.resolve().parent
    unknown = set(raw) - set(_SECTION_CLASSES) - {"people_dir", "events_dir"}
    if unknown:
        raise ConfigError(f"unknown config keys: {sorted(unknown)}")
    kwargs: dict = {}
    for name, cls in _SECTION_CLASSES.items():
        table = raw.get(name, {})
        try:
            kwargs[name] = cls(**table)
        except TypeError as exc:
            raise ConfigError(f"[{name}]: {exc}") from exc
    for key, default in (("people_dir", "people"), ("events_dir", "events")):
        directory = Path(raw.get(key, default)).expanduser()
        kwargs[key] = directory if directory.is_absolute() else base / directory
    return Config(**kwargs)
