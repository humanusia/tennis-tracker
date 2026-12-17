from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

ShotType = Literal[
    "serve",
    "forehand",
    "backhand",
    "volley",
    "overhead",
    "slice",
    "unknown",
]
SpinType = Literal["topspin", "flat", "slice", "kick", "unknown"]
PlayerSide = Literal["near", "far"]
Handedness = Literal["right", "left"]
MultiPovLayout = Literal[
    "broadcast_3panel",
    "pip_overlay",
    "split_analytical",
    "dual_tactical",
    "vertical_reel",
]
WinnerStyle = Literal["spider_verse", "neon_broadcast", "esports_finisher"]
WinnerPresentation = Literal["replay_cut", "seamless_fx"]
ProjectStatus = Literal["uploaded", "analyzing", "ready", "error"]
ExportStatus = Literal["queued", "rendering", "completed", "failed"]


class CourtPoint2D(BaseModel):
    x: float
    y: float


class CourtCorners(BaseModel):
    far_left: CourtPoint2D
    far_right: CourtPoint2D
    near_right: CourtPoint2D
    near_left: CourtPoint2D
    service_far_left: Optional[CourtPoint2D] = None
    service_far_right: Optional[CourtPoint2D] = None
    service_near_right: Optional[CourtPoint2D] = None
    service_near_left: Optional[CourtPoint2D] = None


class CameraIntrinsics(BaseModel):
    fx: float
    fy: float
    cx: float
    cy: float


class CourtCalibration(BaseModel):
    corners: CourtCorners
    homography_img_to_court: list[list[float]]
    homography_court_to_img: list[list[float]]
    camera_position_m: tuple[float, float, float]
    camera_intrinsics: CameraIntrinsics
    rvec: tuple[float, float, float]
    tvec: tuple[float, float, float]
    reprojection_error_px: float
    source: Literal["auto", "manual", "preset"] = "auto"
    confidence: float = 0.85


class BallPoint(BaseModel):
    frame_idx: int
    timestamp_s: float
    u: float
    v: float
    raw_u: Optional[float] = None
    raw_v: Optional[float] = None
    x_m: float
    y_m: float
    z_m: float
    speed_kmh: float
    confidence: float
    is_interpolated: bool = False
    is_manual_pin: bool = False


class PlayerTrackFrame(BaseModel):
    frame_idx: int
    timestamp_s: float
    side: PlayerSide
    bbox: tuple[float, float, float, float]
    foot_x_m: float
    foot_y_m: float
    pose_keypoints: Optional[dict[str, tuple[float, float, float]]] = None


class ShotEvent(BaseModel):
    id: str
    index: int
    hit_frame: int
    hit_time_s: float
    bounce_frame: Optional[int] = None
    bounce_time_s: Optional[float] = None
    end_frame: int
    end_time_s: float
    player: PlayerSide
    shot_type: ShotType
    spin: SpinType = "unknown"
    speed_kmh: float
    peak_height_m: float
    net_clearance_m: Optional[float] = None
    hit_pos_m: tuple[float, float, float]
    bounce_pos_m: Optional[tuple[float, float]] = None
    in_bounds: Optional[bool] = None
    confidence: float = 0.8
    is_manual_override: bool = False
    is_winner: bool = False
    trajectory_3d: list[BallPoint] = Field(default_factory=list)


class RallySegment(BaseModel):
    id: str
    index: int
    start_time_s: float
    end_time_s: float
    shot_count: int
    max_speed_kmh: float


class ShotTypeBreakdown(BaseModel):
    shot_type: ShotType
    count: int
    avg_speed_kmh: float
    max_speed_kmh: float


class PlayerStatsSummary(BaseModel):
    side: PlayerSide
    shot_count: int
    avg_speed_kmh: float
    max_speed_kmh: float
    in_count: int
    out_count: int


class MatchStats(BaseModel):
    total_shots: int
    total_rallies: int
    active_play_s: float
    total_duration_s: float
    max_speed_kmh: float
    avg_speed_kmh: float
    in_count: int
    out_count: int
    shot_breakdown: list[ShotTypeBreakdown] = Field(default_factory=list)
    near_player: PlayerStatsSummary
    far_player: PlayerStatsSummary


class OverlayOptions(BaseModel):
    show_top_view: bool = True
    show_side_view: bool = True
    show_ar_court: bool = True
    show_ball_trail: bool = True
    trail_color_mode: Literal["yellow", "shot_type"] = "yellow"
    trail_length_frames: int = 16
    show_speed_kmh: bool = True
    show_shot_type: bool = True
    show_net_clearance: bool = True
    show_bounce_markers: bool = True
    show_player_boxes: bool = False
    show_scoreboard: bool = True


class ExportConfig(BaseModel):
    layout: MultiPovLayout = "broadcast_3panel"
    start_time_s: Optional[float] = None
    end_time_s: Optional[float] = None
    auto_trim_rallies: bool = False
    playback_speed: float = Field(default=1.0, ge=0.25, le=2.0)
    resolution: Literal["720p", "1080p"] = "720p"
    enable_winner_mode: bool = True
    winner_style: WinnerStyle = "spider_verse"
    winner_presentation: WinnerPresentation = "replay_cut"
    overlays: OverlayOptions = Field(default_factory=OverlayOptions)


class Project(BaseModel):
    id: str
    title: str
    status: ProjectStatus
    analysis_progress: int = 0
    analysis_stage: Optional[str] = None
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration_s: float
    near_handedness: Handedness = "right"
    far_handedness: Handedness = "right"
    is_demo: bool = False
    video_url: str
    thumbnail_url: str
    stats_summary: Optional[MatchStats] = None


class ManualBallPin(BaseModel):
    frame_idx: int
    u: float
    v: float


class ProjectAnalysis(BaseModel):
    project_id: str
    calibration: CourtCalibration
    ball_track: list[BallPoint] = Field(default_factory=list)
    player_tracks: list[PlayerTrackFrame] = Field(default_factory=list)
    shots: list[ShotEvent] = Field(default_factory=list)
    rallies: list[RallySegment] = Field(default_factory=list)
    stats: MatchStats
    manual_pins: list[ManualBallPin] = Field(default_factory=list)
    tracker_engine: Optional[str] = None
    analyzed_at: str


class ProjectDetailResponse(BaseModel):
    project: Project
    analysis: Optional[ProjectAnalysis] = None


class ExportJob(BaseModel):
    id: str
    project_id: str
    status: ExportStatus
    progress: int = 0
    config: ExportConfig
    output_filename: Optional[str] = None
    download_url: Optional[str] = None
    error_message: Optional[str] = None
    created_at: str
    updated_at: str


# Request Payloads
class DemoCreateRequest(BaseModel):
    title: str = "Demo Match — 2 Rallies (3D Calibrated)"
    auto_analyze: bool = True
    near_handedness: Handedness = "right"
    far_handedness: Handedness = "right"


class AutoCalibrateRequest(BaseModel):
    frame_idx: int = 0


class CalibrationUpdateRequest(BaseModel):
    corners: CourtCorners
    recompute_physics: bool = True


class ShotUpdateRequest(BaseModel):
    shot_type: Optional[ShotType] = None
    speed_kmh: Optional[float] = Field(default=None, ge=10.0, le=280.0)
    player: Optional[PlayerSide] = None
    spin: Optional[SpinType] = None
    in_bounds: Optional[bool] = None
    is_winner: Optional[bool] = None
    bounce_pos_m: Optional[tuple[float, float]] = None


class ShotCreateRequest(BaseModel):
    hit_frame: int
    end_frame: int
    bounce_frame: Optional[int] = None
    player: PlayerSide = "near"
    shot_type: ShotType = "forehand"
    spin: SpinType = "topspin"
    speed_kmh: float = Field(default=110.0, ge=10.0, le=280.0)
    in_bounds: Optional[bool] = True
    is_winner: bool = False
    bounce_pos_m: Optional[tuple[float, float]] = None


class BallPinRequest(BaseModel):
    frame_idx: int
    u: float
    v: float
    recompute_physics: bool = True


class ExportRequest(BaseModel):
    config: ExportConfig = Field(default_factory=ExportConfig)
