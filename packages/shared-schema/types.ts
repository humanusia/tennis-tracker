/**
 * Canonical shared TypeScript schema for CourtVision Studio.
 * Mirrored identically by Pydantic v2 models in `backend/app/schemas/models.py`.
 * Designed to be consumed by both the Next.js Web Studio and future Mobile clients (Flutter/React Native).
 */

export type ShotType =
  | "serve"
  | "forehand"
  | "backhand"
  | "volley"
  | "overhead"
  | "slice"
  | "unknown";

export type SpinType = "topspin" | "flat" | "slice" | "kick" | "unknown";

export type PlayerSide = "near" | "far";

export type Handedness = "right" | "left";

export type MultiPovLayout =
  | "broadcast_3panel"
  | "pip_overlay"
  | "split_analytical"
  | "dual_tactical"
  | "vertical_reel";

export type WinnerStyle =
  | "spider_verse"
  | "neon_broadcast"
  | "esports_finisher";

export type WinnerPresentation = "replay_cut" | "seamless_fx";

export type ProjectStatus = "uploaded" | "analyzing" | "ready" | "error";

export type ExportStatus = "queued" | "rendering" | "completed" | "failed";

export interface CourtPoint2D {
  x: number;
  y: number;
}

export interface CourtCorners {
  far_left: CourtPoint2D;
  far_right: CourtPoint2D;
  near_right: CourtPoint2D;
  near_left: CourtPoint2D;
  service_far_left?: CourtPoint2D | null;
  service_far_right?: CourtPoint2D | null;
  service_near_right?: CourtPoint2D | null;
  service_near_left?: CourtPoint2D | null;
}

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface CourtCalibration {
  corners: CourtCorners;
  homography_img_to_court: number[][]; // 3x3
  homography_court_to_img: number[][]; // 3x3
  camera_position_m: [number, number, number];
  camera_intrinsics: CameraIntrinsics;
  rvec: [number, number, number];
  tvec: [number, number, number];
  reprojection_error_px: number;
  source: "auto" | "manual" | "preset";
  confidence: number;
}

export interface BallPoint {
  frame_idx: number;
  timestamp_s: number;
  u: number;
  v: number;
  x_m: number;
  y_m: number;
  z_m: number;
  speed_kmh: number;
  confidence: number;
  is_interpolated: boolean;
  is_manual_pin: boolean;
}

export interface PlayerTrackFrame {
  frame_idx: number;
  timestamp_s: number;
  side: PlayerSide;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] in pixels
  foot_x_m: number;
  foot_y_m: number;
  pose_keypoints?: Record<string, [number, number, number]> | null;
}

export interface ShotEvent {
  id: string;
  index: number;
  hit_frame: number;
  hit_time_s: number;
  bounce_frame?: number | null;
  bounce_time_s?: number | null;
  end_frame: number;
  end_time_s: number;
  player: PlayerSide;
  shot_type: ShotType;
  spin: SpinType;
  /** Launch speed right after contact (km/h). */
  speed_kmh: number;
  /** Chord distance / flight time to bounce or arc end (km/h). */
  avg_speed_kmh?: number | null;
  spin_confidence?: number | null;
  shot_confidence?: number | null;
  peak_height_m: number;
  net_clearance_m?: number | null;
  hit_pos_m: [number, number, number];
  bounce_pos_m?: [number, number] | null;
  in_bounds?: boolean | null;
  confidence: number;
  is_manual_override: boolean;
  is_winner: boolean;
  trajectory_3d: BallPoint[];
}

export interface RallySegment {
  id: string;
  index: number;
  start_time_s: number;
  end_time_s: number;
  shot_count: number;
  max_speed_kmh: number;
}

export interface ShotTypeBreakdown {
  shot_type: ShotType;
  count: number;
  avg_speed_kmh: number;
  max_speed_kmh: number;
}

export interface PlayerStatsSummary {
  side: PlayerSide;
  shot_count: number;
  avg_speed_kmh: number;
  max_speed_kmh: number;
  in_count: number;
  out_count: number;
}

export interface MatchStats {
  total_shots: number;
  total_rallies: number;
  active_play_s: number;
  total_duration_s: number;
  max_speed_kmh: number;
  avg_speed_kmh: number;
  in_count: number;
  out_count: number;
  shot_breakdown: ShotTypeBreakdown[];
  near_player: PlayerStatsSummary;
  far_player: PlayerStatsSummary;
}

export interface OverlayOptions {
  show_top_view: boolean;
  show_side_view: boolean;
  show_ar_court: boolean;
  show_ball_trail: boolean;
  trail_color_mode?: "yellow" | "shot_type";
  trail_length_frames: number;
  show_speed_kmh: boolean;
  show_shot_type: boolean;
  show_net_clearance: boolean;
  show_bounce_markers: boolean;
  show_player_boxes: boolean;
  show_scoreboard: boolean;
}

export interface ExportConfig {
  layout: MultiPovLayout;
  start_time_s?: number | null;
  end_time_s?: number | null;
  auto_trim_rallies: boolean;
  playback_speed: number;
  resolution: "720p" | "1080p";
  enable_winner_mode?: boolean;
  winner_style?: WinnerStyle;
  winner_presentation?: WinnerPresentation;
  overlays: OverlayOptions;
}

export interface Project {
  id: string;
  title: string;
  status: ProjectStatus;
  analysis_progress?: number;
  analysis_stage?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  duration_s: number;
  near_handedness: Handedness;
  far_handedness: Handedness;
  is_demo: boolean;
  video_url: string;
  thumbnail_url: string;
  stats_summary?: MatchStats | null;
}

export interface ManualBallPin {
  frame_idx: number;
  u: number;
  v: number;
}

export interface ProjectAnalysis {
  project_id: string;
  calibration: CourtCalibration;
  ball_track: BallPoint[];
  player_tracks: PlayerTrackFrame[];
  shots: ShotEvent[];
  rallies: RallySegment[];
  stats: MatchStats;
  manual_pins: ManualBallPin[];
  tracker_engine?: string | null;
  analyzed_at: string;
}

export interface ProjectDetailResponse {
  project: Project;
  analysis?: ProjectAnalysis | null;
}

export interface ExportJob {
  id: string;
  project_id: string;
  status: ExportStatus;
  progress: number;
  config: ExportConfig;
  output_filename?: string | null;
  download_url?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}
