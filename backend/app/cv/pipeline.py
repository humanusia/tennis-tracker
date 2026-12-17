from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import cv2

from app.cv.ball_tracker import (
    RawBallObservation,
    track_ball_and_players_auto,
)
from app.cv.court_geometry import (
    auto_detect_court_corners,
    compute_calibration_from_corners,
)
from app.cv.physics_3d import solve_3d_trajectories
from app.cv.rally_segmenter import compute_match_stats, segment_rallies, tag_winner_shots
from app.cv.shot_classifier import classify_shots, track_players
from app.schemas.models import (
    CourtCalibration,
    CourtCorners,
    Handedness,
    ManualBallPin,
    ProjectAnalysis,
)


def extract_video_metadata(video_path: str | Path, thumbnail_out: Optional[str | Path] = None) -> tuple[float, int, int, int, float]:
    """Read (fps, width, height, frame_count, duration_s) and optionally write frame-0 JPEG."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    ok, frame = cap.read()
    if ok and thumbnail_out is not None:
        thumb_path = Path(thumbnail_out)
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(thumb_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])

    if frame_count <= 0:
        count = 1 if ok else 0
        while True:
            r, _ = cap.read()
            if not r:
                break
            count += 1
        frame_count = count

    cap.release()
    duration_s = round(frame_count / fps, 3) if fps > 0 else 0.0
    return fps, width, height, frame_count, duration_s


def auto_calibrate_frame(video_path: str | Path, frame_idx: int = 0) -> CourtCalibration:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    if frame_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError("Video has no readable frames.")
    h, w = frame.shape[:2]
    corners, conf = auto_detect_court_corners(frame)
    return compute_calibration_from_corners(corners, w, h, source="auto", confidence=conf)


def analyze_project_video(
    project_id: str,
    video_path: str | Path,
    calibration: Optional[CourtCalibration] = None,
    corners_override: Optional[CourtCorners] = None,
    near_handedness: Handedness = "right",
    far_handedness: Handedness = "right",
    manual_pins: Optional[list[ManualBallPin]] = None,
    on_progress: Optional[Callable[[int, str], None]] = None,
) -> ProjectAnalysis:
    """Run optimized 1-pass CV pipeline: Calibration -> Streaming Ball+Player Track -> 3D Physics -> Shots/Rallies."""
    if on_progress:
        on_progress(1, "Reading video metadata...")
    fps, width, height, frame_count, duration_s = extract_video_metadata(video_path)

    if calibration is None:
        if corners_override is not None:
            calibration = compute_calibration_from_corners(
                corners_override, width, height, source="manual", confidence=0.98
            )
        else:
            if on_progress:
                on_progress(2, "Auto-calibrating court geometry...")
            calibration = auto_calibrate_frame(video_path, frame_idx=0)

    raw_obs, player_tracks, fps, width, height, n_frames, engine_label = track_ball_and_players_auto(
        video_path,
        calibration=calibration,
        manual_pins=manual_pins,
        on_progress=on_progress,
    )
    if duration_s <= 0.0 and n_frames > 0:
        duration_s = n_frames / fps

    # Fallback to MOG2 only if single-pass/neural player extraction yielded nothing (e.g. moving handheld camera)
    if not player_tracks:
        if on_progress:
            on_progress(86, "Detecting players (motion fallback)...")
        player_tracks = track_players(video_path, calibration)

    if on_progress:
        on_progress(88, "Solving 3D physics trajectories & speed (km/h)...")
    ball_points, solved_arcs = solve_3d_trajectories(
        raw_obs, calibration, fps, player_tracks=player_tracks
    )

    if on_progress:
        on_progress(95, "Classifying shots, rallies & winners...")
    shots = classify_shots(
        solved_arcs,
        player_tracks,
        near_handedness=near_handedness,
        far_handedness=far_handedness,
    )
    rallies = segment_rallies(shots, total_duration_s=duration_s)
    tag_winner_shots(shots, rallies)
    stats = compute_match_stats(shots, rallies, total_duration_s=duration_s)

    if on_progress:
        on_progress(99, "Saving analysis results...")

    return ProjectAnalysis(
        project_id=project_id,
        calibration=calibration,
        ball_track=ball_points,
        player_tracks=player_tracks,
        shots=shots,
        rallies=rallies,
        stats=stats,
        manual_pins=manual_pins or [],
        tracker_engine=engine_label,
        analyzed_at=datetime.now(timezone.utc).isoformat(),
    )


def recompute_physics_from_analysis(
    analysis: ProjectAnalysis,
    fps: float,
    duration_s: float,
    near_handedness: Handedness = "right",
    far_handedness: Handedness = "right",
) -> ProjectAnalysis:
    """
    Fast re-solve of 3D trajectories, shot classification, rallies, and stats
    after manual calibration update or manual ball pin edits without re-decoding video.
    """
    pin_map = {p.frame_idx: p for p in analysis.manual_pins}
    obs_by_frame: dict[int, RawBallObservation] = {}
    for bp in analysis.ball_track:
        obs_by_frame[bp.frame_idx] = RawBallObservation(
            frame_idx=bp.frame_idx,
            timestamp_s=bp.timestamp_s,
            u=bp.raw_u if bp.raw_u is not None else bp.u,
            v=bp.raw_v if bp.raw_v is not None else bp.v,
            confidence=bp.confidence,
            is_interpolated=bp.is_interpolated,
            is_manual_pin=bp.is_manual_pin,
        )
    for fidx, pin in pin_map.items():
        obs_by_frame[fidx] = RawBallObservation(
            frame_idx=fidx,
            timestamp_s=fidx / fps,
            u=pin.u,
            v=pin.v,
            confidence=1.0,
            is_interpolated=False,
            is_manual_pin=True,
        )

    raw_obs = [obs_by_frame[k] for k in sorted(obs_by_frame.keys())]
    ball_points, solved_arcs = solve_3d_trajectories(
        raw_obs, analysis.calibration, fps, player_tracks=analysis.player_tracks
    )
    shots = classify_shots(
        solved_arcs,
        analysis.player_tracks,
        near_handedness=near_handedness,
        far_handedness=far_handedness,
    )
    rallies = segment_rallies(shots, total_duration_s=duration_s)
    tag_winner_shots(shots, rallies)
    stats = compute_match_stats(shots, rallies, total_duration_s=duration_s)

    analysis.ball_track = ball_points
    analysis.shots = shots
    analysis.rallies = rallies
    analysis.stats = stats
    analysis.analyzed_at = datetime.now(timezone.utc).isoformat()
    return analysis


def recompute_summary_after_shot_edits(analysis: ProjectAnalysis, duration_s: float) -> ProjectAnalysis:
    """Re-index shots and recompute rallies & stats after manual shot edits/add/delete."""
    analysis.shots.sort(key=lambda s: s.hit_frame)
    for idx, s in enumerate(analysis.shots):
        s.index = idx + 1
    analysis.rallies = segment_rallies(analysis.shots, total_duration_s=duration_s)
    tag_winner_shots(analysis.shots, analysis.rallies)
    analysis.stats = compute_match_stats(analysis.shots, analysis.rallies, total_duration_s=duration_s)
    return analysis
