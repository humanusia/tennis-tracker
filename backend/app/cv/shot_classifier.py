from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.cv.court_geometry import image_point_to_ground
from app.cv.physics_3d import SolvedArc3D
from app.schemas.models import (
    CourtCalibration,
    Handedness,
    PlayerSide,
    PlayerTrackFrame,
    ShotEvent,
    ShotType,
)


class PlayerDetector(ABC):
    """Pluggable interface so YOLO-Pose / CoreML / TFLite can replace MOG2 later."""

    @abstractmethod
    def detect(
        self, video_path: str | Path, calibration: CourtCalibration
    ) -> list[PlayerTrackFrame]:
        raise NotImplementedError


class MOG2CourtPlayerDetector(PlayerDetector):
    """Fast CPU player tracker using MOG2 foreground silhouettes + court gating."""

    def detect(
        self, video_path: str | Path, calibration: CourtCalibration
    ) -> list[PlayerTrackFrame]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

        bg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=False)
        kernel_open = np.ones((3, 3), np.uint8)
        kernel_close = np.ones((7, 7), np.uint8)

        raw_tracks: list[PlayerTrackFrame] = []
        last_near: Optional[tuple[float, float, float, float, float, float]] = None
        last_far: Optional[tuple[float, float, float, float, float, float]] = None

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            fg = bg.apply(frame)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_open)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_close)

            # Skip initial background warm-up frames
            if frame_idx < 3:
                frame_idx += 1
                continue

            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            best_near: Optional[tuple[float, tuple[float, float, float, float], float, float]] = None
            best_far: Optional[tuple[float, tuple[float, float, float, float], float, float]] = None

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 260.0 or area > (w * h * 0.15):
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bh < 22 or bw < 10:
                    continue
                if bh / float(bw) < 0.9:
                    continue

                foot_u = x + bw * 0.5
                foot_v = y + bh
                gx, gy = image_point_to_ground(foot_u, foot_v, calibration)
                if abs(gx) > 8.5 or abs(gy) > 16.5:
                    continue

                bbox = (float(x), float(y), float(x + bw), float(y + bh))
                if gy < 0.0:
                    if best_near is None or area > best_near[0]:
                        best_near = (area, bbox, gx, gy)
                else:
                    if best_far is None or area > best_far[0]:
                        best_far = (area, bbox, gx, gy)

            ts = frame_idx / fps
            if best_near is not None:
                _, bb, gx, gy = best_near
                if last_near is not None:
                    gx = 0.65 * gx + 0.35 * last_near[4]
                    gy = 0.65 * gy + 0.35 * last_near[5]
                last_near = (*bb, gx, gy)
                raw_tracks.append(
                    PlayerTrackFrame(
                        frame_idx=frame_idx,
                        timestamp_s=round(ts, 3),
                        side="near",
                        bbox=bb,
                        foot_x_m=round(gx, 3),
                        foot_y_m=round(gy, 3),
                    )
                )
            elif last_near is not None:
                raw_tracks.append(
                    PlayerTrackFrame(
                        frame_idx=frame_idx,
                        timestamp_s=round(ts, 3),
                        side="near",
                        bbox=last_near[:4],
                        foot_x_m=round(last_near[4], 3),
                        foot_y_m=round(last_near[5], 3),
                    )
                )

            if best_far is not None:
                _, bb, gx, gy = best_far
                if last_far is not None:
                    gx = 0.65 * gx + 0.35 * last_far[4]
                    gy = 0.65 * gy + 0.35 * last_far[5]
                last_far = (*bb, gx, gy)
                raw_tracks.append(
                    PlayerTrackFrame(
                        frame_idx=frame_idx,
                        timestamp_s=round(ts, 3),
                        side="far",
                        bbox=bb,
                        foot_x_m=round(gx, 3),
                        foot_y_m=round(gy, 3),
                    )
                )
            elif last_far is not None:
                raw_tracks.append(
                    PlayerTrackFrame(
                        frame_idx=frame_idx,
                        timestamp_s=round(ts, 3),
                        side="far",
                        bbox=last_far[:4],
                        foot_x_m=round(last_far[4], 3),
                        foot_y_m=round(last_far[5], 3),
                    )
                )

            frame_idx += 1

        cap.release()
        return raw_tracks


def track_players(
    video_path: str | Path,
    calibration: CourtCalibration,
    detector: Optional[PlayerDetector] = None,
) -> list[PlayerTrackFrame]:
    det = detector or MOG2CourtPlayerDetector()
    return det.detect(video_path, calibration)


def _lookup_player_frame(
    player_tracks: list[PlayerTrackFrame],
    side: PlayerSide,
    frame_idx: int,
    max_delta: int = 10,
) -> Optional[PlayerTrackFrame]:
    candidates = [t for t in player_tracks if t.side == side and abs(t.frame_idx - frame_idx) <= max_delta]
    if not candidates:
        return None
    return min(candidates, key=lambda t: abs(t.frame_idx - frame_idx))


def _analyze_hitter_pose(
    player_pt: Optional[PlayerTrackFrame],
    ball_u: Optional[float],
    ball_v: Optional[float],
    side: PlayerSide,
    handedness: Handedness,
) -> tuple[bool, bool, Optional[float]]:
    """
    Extract SwingVision-style anatomical stroke signals from 17-keypoint YOLOv8-Pose:
      - wrist_above_head: True when striking wrist is raised above head/nose (serve / smash)
      - two_hand_bh: True when both wrists converge on the non-dominant side (2H backhand)
      - fh_bh_vote: Positive => forehand, Negative => backhand (combining 2H-BH, wrist side, ball-to-torso)
    """
    if player_pt is None:
        return False, False, None

    x1, y1, x2, y2 = player_pt.bbox
    bw = max(18.0, x2 - x1)
    bh = max(36.0, y2 - y1)
    kps = player_pt.pose_keypoints
    dom_sign = (1.0 if side == "near" else -1.0) * (1.0 if handedness == "right" else -1.0)

    if not kps:
        # Bbox-only screen-space ball-to-body cue when pose keypoints are unavailable
        if ball_u is not None:
            cx = 0.5 * (x1 + x2)
            if abs(ball_u - cx) <= max(bw * 2.5, bh * 1.5):
                return False, False, ((ball_u - cx) * dom_sign) / max(20.0, bw * 0.5)
        return False, False, None

    nose = kps.get("nose")
    ls = kps.get("l_shoulder")
    rs = kps.get("r_shoulder")
    lh = kps.get("l_hip")
    rh = kps.get("r_hip")
    lw = kps.get("l_wrist")
    rw = kps.get("r_wrist")

    head_y = nose[1] if (nose is not None and nose[2] >= 0.20) else (y1 + bh * 0.16)
    wrists_y = [w[1] for w in (lw, rw) if w is not None and w[2] >= 0.28]
    wrist_above_head = bool(wrists_y and min(wrists_y) <= head_y + bh * 0.06)

    # Torso centerline X from shoulders & hips
    torso_xs = [kp[0] for kp in (ls, rs, lh, rh) if kp is not None and kp[2] >= 0.25]
    torso_u = float(np.mean(torso_xs)) if torso_xs else 0.5 * (x1 + x2)
    if ls is not None and rs is not None and ls[2] >= 0.25 and rs[2] >= 0.25:
        shoulder_w = max(14.0, abs(rs[0] - ls[0]))
    else:
        shoulder_w = max(14.0, bw * 0.42)

    vote = 0.0
    has_signal = False
    two_hand_bh = False

    # 1. Two-handed backhand signature: both wrists together on non-dominant side
    if lw is not None and rw is not None and lw[2] >= 0.30 and rw[2] >= 0.30:
        wrist_dist = float(np.hypot(lw[0] - rw[0], lw[1] - rw[1]))
        mid_wrist_rel = ((0.5 * (lw[0] + rw[0]) - torso_u) * dom_sign) / shoulder_w
        if wrist_dist <= shoulder_w * 0.92 and mid_wrist_rel <= 0.12 and not wrist_above_head:
            two_hand_bh = True
            vote -= 2.2
            has_signal = True

    # 2. Dominant wrist lateral side relative to torso centerline
    dom_w = rw if handedness == "right" else lw
    if dom_w is not None and dom_w[2] >= 0.30:
        w_rel = ((dom_w[0] - torso_u) * dom_sign) / shoulder_w
        vote += float(np.clip(w_rel, -2.5, 2.5)) * 1.15
        has_signal = True

    # 3. Exact 2D ball contact pixel side relative to torso (immune to 3D depth noise!)
    if ball_u is not None and abs(ball_u - torso_u) <= max(bw * 3.0, bh * 1.85):
        b_rel = ((ball_u - torso_u) * dom_sign) / shoulder_w
        vote += float(np.clip(b_rel, -3.0, 3.0)) * 1.55
        has_signal = True

    return wrist_above_head, two_hand_bh, (vote if has_signal else None)


def classify_shots(
    arcs: list[SolvedArc3D],
    player_tracks: list[PlayerTrackFrame],
    near_handedness: Handedness = "right",
    far_handedness: Handedness = "right",
) -> list[ShotEvent]:
    """Classify each 3D solved shot arc into ShotType using YOLOv8-Pose anatomy + 3D physics."""
    shots: list[ShotEvent] = []

    for idx, arc in enumerate(arcs):
        hx, hy, hz = arc.hit_pos_m
        prev_arc = arcs[idx - 1] if idx > 0 else None
        gap_s = (arc.hit_time_s - prev_arc.end_time_s) if prev_arc else 99.0
        is_first_of_rally = arc.is_rally_start or gap_s > 1.35

        prev_had_bounce = (
            prev_arc is not None
            and not is_first_of_rally
            and prev_arc.bounce_frame is not None
        )

        handedness = near_handedness if arc.player == "near" else far_handedness
        player_pt = _lookup_player_frame(player_tracks, arc.player, arc.hit_frame, max_delta=10)
        ball_u = arc.trajectory_3d[0].u if arc.trajectory_3d else None
        ball_v = arc.trajectory_3d[0].v if arc.trajectory_3d else None
        wrist_above_head, two_hand_bh, fh_bh_vote = _analyze_hitter_pose(
            player_pt, ball_u, ball_v, arc.player, handedness
        )

        eff_foot_y = player_pt.foot_y_m if player_pt is not None else hy
        is_near_baseline = abs(eff_foot_y) >= 8.0 or abs(hy) >= 8.8
        is_forward_court = abs(eff_foot_y) <= 7.0 or abs(hy) <= 6.8

        # Classification decision tree (Pose-verified + 3D ballistic geometry)
        is_short_dropshot = (
            (not is_first_of_rally)
            and arc.bounce_pos_m is not None
            and abs(arc.bounce_pos_m[1]) <= 4.8
            and arc.speed_kmh < 68.0
            and ((arc.player == "near" and arc.bounce_pos_m[1] > 0.5) or (arc.player == "far" and arc.bounce_pos_m[1] < -0.5))
        )
        ball_above_shoulder = (
            player_pt is not None
            and ball_v is not None
            and ball_v <= player_pt.bbox[1] + max(24.0, player_pt.bbox[3] - player_pt.bbox[1]) * 0.25
        )
        shot_type: ShotType
        shot_confidence = 0.5
        if is_first_of_rally and is_near_baseline and (
            wrist_above_head or hz >= 1.65 or ball_above_shoulder or (arc.peak_height_m >= 1.95 and hz >= 1.38)
        ):
            shot_type = "serve"
            shot_confidence = 0.92 if (wrist_above_head or hz >= 2.2) else 0.78
        elif (not is_first_of_rally) and abs(hy) <= 9.2 and (wrist_above_head or hz >= 1.88):
            shot_type = "overhead"
            shot_confidence = 0.88 if wrist_above_head else 0.74
        elif is_short_dropshot:
            shot_type = "slice"
            shot_confidence = 0.68
        elif (
            (not is_first_of_rally)
            and (prev_arc is not None)
            and (not prev_had_bounce)
            and is_forward_court
            and hz < 1.88
        ):
            shot_type = "volley"
            shot_confidence = 0.8
        elif (
            arc.spin == "slice"
            and arc.spin_confidence >= 0.5
            and arc.speed_kmh < 78.0
            and abs(hy) > 5.0
            and hz < 1.6
        ):
            # Slice needs spin evidence, not just a weak spin label.
            shot_type = "slice"
            shot_confidence = 0.62
        else:
            # Forehand vs Backhand: prefer YOLOv8-Pose + pixel anatomy, fallback to 3D foot_x
            if two_hand_bh:
                shot_type = "backhand"
                shot_confidence = 0.9
            elif fh_bh_vote is not None and abs(fh_bh_vote) >= 0.12:
                shot_type = "forehand" if fh_bh_vote >= 0.0 else "backhand"
                shot_confidence = float(min(0.92, 0.55 + 0.16 * abs(fh_bh_vote)))
            elif player_pt is not None:
                dx = hx - player_pt.foot_x_m
                is_right_side = (dx >= -0.05) if arc.player == "near" else (dx <= 0.05)
                if handedness == "right":
                    shot_type = "forehand" if is_right_side else "backhand"
                else:
                    shot_type = "backhand" if is_right_side else "forehand"
                shot_confidence = 0.6 if abs(dx) >= 0.35 else 0.45
            elif abs(hx) >= 0.45:
                shot_type = (
                    "forehand"
                    if (hx >= 0.0 and arc.player == "near") or (hx <= 0.0 and arc.player == "far")
                    else "backhand"
                )
                shot_confidence = 0.4
            else:
                # No pose, no player track, contact near centre: do not guess.
                shot_type = "unknown"
                shot_confidence = 0.3

        final_spin = "slice" if shot_type == "slice" else arc.spin
        final_spin_confidence = (
            max(arc.spin_confidence, 0.55) if shot_type == "slice" else arc.spin_confidence
        )

        shots.append(
            ShotEvent(
                id=f"shot_{idx + 1:03d}",
                index=idx + 1,
                hit_frame=arc.hit_frame,
                hit_time_s=arc.hit_time_s,
                bounce_frame=arc.bounce_frame,
                bounce_time_s=arc.bounce_time_s,
                end_frame=arc.end_frame,
                end_time_s=arc.end_time_s,
                player=arc.player,
                shot_type=shot_type,
                spin=final_spin,
                speed_kmh=arc.speed_kmh,
                avg_speed_kmh=arc.avg_speed_kmh,
                spin_confidence=round(final_spin_confidence, 3),
                shot_confidence=round(shot_confidence, 3),
                peak_height_m=arc.peak_height_m,
                net_clearance_m=arc.net_clearance_m,
                hit_pos_m=arc.hit_pos_m,
                bounce_pos_m=arc.bounce_pos_m,
                in_bounds=arc.in_bounds,
                confidence=arc.confidence,
                is_manual_override=False,
                trajectory_3d=arc.trajectory_3d,
            )
        )

    return shots
