from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from app.config import (
    GRAVITY_M_S2,
    HALF_DOUBLES_WIDTH_M,
    HALF_LENGTH_M,
    HALF_SINGLES_WIDTH_M,
    NET_HEIGHT_CENTER_M,
    NET_HEIGHT_POST_M,
    NET_POST_OFFSET_X_M,
    SERVICE_LINE_DIST_M,
)
from app.cv.ball_tracker import RawBallObservation
from app.cv.court_geometry import (
    calibration_matrices,
    image_point_to_ground,
    image_point_to_ray,
    project_3d_to_image,
    ray_plane_intersection,
)
from app.schemas.models import BallPoint, CourtCalibration, PlayerSide, PlayerTrackFrame, SpinType


@dataclass
class SolvedArc3D:
    hit_frame: int
    hit_time_s: float
    bounce_frame: Optional[int]
    bounce_time_s: Optional[float]
    end_frame: int
    end_time_s: float
    player: PlayerSide
    is_rally_start: bool
    speed_kmh: float
    peak_height_m: float
    net_clearance_m: Optional[float]
    hit_pos_m: tuple[float, float, float]
    bounce_pos_m: Optional[tuple[float, float]]
    in_bounds: Optional[bool]
    spin: SpinType
    confidence: float
    trajectory_3d: list[BallPoint]
    avg_speed_kmh: Optional[float] = None
    spin_confidence: float = 0.4


def _skew(d: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -d[2], d[1]],
            [d[2], 0.0, -d[0]],
            [-d[1], d[0], 0.0],
        ],
        dtype=np.float64,
    )


def _net_height_at_x(x_m: float) -> float:
    """ITF net tape height (m) at lateral court coordinate x_m (0.914m center -> 1.07m posts)."""
    frac = min(1.0, abs(float(x_m)) / max(1e-6, NET_POST_OFFSET_X_M))
    return NET_HEIGHT_CENTER_M + (NET_HEIGHT_POST_M - NET_HEIGHT_CENTER_M) * frac


def _refine_subframe_bounce_time(
    seg: list[RawBallObservation],
    b_idx: int,
    fps: float,
) -> float:
    """
    Refine integer-frame ground bounce index to +-0.01s sub-frame precision by intersecting
    pre-bounce and post-bounce local 2D v(t) lines (with 3-point quadratic fallback).
    """
    t_b = seg[b_idx].timestamp_s
    dt_f = 1.0 / max(10.0, float(fps))
    n = len(seg)
    if b_idx >= 2 and b_idx + 2 < n:
        p_in0, p_in1 = seg[b_idx - 2], seg[b_idx - 1]
        p_out1, p_out2 = seg[b_idx + 1], seg[b_idx + 2]
        dt_in = p_in1.timestamp_s - p_in0.timestamp_s
        dt_out = p_out2.timestamp_s - p_out1.timestamp_s
        if 0.0 < dt_in <= 2.5 * dt_f and 0.0 < dt_out <= 2.5 * dt_f:
            s_in = (p_in1.v - p_in0.v) / dt_in
            s_out = (p_out2.v - p_out1.v) / dt_out
            if (s_in - s_out) > 1.5 * fps:
                v_in_tb = p_in1.v + s_in * (t_b - p_in1.timestamp_s)
                v_out_tb = p_out1.v + s_out * (t_b - p_out1.timestamp_s)
                delta_t = (v_out_tb - v_in_tb) / (s_in - s_out)
                return float(t_b + np.clip(delta_t, -0.42 * dt_f, 0.42 * dt_f))

    if 1 <= b_idx <= n - 2:
        vm, v0, vp = seg[b_idx - 1].v, seg[b_idx].v, seg[b_idx + 1].v
        denom = vm - 2.0 * v0 + vp
        if abs(denom) > 0.8:
            delta_frames = 0.5 * (vm - vp) / denom
            return float(t_b + np.clip(delta_frames, -0.35, 0.35) * dt_f)
    return t_b


def _refine_subframe_hit_time(
    seg: list[RawBallObservation],
    h_idx: int,
    fps: float,
) -> float:
    """
    Refine interior racket-hit timestamp to +-0.01s sub-frame precision along the
    2D velocity-impulse axis e_imp = (v_out - v_in) / ||v_out - v_in||.
    """
    t_h = seg[h_idx].timestamp_s
    dt_f = 1.0 / max(10.0, float(fps))
    n = len(seg)
    if h_idx < 2 or h_idx + 2 >= n:
        return t_h
    if seg[h_idx].is_interpolated and seg[h_idx + 1].is_interpolated:
        return t_h

    p_in0, p_in1 = seg[h_idx - 2], seg[h_idx - 1]
    p_out1, p_out2 = seg[h_idx + 1], seg[h_idx + 2]
    dt_in = p_in1.timestamp_s - p_in0.timestamp_s
    dt_out = p_out2.timestamp_s - p_out1.timestamp_s
    if not (0.0 < dt_in <= 2.5 * dt_f and 0.0 < dt_out <= 2.5 * dt_f):
        return t_h

    vin_u, vin_v = (p_in1.u - p_in0.u) / dt_in, (p_in1.v - p_in0.v) / dt_in
    vout_u, vout_v = (p_out2.u - p_out1.u) / dt_out, (p_out2.v - p_out1.v) / dt_out
    imp_u, imp_v = vout_u - vin_u, vout_v - vin_v
    imp_norm = math.hypot(imp_u, imp_v)
    if imp_norm <= 8.0 * fps:
        return t_h

    ex, ey = imp_u / imp_norm, imp_v / imp_norm
    q_in1 = ex * p_in1.u + ey * p_in1.v
    q_out1 = ex * p_out1.u + ey * p_out1.v
    s_in = ex * vin_u + ey * vin_v
    s_out = ex * vout_u + ey * vout_v
    if (s_out - s_in) <= 8.0 * fps:
        return t_h

    q_in_th = q_in1 + s_in * (t_h - p_in1.timestamp_s)
    q_out_th = q_out1 + s_out * (t_h - p_out1.timestamp_s)
    delta_t = (q_in_th - q_out_th) / (s_out - s_in)
    return float(t_h + np.clip(delta_t, -0.38 * dt_f, 0.38 * dt_f))


def _split_active_segments(
    obs: list[RawBallObservation], max_gap_frames: int = 5
) -> list[list[RawBallObservation]]:
    if not obs:
        return []
    segments: list[list[RawBallObservation]] = [[obs[0]]]
    for p in obs[1:]:
        prev = segments[-1][-1]
        gap = p.frame_idx - prev.frame_idx
        jump = math.hypot(p.u - prev.u, p.v - prev.v)
        max_jump = min(340.0, max(150.0, 78.0 * max(1, gap)))
        if gap > max_gap_frames or jump > max_jump:
            segments.append([p])
        else:
            segments[-1].append(p)
    return [s for s in segments if len(s) >= 4]


def _fit_local_poly(
    pts: list[RawBallObservation],
    t_ref: float,
    deg: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit polynomial u(tau), v(tau) where tau = t - t_ref (in frames)."""
    taus = np.array([p.frame_idx - t_ref for p in pts], dtype=np.float64)
    us = np.array([p.u for p in pts], dtype=np.float64)
    vs = np.array([p.v for p in pts], dtype=np.float64)
    d = min(deg, max(1, len(pts) - 1))
    cu = np.polyfit(taus, us, d)
    cv = np.polyfit(taus, vs, d)
    return cu, cv


def _lookup_player_at_frame(
    player_tracks: Optional[list[PlayerTrackFrame]],
    side: PlayerSide,
    frame_idx: int,
    max_delta: int = 8,
) -> Optional[PlayerTrackFrame]:
    if not player_tracks:
        return None
    best: Optional[PlayerTrackFrame] = None
    best_d = max_delta + 1
    for pt in player_tracks:
        if pt.side != side:
            continue
        d = abs(pt.frame_idx - frame_idx)
        if d < best_d:
            best_d = d
            best = pt
    return best


def _ball_near_player_racket(
    u: float,
    v: float,
    player_tracks: Optional[list[PlayerTrackFrame]],
    side: PlayerSide,
    frame_idx: int,
) -> bool:
    pt = _lookup_player_at_frame(player_tracks, side, frame_idx, max_delta=5)
    if pt is None:
        return False
    x1, y1, x2, y2 = pt.bbox
    bw = max(24.0, x2 - x1)
    bh = max(48.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = y1 + bh * 0.42  # upper body / racket strike height
    return abs(u - cx) <= max(bw * 1.65, bh * 0.95) and (y1 - bh * 0.65) <= v <= (y2 + bh * 0.15)


def _detect_hits_and_bounces_in_segment(
    seg: list[RawBallObservation],
    cal: CourtCalibration,
    fps: float,
    player_tracks: Optional[list[PlayerTrackFrame]] = None,
) -> list[tuple[int, Optional[int], int]]:
    """
    Piecewise-quadratic changepoint detector for continuous ball segments:
    - Smooth parabolic gravity apexes obey ONE degree-2 curve -> low RMSE -> NOT split.
    - Racket hits break single-parabola fit AND exhibit sharp chord direction reversal.
    - Bounces exhibit a sharp downward-to-upward screen-v V-vertex (horizon-safe on low cameras).
    """
    n = len(seg)
    if n < 5:
        return [(0, None, n - 1)]

    us = np.array([p.u for p in seg], dtype=np.float64)
    vs = np.array([p.v for p in seg], dtype=np.float64)
    frames = np.array([float(p.frame_idx) for p in seg], dtype=np.float64)

    quad_rmse = np.zeros(n, dtype=np.float64)
    vel_jump = np.zeros(n, dtype=np.float64)
    turn_angle_deg = np.zeros(n, dtype=np.float64)
    left_vels = [(0.0, 0.0)] * n
    right_vels = [(0.0, 0.0)] * n

    for i in range(3, n - 3):
        w0 = max(0, i - 4)
        w1 = min(n, i + 5)
        win_pts = seg[w0:w1]
        t_ref = frames[i]
        cu_all, cv_all = _fit_local_poly(win_pts, t_ref, deg=2)
        taus_w = frames[w0:w1] - t_ref
        err_u = np.polyval(cu_all, taus_w) - us[w0:w1]
        err_v = np.polyval(cv_all, taus_w) - vs[w0:w1]
        quad_rmse[i] = float(np.sqrt(np.mean(err_u * err_u + err_v * err_v)))

        i_l = max(0, i - 3)
        i_r = min(n - 1, i + 3)
        dt_l = max(1.0, frames[i] - frames[i_l])
        dt_r = max(1.0, frames[i_r] - frames[i])
        l_du = float(us[i] - us[i_l]) / dt_l
        l_dv = float(vs[i] - vs[i_l]) / dt_l
        r_du = float(us[i_r] - us[i]) / dt_r
        r_dv = float(vs[i_r] - vs[i]) / dt_r
        left_vels[i] = (l_du, l_dv)
        right_vels[i] = (r_du, r_dv)
        vel_jump[i] = math.hypot(r_du - l_du, r_dv - l_dv)

        sp_l = math.hypot(l_du, l_dv)
        sp_r = math.hypot(r_du, r_dv)
        if sp_l > 0.4 and sp_r > 0.4:
            cos_ang = max(-1.0, min(1.0, (l_du * r_du + l_dv * r_dv) / (sp_l * sp_r)))
            turn_angle_deg[i] = math.degrees(math.acos(cos_ang))

    img_h = max(360.0, float(cal.camera_intrinsics.cy * 2.0))
    res_scale = img_h / 720.0

    # Identify racket hits at local peaks of (quad_rmse + turn/vel_jump)
    hit_indices: list[int] = [0]
    min_shot_frames = max(8, int(round(0.28 * fps)))

    for i in range(3, n - 4):
        v_720 = vs[i] / res_scale
        persp = max(0.26, min(1.25, (v_720 - 240.0) / 360.0)) * res_scale
        l_du_i, l_dv_i = left_vels[i]
        r_du_i, r_dv_i = right_vels[i]
        du_jump_i = abs(r_du_i - l_du_i)
        near_far_player = _ball_near_player_racket(us[i], vs[i], player_tracks, "far", seg[i].frame_idx)
        # Allow sharp lateral/far-court turns AND unmistakable far-player racket reversals
        # while NEVER firing on pure mid-court vertical gravity apexes!
        sharp_lateral_turn = (
            turn_angle_deg[i] >= 64.0
            and vel_jump[i] >= 6.5 * persp
            and du_jump_i >= max(3.2, 5.0 * persp)
        )
        far_racket_reversal = (
            near_far_player
            and l_dv_i <= -0.8 * res_scale
            and r_dv_i >= 2.2 * res_scale
            and (r_dv_i - l_dv_i) >= 4.8 * res_scale
            and turn_angle_deg[i] >= 50.0
        )
        if (
            not sharp_lateral_turn
            and not far_racket_reversal
            and (quad_rmse[i] < 3.2 * persp or vel_jump[i] < 4.2 * persp)
        ):
            continue

        score_i = (quad_rmse[i] + 0.35 * vel_jump[i]) * (0.5 + turn_angle_deg[i] / 120.0)
        is_peak = True
        for nb in range(max(3, i - 2), min(n - 3, i + 3)):
            nb_score = (quad_rmse[nb] + 0.35 * vel_jump[nb]) * (0.5 + turn_angle_deg[nb] / 120.0)
            if nb_score > score_i + 0.35:
                is_peak = False
                break
        if not is_peak:
            continue

        l_du, l_dv = left_vels[i]
        r_du, r_dv = right_vels[i]
        sp_l = math.hypot(l_du, l_dv)
        sp_r = math.hypot(r_du, r_dv)
        ang = turn_angle_deg[i]
        du_jump = abs(r_du - l_du)
        gx_cand, gy_cand = image_point_to_ground(us[i], vs[i], cal)

        # 1) Far-court turnaround or cross-court strike (reject pure vertical gravity apexes,
        #    reject far-court ground bounces continuing away, and reject near-court balls still dropping!)
        not_gravity_apex = (
            quad_rmse[i] >= 3.0 * persp
            or du_jump >= max(3.2 * res_scale, 5.0 * persp)
            or near_far_player
        )
        continuing_away_bounce = (
            l_dv < -0.4 * res_scale
            and r_dv < -0.8 * res_scale
            and (l_du * r_du >= 0.0)
            and not near_far_player
        )
        near_court_still_dropping = (gy_cand < -1.5) and (r_dv > 0.5 * res_scale)
        far_or_angle_turn = (
            (not continuing_away_bounce)
            and (not near_court_still_dropping)
            and not_gravity_apex
            and (
                (ang >= 66.0 and l_dv <= 1.4 * res_scale and (r_dv > -0.5 * res_scale or l_du * r_du < -1.8 * res_scale * res_scale) and vel_jump[i] >= 5.5 * persp)
                or (near_far_player and ang >= 50.0 and l_dv <= 1.8 * res_scale and r_dv >= 0.4 * res_scale)
                or (l_du * r_du < -3.0 * res_scale * res_scale and vel_jump[i] >= 4.8 * persp and ang >= 62.0)
            )
        )

        # 2) Near-court racket strike (STRICTLY distinguished from hard-court ground bounces & double-bounces:
        #    a flat court floor cannot apply a large lateral impulse or accelerate the ball; a racket hit
        #    either accelerates, reverses u, redirects cross-court -> down-the-line (dropshot/volley!), or hits at player!)
        near_player_contact = _ball_near_player_racket(us[i], vs[i], player_tracks, "near", seg[i].frame_idx)
        lateral_redirect = abs(l_du) >= 5.0 and du_jump >= 0.60 * abs(l_du) and ang >= 95.0
        # Reject double-bounce / far-court ground bounce from triggering a fake near-court hit
        is_far_court_bounce = gy_cand > 0.5 and not near_player_contact
        near_turn = False
        if l_dv > 0.8 and r_dv < -1.2 and not is_far_court_bounce:
            if player_tracks is not None:
                near_turn = (
                    (sp_r >= 1.25 * sp_l and ang >= 68.0)
                    or (l_du * r_du < -3.5 and ang >= 72.0 and (near_player_contact or sp_r >= 1.05 * sp_l))
                    or lateral_redirect
                    or (near_player_contact and ang >= 78.0 and sp_r >= 0.72 * sp_l)
                )
            else:
                near_turn = (
                    ang >= 118.0
                    or (sp_r >= 1.15 * sp_l and ang >= 72.0)
                    or (l_du * r_du < -3.5 and ang >= 75.0)
                )
        elif near_player_contact and l_dv > 0.2 and r_dv < -2.2 and (vel_jump[i] >= 5.0 * persp):
            near_turn = True

        if far_or_angle_turn or near_turn:
            best_i = i
            if l_dv < 0 and r_dv > -0.5:
                sub = range(max(0, i - 2), min(n, i + 3))
                best_i = min(sub, key=lambda idx: vs[idx])
            elif l_dv > 0 and r_dv < 0:
                sub = range(max(0, i - 2), min(n, i + 3))
                best_i = max(sub, key=lambda idx: vs[idx])
                # Distinguish incoming near-court ground bounce (max v) from true racket strike (+2..7 frames):
                # after the bounce, ball rises at modest speed until the racket imparts a >=1.4x 2D speed jump!
                for k_hit in range(best_i + 1, min(n - 5, best_i + 8)):
                    dt_b1 = max(1.0, frames[k_hit] - frames[k_hit - 1])
                    dt_a1 = max(1.0, frames[k_hit + 1] - frames[k_hit])
                    sp_bef = math.hypot(us[k_hit] - us[k_hit - 1], vs[k_hit] - vs[k_hit - 1]) / dt_b1
                    sp_aft = math.hypot(us[k_hit + 1] - us[k_hit], vs[k_hit + 1] - vs[k_hit]) / dt_a1
                    if (vs[k_hit + 1] - vs[k_hit]) < -4.0 * res_scale and sp_aft >= max(24.0 * res_scale, 1.38 * max(4.0 * res_scale, sp_bef)):
                        best_i = k_hit
                        break

            if (n - 1 - best_i) < 5:
                continue
            # Allow a strong first hit after a short post-bounce tail (e.g. 4-7 frames after gap)
            min_gap_here = 4 if (len(hit_indices) == 1 and hit_indices[0] == 0 and (sp_r >= 1.35 * max(0.5, sp_l) or near_player_contact or near_far_player)) else min_shot_frames
            if seg[best_i].frame_idx - seg[hit_indices[-1]].frame_idx >= min_gap_here:
                hit_indices.append(best_i)
            elif len(hit_indices) > 1 and vel_jump[best_i] > 1.35 * vel_jump[hit_indices[-1]]:
                hit_indices[-1] = best_i

    cleaned_hits = [hit_indices[0]]
    for h in hit_indices[1:]:
        min_gap_c = 4 if (len(cleaned_hits) == 1 and cleaned_hits[0] == 0) else min_shot_frames
        if seg[h].frame_idx - seg[cleaned_hits[-1]].frame_idx >= min_gap_c:
            cleaned_hits.append(h)

    far_line_y = min(cal.corners.far_left.y, cal.corners.far_right.y)
    min_bounce_v = far_line_y - 45.0 * res_scale

    # Trim leading vertical Serve Ball Toss on the rally-opening shot so flight time & speed
    # measure ONLY true racket-strike -> bounce flight (not the 0.7s toss into the air!)
    if cleaned_hits and cleaned_hits[0] == 0:
        first_end = cleaned_hits[1] if len(cleaned_hits) > 1 else (n - 1)
        if (frames[first_end] - frames[0]) >= max(20.0, 0.85 * fps) and first_end >= 16:
            toss_search_end = min(first_end - 8, int(round(0.62 * fps)))
            if toss_search_end >= 5:
                apex_idx = min(range(2, toss_search_end + 1), key=lambda idx: vs[idx])
                apex_dt = max(1.0, frames[min(n - 1, apex_idx + 1)] - frames[max(0, apex_idx - 1)])
                apex_sp = math.hypot(
                    us[min(n - 1, apex_idx + 1)] - us[max(0, apex_idx - 1)],
                    vs[min(n - 1, apex_idx + 1)] - vs[max(0, apex_idx - 1)],
                ) / apex_dt
                if (
                    (vs[0] - vs[apex_idx]) >= 22.0 * res_scale
                    and vs[apex_idx] <= far_line_y + 45.0 * res_scale
                    and apex_sp <= 12.0 * res_scale
                ):
                    strike_idx = apex_idx + max(4, int(round(0.36 * fps)))
                    for k_s in range(apex_idx + 3, min(first_end - 7, apex_idx + int(round(0.50 * fps)))):
                        dt_s = max(1.0, frames[k_s + 1] - frames[k_s])
                        dv_s = (vs[k_s + 1] - vs[k_s]) / dt_s
                        sp_s = math.hypot(us[k_s + 1] - us[k_s], vs[k_s + 1] - vs[k_s]) / dt_s
                        if dv_s >= 12.2 * res_scale and sp_s >= 14.5 * res_scale:
                            strike_idx = k_s
                            break
                    if first_end - strike_idx >= 7:
                        cleaned_hits[0] = strike_idx

    # Locate bounce inside each shot span [h_start .. h_end] (horizon-safe & same-side guarded)
    spans: list[tuple[int, Optional[int], int]] = []
    for idx_h, h_start in enumerate(cleaned_hits):
        h_end = cleaned_hits[idx_h + 1] if idx_h + 1 < len(cleaned_hits) else (n - 1)
        if h_end - h_start < 4:
            continue

        _, gy_span_s = image_point_to_ground(seg[h_start].u, seg[h_start].v, cal)
        _, gy_span_e = image_point_to_ground(seg[h_end].u, seg[h_end].v, cal)
        span_dv = float(vs[h_end] - vs[h_start])
        crosses_near_to_far = (span_dv < -35.0) and (gy_span_s < -1.0) and (gy_span_e > 1.5)
        crosses_far_to_near = (span_dv > 35.0) and (gy_span_s > 1.0) and (gy_span_e < -1.5)

        best_bounce: Optional[int] = None
        best_score = 0.0
        for b in range(h_start + 3, h_end - 1):
            if vs[b] < min_bounce_v:
                continue
            gx_b, gy_b = image_point_to_ground(seg[b].u, seg[b].v, cal)
            # Physical tennis law: a shot crossing the net CANNOT bounce on the hitter's own side!
            if crosses_near_to_far and gy_b < -0.5:
                continue
            if crosses_far_to_near and gy_b > 0.5:
                continue

            k = min(3, b - h_start, h_end - b)
            if k < 1:
                continue
            prom = float(vs[b] - 0.5 * (vs[b - k] + vs[b + k]))
            rel_y_norm = max(0.32, vs[b] / img_h)
            thresh = (1.15 * res_scale) if (crosses_near_to_far and gy_b > 3.0) else max(2.0 * res_scale, 2.8 * res_scale * rel_y_norm)
            if prom <= thresh:
                continue
            l_dv_b = float(vs[b] - vs[b - k]) / max(1.0, frames[b] - frames[b - k])
            r_dv_b = float(vs[b + k] - vs[b]) / max(1.0, frames[b + k] - frames[b])
            min_slope_drop = (-0.95 * res_scale) if (crosses_near_to_far and gy_b > 3.0) else (-1.5 * res_scale)
            if (r_dv_b - l_dv_b) > min_slope_drop:
                continue

            # Soft court-ground bonus when homography is well-behaved (below horizon),
            # WITHOUT rejecting legitimate far-court bounces near a low camera's horizon!
            in_reasonable_ground = abs(gx_b) < 10.5 and abs(gy_b) < 16.0
            rebound_turn_bonus = 1.35 if r_dv_b <= 1.2 * res_scale else (0.55 if r_dv_b > 2.5 * res_scale else 1.0)
            b_score = prom * (1.25 if in_reasonable_ground else 0.92) * rebound_turn_bonus
            # Prefer the FIRST clear ground bounce in a rally-ending multi-bounce dropshot!
            if best_bounce is None:
                best_score = b_score
                best_bounce = b
            elif b - best_bounce <= 6 and b_score > best_score:
                best_score = b_score
                best_bounce = b

        # Two-arc Newtonian physics recovery for baseline-to-baseline groundstrokes where a low-camera
        # far-court bounce was occluded/interpolated across: prevents merging post-bounce rise into 1
        # giant 1.5s moonball arc (which would underreport speed by ~30% and inflate Peak to >3.5m!).
        span_dur_s = (frames[h_end] - frames[h_start]) / max(1.0, fps)
        has_following_baseline_hit = (idx_h + 1 < len(cleaned_hits)) and (abs(gy_span_e) >= 7.2)
        if (
            best_bounce is None
            and has_following_baseline_hit
            and (crosses_near_to_far or crosses_far_to_near)
            and abs(gy_span_s) >= 6.5
            and span_dur_s >= 1.12
            and (h_end - h_start) >= 14
        ):
            b_lo = h_start + max(5, int(round(0.54 * (h_end - h_start))))
            b_hi = h_start + min(h_end - h_start - 3, int(round(0.74 * (h_end - h_start))))
            cand_b = int(round(h_start + 0.64 * (h_end - h_start)))
            best_inflect = -999.0
            for b_c in range(b_lo, max(b_lo + 1, b_hi + 1)):
                _, gy_c = image_point_to_ground(seg[b_c].u, seg[b_c].v, cal)
                if crosses_near_to_far and gy_c < 1.5:
                    continue
                if crosses_far_to_near and gy_c > -1.5:
                    continue
                kc = min(3, b_c - h_start, h_end - b_c)
                inflect = float(vs[b_c] - 0.5 * (vs[b_c - kc] + vs[b_c + kc])) if kc >= 1 else 0.0
                if inflect > best_inflect:
                    best_inflect = inflect
                    cand_b = b_c
            best_bounce = max(h_start + 4, min(h_end - 2, cand_b))

        # If a rally-ending shot bounces a SECOND time (double-bounce winner!), trim end at 2nd bounce
        trimmed_end = h_end
        if best_bounce is not None and idx_h == len(cleaned_hits) - 1 and (h_end - best_bounce) >= 10:
            for b2 in range(best_bounce + 8, h_end - 1):
                if vs[b2] < min_bounce_v:
                    continue
                k2 = min(3, b2 - best_bounce, h_end - b2)
                if k2 < 1:
                    continue
                prom2 = float(vs[b2] - 0.5 * (vs[b2 - k2] + vs[b2 + k2]))
                if prom2 > 2.5 and (vs[b2] - vs[b2 - k2]) > 0 and (vs[b2 + k2] - vs[b2]) < 0:
                    trimmed_end = b2
                    break

        spans.append((h_start, best_bounce, trimmed_end))

    return spans


def _solve_parabola_rays(
    obs_slice: list[RawBallObservation],
    cal: CourtCalibration,
    t0: float,
    bounce_tau: Optional[float] = None,
    bounce_xy: Optional[tuple[float, float]] = None,
    anchor_start_pos: Optional[tuple[float, float, float]] = None,
) -> Optional[np.ndarray]:
    """
    Fast closed-form algebraic 3D parabola seed: theta = [x0, y0, z0, vx, vy, vz]
    under gravity g = 9.81 m/s^2 from camera rays (P(tau) - C) x d = 0.
    """
    if len(obs_slice) < 2:
        return None

    rows: list[np.ndarray] = []
    rhs: list[float] = []

    for p in obs_slice:
        tau = p.timestamp_s - t0
        C, d = image_point_to_ray(p.u, p.v, cal)
        S = _skew(d)
        A = np.array(
            [
                [1.0, 0.0, 0.0, tau, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, tau, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, tau],
            ],
            dtype=np.float64,
        )
        g_vec = np.array([0.0, 0.0, 0.5 * GRAVITY_M_S2 * tau * tau], dtype=np.float64)
        w = math.sqrt(max(0.2, p.confidence))
        M_i = w * (S @ A)
        b_i = w * (S @ (C + g_vec))
        for r in range(3):
            rows.append(M_i[r])
            rhs.append(float(b_i[r]))

    if bounce_tau is not None and bounce_tau > 0.05:
        w_z = 3.5
        rows.append(np.array([0.0, 0.0, w_z, 0.0, 0.0, w_z * bounce_tau], dtype=np.float64))
        rhs.append(w_z * 0.5 * GRAVITY_M_S2 * bounce_tau * bounce_tau)
        if bounce_xy is not None:
            w_xy = 0.45
            bx, by = bounce_xy
            rows.append(np.array([w_xy, 0.0, 0.0, w_xy * bounce_tau, 0.0, 0.0], dtype=np.float64))
            rhs.append(w_xy * bx)
            rows.append(np.array([0.0, w_xy, 0.0, 0.0, w_xy * bounce_tau, 0.0], dtype=np.float64))
            rhs.append(w_xy * by)

    if anchor_start_pos is not None:
        w_a = 4.0
        ax, ay, az = anchor_start_pos
        rows.append(np.array([w_a, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64))
        rhs.append(w_a * ax)
        rows.append(np.array([0.0, w_a, 0.0, 0.0, 0.0, 0.0], dtype=np.float64))
        rhs.append(w_a * ay)
        rows.append(np.array([0.0, 0.0, w_a, 0.0, 0.0, 0.0], dtype=np.float64))
        rhs.append(w_a * az)

    reg = 1e-4
    M = np.vstack(rows)
    b = np.array(rhs, dtype=np.float64)
    A_reg = M.T @ M + reg * np.eye(6)
    b_reg = M.T @ b
    try:
        theta = np.linalg.solve(A_reg, b_reg)
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(M, b, rcond=None)
    return theta


def _project_parabola_vec(
    theta: np.ndarray,
    taus: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    tvec: np.ndarray,
    k_drag: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized projection of 3D ballistic arc (with optional ITF horizontal air drag) onto image pixels."""
    x0, y0, z0, vx, vy, vz = theta
    vh = math.hypot(float(vx), float(vy))
    if k_drag > 1e-6 and vh > 0.5:
        tau_pos = np.maximum(0.0, taus)
        tau_h = np.log1p(k_drag * vh * tau_pos) / (k_drag * vh)
        tau_h = np.where(taus >= 0.0, tau_h, taus)
    else:
        tau_h = taus
    xs = x0 + vx * tau_h
    ys = y0 + vy * tau_h
    zs = z0 + vz * taus - 0.5 * GRAVITY_M_S2 * taus * taus
    pts_w = np.vstack([xs, ys, zs])  # (3, N)
    pts_c = R @ pts_w + tvec.reshape(3, 1)
    zc = np.maximum(0.5, pts_c[2])
    us = K[0, 0] * (pts_c[0] / zc) + K[0, 2]
    vs = K[1, 1] * (pts_c[1] / zc) + K[1, 2]
    return us, vs, xs, ys, zs, pts_c[2]


def _ray_y_intersection(C: np.ndarray, d: np.ndarray, target_y: float) -> Optional[tuple[float, float]]:
    """Intersect 3D camera ray with vertical plane Y = target_y, returning (x, z)."""
    if abs(float(d[1])) < 1e-5:
        return None
    s = (target_y - float(C[1])) / float(d[1])
    if s <= 0.5 or s > 80.0:
        return None
    pt = C + s * d
    return float(pt[0]), float(pt[2])


def _build_directional_seed(
    obs_slice: list[RawBallObservation],
    cal: CourtCalibration,
    t0: float,
    y_start_guess: float,
    y_end_guess: float,
    bounce_tau: Optional[float],
) -> np.ndarray:
    """Build a physically grounded initial guess by intersecting start/end rays with Y planes."""
    p0 = obs_slice[0]
    p1 = obs_slice[-1]
    dt = max(0.12, p1.timestamp_s - t0)
    C0, d0 = image_point_to_ray(p0.u, p0.v, cal)
    C1, d1 = image_point_to_ray(p1.u, p1.v, cal)

    s0 = _ray_y_intersection(C0, d0, y_start_guess)
    s1 = _ray_y_intersection(C1, d1, y_end_guess)
    x0 = float(np.clip(s0[0], -6.0, 6.0)) if s0 else 0.0
    z0 = float(np.clip(s0[1], 0.45, 3.1)) if s0 else 1.15
    x1 = float(np.clip(s1[0], -6.0, 6.0)) if s1 else 0.0
    z1 = 0.0 if bounce_tau is not None else (float(np.clip(s1[1], 0.15, 2.8)) if s1 else 0.75)

    vx = float(np.clip((x1 - x0) / dt, -26.0, 26.0))
    vy = float(np.clip((y_end_guess - y_start_guess) / dt, -48.0, 48.0))
    tau_z = bounce_tau if (bounce_tau is not None and bounce_tau > 0.08) else dt
    vz = float(np.clip((z1 - z0 + 0.5 * GRAVITY_M_S2 * tau_z * tau_z) / tau_z, -12.0, 22.0))
    return np.array([x0, y_start_guess, z0, vx, vy, vz], dtype=np.float64)


def _solve_parabola_reprojection(
    obs_slice: list[RawBallObservation],
    cal: CourtCalibration,
    t0: float,
    bounce_tau: Optional[float] = None,
    bounce_xy: Optional[tuple[float, float]] = None,
    is_serve_guess: bool = False,
    hitter_foot_xy: Optional[tuple[float, float]] = None,
    z0_geom_hint: Optional[float] = None,
    apply_air_drag: bool = True,
    k_drag: float = 0.0185,
) -> tuple[Optional[np.ndarray], float]:
    """
    Bounded nonlinear Levenberg-Marquardt / TRF 3D trajectory solver directly minimizing
    2D pixel reprojection error under gravity g = 9.81 m/s^2 and ITF aerodynamic drag.
    Solves the low-camera-angle horizon blowup cleanly while matching broadcast precision.
    Returns (theta, reproj_rmse_px).
    """
    if len(obs_slice) < 3:
        return None, 999.0

    eff_k_drag = k_drag if apply_air_drag else 0.0
    K, R, tvec, _ = calibration_matrices(cal)
    taus = np.array([p.timestamp_s - t0 for p in obs_slice], dtype=np.float64)
    u_obs = np.array([p.u for p in obs_slice], dtype=np.float64)
    v_obs = np.array([p.v for p in obs_slice], dtype=np.float64)
    weights = np.sqrt(np.clip(np.array([p.confidence for p in obs_slice], dtype=np.float64), 0.25, 1.0))
    dt_span = max(0.08, float(taus[-1]))

    # Physical tennis court bounds strictly inside _clamp_court_xy [-8.5, 8.5] x [-15.5, 15.5]
    # so solved trajectories NEVER clip into dogleg bends at court boundaries!
    min_z0 = 0.28 if (z0_geom_hint is not None and z0_geom_hint < 0.50) else 0.42
    lb = np.array([-7.2, -15.0, min_z0, -38.0, -68.0, -14.0], dtype=np.float64)
    ub = np.array([7.2, 15.0, 3.50, 38.0, 68.0, 22.0], dtype=np.float64)

    # Duration-aware peak height ceiling prevents short/ill-conditioned drives from hallucinating 3.8-5.5m moonballs
    if is_serve_guess:
        max_plausible_z = 3.25
    elif dt_span < 1.02:
        max_plausible_z = 2.45
    else:
        max_plausible_z = min(4.20, 1.40 + 1.65 * dt_span)

    z0_prior = (
        float(z0_geom_hint)
        if z0_geom_hint is not None
        else (2.45 if is_serve_guess else 1.05)
    )
    safe_bounce_xy: Optional[tuple[float, float]] = None
    if bounce_xy is not None and abs(bounce_xy[0]) <= 7.8 and abs(bounce_xy[1]) <= 14.2:
        safe_bounce_xy = bounce_xy

    def _tau_horiz(vh_val: float, tau_val: float) -> float:
        if eff_k_drag > 1e-6 and vh_val > 0.5 and tau_val > 0.0:
            return math.log1p(eff_k_drag * vh_val * tau_val) / (eff_k_drag * vh_val)
        return tau_val

    def residuals(th: np.ndarray) -> np.ndarray:
        u_hat, v_hat, xs, ys, zs, z_cam = _project_parabola_vec(th, taus, K, R, tvec, k_drag=eff_k_drag)
        res_list: list[np.ndarray] = [
            weights * (u_hat - u_obs),
            weights * (v_hat - v_obs),
        ]

        # Penalize behind-camera points
        behind = np.maximum(0.0, 1.2 - z_cam) * 80.0
        res_list.append(behind)

        # Keep entire arc inside reasonable tennis arena, above court floor, and below realistic z ceiling
        over_x = np.maximum(0.0, np.abs(xs) - 7.4) * 20.0
        over_y = np.maximum(0.0, np.abs(ys) - 15.0) * 22.0
        under_z = np.maximum(0.0, -zs) * 28.0
        over_z = np.maximum(0.0, zs - max_plausible_z) * 26.0
        res_list.extend([over_x, over_y, under_z, over_z])

        extra: list[float] = []
        if hitter_foot_xy is not None:
            # SwingVision-style biomechanical depth anchor: launch Y MUST stay within racket reach of hitter's stance
            w_h = 14.0 if is_serve_guess else (12.5 if bounce_tau is None else 12.0)
            dx_h = float(th[0]) - hitter_foot_xy[0]
            dy_h = float(th[1]) - hitter_foot_xy[1]
            extra.append(w_h * (dx_h * 0.42))
            extra.append(w_h * dy_h)
            if is_serve_guess:
                extra.append(5.5 * (float(th[2]) - (z0_prior if z0_geom_hint is not None else 2.55)))
            else:
                extra.append(6.8 * (float(th[2]) - z0_prior))

        vh_cur = math.hypot(float(th[3]), float(th[4]))
        if bounce_tau is not None and bounce_tau > 0.05:
            zb = float(th[2] + th[5] * bounce_tau - 0.5 * GRAVITY_M_S2 * bounce_tau * bounce_tau)
            extra.append(38.0 * zb)
            if safe_bounce_xy is not None:
                th_b = _tau_horiz(vh_cur, bounce_tau)
                xb = float(th[0] + th[3] * th_b)
                yb = float(th[1] + th[4] * th_b)
                extra.append(8.5 * (xb - safe_bounce_xy[0]))
                extra.append(9.5 * (yb - safe_bounce_xy[1]))
        else:
            extra.append(3.2 * (float(th[2]) - z0_prior))
            sp_ms = math.sqrt(float(th[3] ** 2 + th[4] ** 2 + th[5] ** 2))
            if sp_ms < 10.0:
                extra.append(4.5 * (10.0 - sp_ms))
            elif sp_ms > 58.0:
                extra.append(4.0 * (sp_ms - 58.0))

        # Physical net clearance constraint: an in-play ball crossing Y=0 must clear net_height_at_x!
        vy_cur = float(th[4])
        y0_cur = float(th[1])
        if abs(vy_cur) > 2.0 and (y0_cur * vy_cur < 0.0):
            tau_h_n = -y0_cur / vy_cur
            if eff_k_drag > 1e-6 and vh_cur > 0.5:
                arg_exp = min(4.0, eff_k_drag * vh_cur * tau_h_n)
                tau_n = (math.exp(arg_exp) - 1.0) / (eff_k_drag * vh_cur)
            else:
                tau_n = tau_h_n
            if 0.04 < tau_n < dt_span + 0.04:
                xn = float(th[0] + th[3] * tau_h_n)
                net_h = _net_height_at_x(xn)
                zn = float(th[2] + th[5] * tau_n - 0.5 * GRAVITY_M_S2 * tau_n * tau_n)
                if zn < net_h + 0.06:
                    extra.append(135.0 * (net_h + 0.06 - zn))

        # Penalize extreme end depth beyond baseline backstop
        th_end = _tau_horiz(vh_cur, dt_span)
        v_end_y = float(th[1] + th[4] * th_end)
        if abs(v_end_y) > 15.0:
            extra.append(18.0 * (abs(v_end_y) - 15.0))

        if extra:
            res_list.append(np.array(extra, dtype=np.float64))
        return np.concatenate(res_list)

    # Candidate multi-start seeds (scale horizontal velocity seed when drag is enabled)
    drag_seed_scale = 1.18 if apply_air_drag else 1.0
    seeds: list[np.ndarray] = []
    lin_seed = _solve_parabola_rays(
        obs_slice,
        cal,
        t0=t0,
        bounce_tau=bounce_tau,
        bounce_xy=safe_bounce_xy,
    )
    if lin_seed is not None and np.all(np.isfinite(lin_seed)):
        ls_adj = lin_seed.copy()
        ls_adj[3] *= drag_seed_scale
        ls_adj[4] *= drag_seed_scale
        seeds.append(np.clip(ls_adj, lb + 1e-3, ub - 1e-3))

    if hitter_foot_xy is not None:
        y_s = float(np.clip(hitter_foot_xy[1], -14.8, 14.8))
        y_e = float(safe_bounce_xy[1]) if safe_bounce_xy is not None else (8.5 if y_s < 0.0 else -8.5)
        ds0 = _build_directional_seed(obs_slice, cal, t0, y_s, y_e, bounce_tau)
        ds0[3] *= drag_seed_scale
        ds0[4] *= drag_seed_scale
        seeds.insert(0, ds0)
    dv_net = float(v_obs[-1] - v_obs[0])
    if dv_net <= 25.0:
        s_nf = _build_directional_seed(obs_slice, cal, t0, -11.0, 8.2, bounce_tau)
        s_fn = _build_directional_seed(obs_slice, cal, t0, 11.5, -8.2, bounce_tau)
        s_nf[3:5] *= drag_seed_scale
        s_fn[3:5] *= drag_seed_scale
        seeds.extend([s_nf, s_fn])
    else:
        s_fn = _build_directional_seed(obs_slice, cal, t0, 11.5, -8.2, bounce_tau)
        s_nf = _build_directional_seed(obs_slice, cal, t0, -11.0, 8.2, bounce_tau)
        s_fn[3:5] *= drag_seed_scale
        s_nf[3:5] *= drag_seed_scale
        seeds.extend([s_fn, s_nf])

    best_theta: Optional[np.ndarray] = None
    best_cost = float("inf")
    best_rmse = 999.0

    for idx_s, s0 in enumerate(seeds):
        s0_clamped = np.clip(s0, lb + 1e-3, ub - 1e-3)
        try:
            sol = least_squares(
                residuals,
                s0_clamped,
                bounds=(lb, ub),
                method="trf",
                loss="soft_l1",
                f_scale=6.0,
                max_nfev=48,
                ftol=1e-4,
                xtol=1e-4,
            )
        except Exception:
            continue

        th = sol.x
        u_hat, v_hat, xs, ys, zs, z_cam = _project_parabola_vec(th, taus, K, R, tvec, k_drag=eff_k_drag)
        if np.any(z_cam <= 0.8):
            continue
        reproj_rmse = float(np.sqrt(np.mean((u_hat - u_obs) ** 2 + (v_hat - v_obs) ** 2)))

        speed_kmh = 3.6 * float(np.linalg.norm(th[3:6]))
        phys_pen = 0.0
        if speed_kmh < 24.0:
            phys_pen += (24.0 - speed_kmh) * 2.5
        elif speed_kmh > 235.0:
            phys_pen += (speed_kmh - 235.0) * 3.0
        if float(np.max(np.abs(xs))) > 7.5 or float(np.max(np.abs(ys))) > 15.2:
            phys_pen += 35.0
        if hitter_foot_xy is not None:
            h_err = math.hypot(float(th[0]) - hitter_foot_xy[0], float(th[1]) - hitter_foot_xy[1])
            if h_err > 1.4:
                phys_pen += (h_err - 1.4) * 14.0
        if float(np.max(zs)) > max_plausible_z + 0.15 or float(np.min(zs)) < -0.35:
            phys_pen += 28.0

        total_obj = reproj_rmse + phys_pen
        if total_obj < best_cost:
            best_cost = total_obj
            best_theta = th
            best_rmse = reproj_rmse

        if idx_s == 0 and reproj_rmse < 4.5 and phys_pen == 0.0:
            break

    return best_theta, best_rmse


def _solve_post_bounce_reprojection(
    post_obs: list[RawBallObservation],
    cal: CourtCalibration,
    t_b: float,
    bx: float,
    by: float,
    pre_vel: tuple[float, float, float],
) -> np.ndarray:
    """
    Solve physically constrained post-bounce parabola anchored at (bx, by, 0.0):
    - Ball bounces upward (vz > 0.8 m/s)
    - Preserves incoming horizontal travel azimuth within +-12 deg (a flat court floor
      cannot deflect a ball 90 deg sideways on slow dropshots!)
    - Speed <= 0.85 * pre-bounce speed (realistic court restitution)
    """
    K, R, tvec, _ = calibration_matrices(cal)
    pre_vx, pre_vy, pre_vz = pre_vel
    pre_h_speed = max(0.5, math.hypot(pre_vx, pre_vx * 0.0 + pre_vy))
    dir_hx = pre_vx / pre_h_speed
    dir_hy = pre_vy / pre_h_speed

    default_h_speed = pre_h_speed * 0.66
    default_vz = max(2.0, min(9.2, abs(pre_vz) * 0.58 + 1.2))

    if len(post_obs) < 2:
        return np.array(
            [bx, by, 0.0, dir_hx * default_h_speed, dir_hy * default_h_speed, default_vz],
            dtype=np.float64,
        )

    taus = np.array([p.timestamp_s - t_b for p in post_obs[1:]], dtype=np.float64)
    u_obs = np.array([p.u for p in post_obs[1:]], dtype=np.float64)
    v_obs = np.array([p.v for p in post_obs[1:]], dtype=np.float64)
    if len(taus) == 0:
        return np.array(
            [bx, by, 0.0, dir_hx * default_h_speed, dir_hy * default_h_speed, default_vz],
            dtype=np.float64,
        )

    # Parameterize horizontal velocity by (h_speed, delta_angle_rad, vz) so azimuth NEVER snaps 90 deg!
    perp_hx, perp_hy = -dir_hy, dir_hx
    lb = np.array([max(0.8, pre_h_speed * 0.35), -0.20, 0.8], dtype=np.float64)
    ub = np.array([max(1.5, pre_h_speed * 0.86), 0.20, 13.5], dtype=np.float64)
    p0 = np.clip(np.array([default_h_speed, 0.0, default_vz], dtype=np.float64), lb + 1e-3, ub - 1e-3)

    def res_p(params: np.ndarray) -> np.ndarray:
        h_sp, d_ang, vz_p = float(params[0]), float(params[1]), float(params[2])
        ca, sa = math.cos(d_ang), math.sin(d_ang)
        vx_p = h_sp * (dir_hx * ca + perp_hx * sa)
        vy_p = h_sp * (dir_hy * ca + perp_hy * sa)
        th = np.array([bx, by, 0.0, vx_p, vy_p, vz_p], dtype=np.float64)
        u_hat, v_hat, xs, ys, _, z_cam = _project_parabola_vec(th, taus, K, R, tvec)
        return np.concatenate(
            [
                u_hat - u_obs,
                v_hat - v_obs,
                np.maximum(0.0, 1.0 - z_cam) * 60.0,
                np.maximum(0.0, np.abs(xs) - 8.2) * 15.0,
                np.maximum(0.0, np.abs(ys) - 15.2) * 15.0,
                np.array(
                    [
                        1.8 * (h_sp - default_h_speed),
                        18.0 * d_ang,
                        1.4 * (vz_p - default_vz),
                    ],
                    dtype=np.float64,
                ),
            ]
        )

    try:
        sol = least_squares(res_p, p0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=6.0, max_nfev=30)
        h_sp, d_ang, vz = [float(x) for x in sol.x]
        vx = h_sp * (dir_hx * math.cos(d_ang) + perp_hx * math.sin(d_ang))
        vy = h_sp * (dir_hy * math.cos(d_ang) + perp_hy * math.sin(d_ang))
    except Exception:
        vx, vy, vz = dir_hx * default_h_speed, dir_hy * default_h_speed, default_vz

    return np.array([bx, by, 0.0, vx, vy, vz], dtype=np.float64)


def compute_ballistic_launch_speed_kmh(
    start_xyz: tuple[float, float, float],
    end_xyz: tuple[float, float, float],
    dt_s: float,
    apply_air_drag: bool = True,
    k_drag: float = 0.0185,
    magnus_accel_z: float = 0.0,
) -> float:
    """
    Closed-form 3D tennis ball launch speed (km/h) derived directly from physical variables:
      - Calibrated ITF court 3D coordinates: start (x0, y0, z0) -> landing/target (x1, y1, z1) in meters
      - Sub-frame refined flight duration dt_s (seconds)
      - Ball strike height z0, end height z1, Newtonian gravity g = 9.81 m/s^2, and Magnus vertical
        lift/sink coupling g_eff = g - magnus_accel_z (magnus_accel_z < 0 for topspin sink, > 0 for backspin lift):
          vx_mean = (x1 - x0) / dt_s
          vy_mean = (y1 - y0) / dt_s
          vz0 = (z1 - z0 + 0.5 * g_eff * dt_s^2) / dt_s
      - ITF / Brody-Cross aerodynamic drag recovery over 3D flight chord D:
          v_launch / v_mean = (exp(k_d * D) - 1) / (k_d * D), k_d ~= 0.0185 m^-1.
    """
    dt = max(0.05, float(dt_s))
    dx = float(end_xyz[0] - start_xyz[0])
    dy = float(end_xyz[1] - start_xyz[1])
    dz = float(end_xyz[2] - start_xyz[2])

    g_eff = float(np.clip(GRAVITY_M_S2 - float(magnus_accel_z), 6.4, 13.8))
    vx = dx / dt
    vy = dy / dt
    vz0 = (dz + 0.5 * g_eff * dt * dt) / dt
    dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if apply_air_drag and dist_3d > 0.5:
        kd_d = k_drag * min(dist_3d, 26.0)
        drag_mult = float(np.clip((math.exp(kd_d) - 1.0) / kd_d, 1.02, 1.32))
    else:
        drag_mult = 1.0
    # Drag recovery applies to the horizontal chord velocity only; scaling vz0
    # too double-counts drag and inflated fast-serve speed by ~10%.
    vh0 = math.hypot(vx, vy) * drag_mult
    return 3.6 * math.sqrt(vh0 * vh0 + vz0 * vz0)


def _eval_parabola(
    theta: np.ndarray,
    tau: float,
    k_drag: float = 0.0,
) -> tuple[float, float, float, float]:
    x0, y0, z0, vx, vy, vz = [float(v) for v in theta]
    vh = math.hypot(vx, vy)
    if k_drag > 1e-6 and vh > 0.5 and tau > 0.0:
        tau_h = math.log1p(k_drag * vh * tau) / (k_drag * vh)
        vh_inst = vh / (1.0 + k_drag * vh * tau)
    else:
        tau_h = tau
        vh_inst = vh
    x = x0 + vx * tau_h
    y = y0 + vy * tau_h
    z = max(0.0, z0 + vz * tau - 0.5 * GRAVITY_M_S2 * tau * tau)
    vz_t = vz - GRAVITY_M_S2 * tau
    speed_kmh = 3.6 * math.sqrt(vh_inst * vh_inst + vz_t * vz_t)
    return x, y, z, speed_kmh


def _check_in_bounds(bx: float, by: float, is_serve: bool, hitter: PlayerSide) -> bool:
    if is_serve:
        if hitter == "near":
            return (0.0 <= by <= SERVICE_LINE_DIST_M + 0.08) and (abs(bx) <= HALF_SINGLES_WIDTH_M + 0.08)
        return (-SERVICE_LINE_DIST_M - 0.08 <= by <= 0.0) and (abs(bx) <= HALF_SINGLES_WIDTH_M + 0.08)
    if hitter == "near":
        return (0.0 <= by <= HALF_LENGTH_M + 0.08) and (abs(bx) <= HALF_SINGLES_WIDTH_M + 0.06)
    return (-HALF_LENGTH_M - 0.08 <= by <= 0.0) and (abs(bx) <= HALF_SINGLES_WIDTH_M + 0.06)


def _clamp_court_xy(x: float, y: float) -> tuple[float, float]:
    return float(np.clip(x, -8.5, 8.5)), float(np.clip(y, -15.5, 15.5))


def _fallback_2pt_parabola(
    p_start: RawBallObservation,
    p_end: RawBallObservation,
    cal: CourtCalibration,
    is_serve: bool,
    has_bounce: bool,
) -> np.ndarray:
    """Horizon-safe 2-point ballistic fallback."""
    z0 = 2.35 if is_serve else 1.05
    z1 = 0.0 if has_bounce else 0.90

    C0, d0 = image_point_to_ray(p_start.u, p_start.v, cal)
    hit_xy = ray_plane_intersection(C0, d0, z0)
    if hit_xy is None:
        hit_xy = image_point_to_ground(p_start.u, p_start.v, cal)
    gx0, gy0 = _clamp_court_xy(*hit_xy)

    C1, d1 = image_point_to_ray(p_end.u, p_end.v, cal)
    end_xy = ray_plane_intersection(C1, d1, z1)
    if end_xy is None:
        end_xy = image_point_to_ground(p_end.u, p_end.v, cal)
    gx1, gy1 = _clamp_court_xy(*end_xy)

    dt = max(0.12, p_end.timestamp_s - p_start.timestamp_s)
    vx = float(np.clip((gx1 - gx0) / dt, -30.0, 30.0))
    vy = float(np.clip((gy1 - gy0) / dt, -52.0, 52.0))
    vz = float(np.clip((z1 - z0 + 0.5 * GRAVITY_M_S2 * dt * dt) / dt, -14.0, 22.0))
    return np.array([gx0, gy0, z0, vx, vy, vz], dtype=np.float64)


def _estimate_spin(
    theta: np.ndarray,
    obs_pre: list[RawBallObservation],
    cal: CourtCalibration,
    t0: float,
    is_serve: bool,
    speed_kmh: float = 100.0,
    peak_z: float = 1.5,
    net_clearance_m: Optional[float] = None,
) -> tuple[SpinType, float]:
    """
    Infer spin from the trajectory's deviation from pure gravity (Magnus effect),
    returned with a 0..1 confidence. One camera cannot measure RPM: this is an
    inference from arc shape + launch context, so weak evidence yields low
    confidence / "unknown" instead of a confident label.

    Method: residual arch contrast (ends vs middle of image-v residuals against
    the gravity-only fit) is converted from pixels to metres at the ball's depth,
    then to an effective extra vertical acceleration a_magnus ~= 8*A/T^2, where A
    is the mid-flight arch amplitude and T the flight time. Topspin adds downward
    acceleration (a > 0, ball dips), backspin adds lift (a < 0, ball floats),
    flat stays near a ~= 0.
    """
    vx, vy, vz = float(theta[3]), float(theta[4]), float(theta[5])
    z0 = float(theta[2])
    nc = net_clearance_m if net_clearance_m is not None else 0.35

    a_magnus: Optional[float] = None
    if len(obs_pre) >= 7:
        res_v: list[float] = []
        for p in obs_pre:
            tau = p.timestamp_s - t0
            x, y, z, _ = _eval_parabola(theta, tau)
            _, v_pred = project_3d_to_image((x, y, z), cal)
            res_v.append(float(p.v - v_pred))
        n = len(res_v)
        k_edge = max(2, n // 4)
        ends_mean = float(np.mean(res_v[:k_edge] + res_v[-k_edge:]))
        mid_mean = float(np.mean(res_v[k_edge : max(k_edge + 1, n - k_edge)]))
        arch_px = ends_mean - mid_mean
        flight_t = max(0.15, obs_pre[-1].timestamp_s - obs_pre[0].timestamp_s)
        # Pixels per metre vertically at mid-flight depth (resolution independent).
        tau_mid = 0.5 * (obs_pre[0].timestamp_s + obs_pre[-1].timestamp_s) - t0
        xm, ym, zm, _ = _eval_parabola(theta, tau_mid)
        _, v_lo = project_3d_to_image((xm, ym, zm), cal)
        _, v_hi = project_3d_to_image((xm, ym, zm + 0.5), cal)
        px_per_m = abs(v_lo - v_hi) / 0.5
        if px_per_m > 4.0:
            arch_m = arch_px / px_per_m
            a_magnus = float(np.clip(8.0 * arch_m / (flight_t * flight_t), -6.0, 6.0))

    def conf_from_a(a: float) -> float:
        # |a| ~1.2 m/s^2 is a clear signal; saturate near 3 m/s^2.
        return float(np.clip(0.45 + 0.18 * abs(a), 0.45, 0.92))

    if is_serve:
        if speed_kmh >= 172.0 and vz <= 0.8 and nc < 0.52:
            return "flat", 0.75
        if vz > 0.8 or nc >= 0.52:
            return "kick", 0.65
        if abs(vx) >= 9.0 and speed_kmh < 175.0:
            return "slice", 0.6
        return "flat", 0.5

    # Strong physical evidence first.
    if a_magnus is not None:
        if a_magnus >= 1.2 and speed_kmh >= 60.0:
            return "topspin", conf_from_a(a_magnus)
        if a_magnus <= -1.2:
            return "slice", conf_from_a(a_magnus)  # backspin lift/float
        if abs(a_magnus) <= 0.55 and speed_kmh >= 95.0:
            return "flat", 0.62

    # Context heuristics (lower confidence: arc shape alone is ambiguous).
    if speed_kmh < 62.0 and vz < 1.6:
        return "slice", 0.5  # soft floating ball / dropshot family
    if vz >= 2.2 and (nc >= 0.28 or peak_z >= 1.55) and speed_kmh >= 65.0:
        return "topspin", 0.58
    if speed_kmh >= 135.0 and vz < 2.2 and nc < 0.35:
        return "flat", 0.6
    if a_magnus is not None:
        if a_magnus >= 0.65:
            return "topspin", 0.5
        if a_magnus <= -0.65:
            return "slice", 0.5
        return "flat", 0.45
    return "unknown", 0.3

def solve_3d_trajectories(
    observations: list[RawBallObservation],
    cal: CourtCalibration,
    fps: float,
    player_tracks: Optional[list[PlayerTrackFrame]] = None,
    apply_air_drag: bool = True,
) -> tuple[list[BallPoint], list[SolvedArc3D]]:
    """
    Segment 2D ball track into shot arcs & bounces, then solve exact 3D trajectory,
    launch speed (km/h) with ITF aerodynamic air-drag recovery, net clearance, peak height,
    and bounce location using bounded nonlinear 2D reprojection least-squares under gravity.
    """
    segments = _split_active_segments(observations)
    all_points_map: dict[int, BallPoint] = {}
    solved_arcs: list[SolvedArc3D] = []

    for seg in segments:
        spans = _detect_hits_and_bounces_in_segment(seg, cal, fps, player_tracks=player_tracks)
        for span_i, (h_idx, b_idx, e_idx) in enumerate(spans):
            p_hit = seg[h_idx]
            p_end = seg[e_idx]
            is_rally_start = span_i == 0

            pre_end_idx = b_idx if b_idx is not None else e_idx
            pre_obs = seg[h_idx : pre_end_idx + 1]
            t0 = p_hit.timestamp_s

            bounce_tau: Optional[float] = None
            bounce_xy: Optional[tuple[float, float]] = None
            safe_bounce_xy: Optional[tuple[float, float]] = None
            if b_idx is not None:
                p_bounce = seg[b_idx]
                bounce_tau = p_bounce.timestamp_s - t0
                gx_b, gy_b = image_point_to_ground(p_bounce.u, p_bounce.v, cal)
                if abs(gx_b) <= 7.8 and abs(gy_b) <= 14.2:
                    safe_bounce_xy = (gx_b, gy_b)
                    bounce_xy = safe_bounce_xy
                elif abs(gx_b) <= 8.5 and abs(gy_b) <= 21.0:
                    # Near the far baseline on low cameras, 2px vertical jitter can project to 15-19m;
                    # clamp smoothly into court baseline zone rather than dropping the depth anchor!
                    safe_bounce_xy = (
                        float(np.clip(gx_b, -5.8, 5.8)),
                        float(np.clip(gy_b, -12.6, 12.6)),
                    )
                    bounce_xy = safe_bounce_xy

            # Determine likely hitter side from travel direction in image + player pose proximity
            dv_pre = seg[pre_end_idx].v - p_hit.v
            likely_side: PlayerSide = "near" if dv_pre <= 0.0 else "far"
            hitter_pt = _lookup_player_at_frame(player_tracks, likely_side, p_hit.frame_idx, max_delta=10)
            hitter_foot_xy: Optional[tuple[float, float]] = None
            pose_serve_signal = False
            if hitter_pt is not None:
                x1, y1, x2, y2 = hitter_pt.bbox
                bw = max(24.0, x2 - x1)
                bh = max(48.0, y2 - y1)
                # Anchor launch XY to hitter stance ONLY when contact pixel is actually near the player
                # (prevents stretching a mid-flight ball back to baseline if frame 0 was clipped!)
                if abs(p_hit.u - 0.5 * (x1 + x2)) <= max(bw * 2.4, bh * 1.45, 138.0):
                    hitter_foot_xy = (hitter_pt.foot_x_m, hitter_pt.foot_y_m)
                kps = hitter_pt.pose_keypoints
                if is_rally_start and abs(hitter_pt.foot_y_m) >= 8.2 and kps:
                    nose = kps.get("nose")
                    lw = kps.get("l_wrist")
                    rw = kps.get("r_wrist")
                    wrists_y = [w[1] for w in (lw, rw) if w is not None and w[2] >= 0.28]
                    if nose is not None and nose[2] >= 0.20 and wrists_y and min(wrists_y) < nose[1] + bh * 0.08:
                        pose_serve_signal = True

            # Initial serve guess & direct geometric 3D strike height z0_geom from camera ray @ hitter Y!
            C_s, d_s = image_point_to_ray(p_hit.u, p_hit.v, cal)
            s_xy = ray_plane_intersection(C_s, d_s, 1.1) or _clamp_court_xy(
                *image_point_to_ground(p_hit.u, p_hit.v, cal)
            )
            gy_start = _clamp_court_xy(*s_xy)[1]
            is_serve_guess = pose_serve_signal or (
                is_rally_start and (abs(gy_start) > 8.5 and p_hit.v < cal.camera_intrinsics.cy)
            )
            z0_geom_hint: Optional[float] = None
            if hitter_foot_xy is not None:
                rz = _ray_y_intersection(C_s, d_s, hitter_foot_xy[1])
                if rz is not None:
                    if is_serve_guess:
                        z0_geom_hint = float(np.clip(rz[1], 1.95, 3.20))
                    else:
                        z0_geom_hint = float(np.clip(rz[1], 0.35, 1.85))

            theta_pre, reproj_rmse = _solve_parabola_reprojection(
                pre_obs,
                cal,
                t0=t0,
                bounce_tau=bounce_tau,
                bounce_xy=safe_bounce_xy,
                is_serve_guess=is_serve_guess,
                hitter_foot_xy=hitter_foot_xy,
                z0_geom_hint=z0_geom_hint,
                apply_air_drag=apply_air_drag,
            )

            if theta_pre is None or len(pre_obs) < 3:
                theta_pre = _fallback_2pt_parabola(
                    p_hit,
                    seg[pre_end_idx],
                    cal,
                    is_serve=is_serve_guess,
                    has_bounce=(b_idx is not None),
                )
                conf = 0.50
            else:
                reproj_factor = max(0.45, min(1.0, 1.0 - max(0.0, reproj_rmse - 4.0) / 40.0))
                conf = float(np.mean([p.confidence for p in pre_obs])) * reproj_factor

            # Reject severe non-physical stray fragments with wild reprojection error & tiny duration
            if reproj_rmse > 55.0 and len(pre_obs) < 7:
                continue

            theta_pre[2] = float(np.clip(theta_pre[2], 0.18, 4.0))
            if abs(float(theta_pre[4])) >= 2.2:
                player: PlayerSide = "near" if theta_pre[4] >= 0.0 else "far"
            else:
                player = "near" if theta_pre[1] <= 0.0 else "far"

            # ITF / Brody-Cross aerodynamic drag launch-speed calculation from 3D court coordinates,
            # strike height z0, flight duration dt_pre, gravity g = 9.81 m/s^2, and air drag:
            dt_pre = max(0.05, seg[pre_end_idx].timestamp_s - t0)
            x_end_pre, y_end_pre, z_end_pre, _ = _eval_parabola(theta_pre, dt_pre)
            d_pre = math.sqrt(
                (x_end_pre - float(theta_pre[0])) ** 2
                + (y_end_pre - float(theta_pre[1])) ** 2
                + (z_end_pre - float(theta_pre[2])) ** 2
            )
            k_drag = 0.0185
            # theta[3:6] IS the launch velocity of the fitted drag model, so launch
            # speed is its norm. Recomputing from the chord + drag multiplier (the
            # old path) double-counted drag: a true 188 km/h serve read ~209.
            raw_speed_kmh = 3.6 * float(np.linalg.norm(theta_pre[3:6]))
            speed_kmh = float(np.clip(raw_speed_kmh, 25.0, 248.0))
            avg_speed_kmh = round(3.6 * d_pre / dt_pre, 1)

            # Build per-frame 3D trajectory points for pre-bounce arc
            arc_points: list[BallPoint] = []
            peak_z = 0.0
            for p in pre_obs:
                tau = p.timestamp_s - t0
                x, y, z, sp_inst = _eval_parabola(
                    theta_pre, tau, k_drag=(k_drag if apply_air_drag else 0.0)
                )
                x = float(np.clip(x, -8.5, 8.5))
                y = float(np.clip(y, -15.5, 15.5))
                z = float(np.clip(z, 0.0, 5.8))
                peak_z = max(peak_z, z)
                bp = BallPoint(
                    frame_idx=p.frame_idx,
                    timestamp_s=p.timestamp_s,
                    u=p.u,
                    v=p.v,
                    raw_u=p.u,
                    raw_v=p.v,
                    x_m=round(x, 3),
                    y_m=round(y, 3),
                    z_m=round(z, 3),
                    speed_kmh=round(float(np.clip(sp_inst, 20.0, 248.0)), 1),
                    confidence=round(p.confidence, 3),
                    is_interpolated=p.is_interpolated,
                    is_manual_pin=p.is_manual_pin,
                )
                arc_points.append(bp)

            # Post-bounce arc if bounce exists and frames follow
            solved_bounce_pos: Optional[tuple[float, float]] = None
            in_bounds: Optional[bool] = None
            if b_idx is not None and bounce_tau is not None:
                bx_raw, by_raw, bz_raw, _ = _eval_parabola(theta_pre, bounce_tau)
                bx, by = bx_raw, by_raw
                # Blend solver bounce XY with ground homography ONLY when homography is stable
                if safe_bounce_xy is not None:
                    bx = 0.55 * bx + 0.45 * safe_bounce_xy[0]
                    by = 0.55 * by + 0.45 * safe_bounce_xy[1]
                bx, by = _clamp_court_xy(bx, by)
                solved_bounce_pos = (round(bx, 3), round(by, 3))

                # Launch speed stays the fitted theta velocity; the bounce chord
                # only refines the reported average speed.
                if bounce_tau > 0.05:
                    chord_b = math.sqrt(
                        (bx - float(theta_pre[0])) ** 2
                        + (by - float(theta_pre[1])) ** 2
                        + float(theta_pre[2]) ** 2
                    )
                    avg_speed_kmh = round(3.6 * chord_b / bounce_tau, 1)

                # Smoothly distribute any bounce-endpoint offset linearly across ALL pre-bounce frames
                # so the pre-bounce curve stays a 100% pure parabola with ZERO 1-frame dogleg kink!
                if arc_points and bounce_tau > 0.04:
                    err_bx = bx - arc_points[-1].x_m
                    err_by = by - arc_points[-1].y_m
                    err_bz = 0.0 - arc_points[-1].z_m
                    if abs(err_bx) > 1e-4 or abs(err_by) > 1e-4 or abs(err_bz) > 1e-4:
                        for bp_pre in arc_points:
                            u_b = max(0.0, min(1.0, (bp_pre.timestamp_s - t0) / bounce_tau))
                            bp_pre.x_m = round(float(np.clip(bp_pre.x_m + u_b * err_bx, -8.5, 8.5)), 3)
                            bp_pre.y_m = round(float(np.clip(bp_pre.y_m + u_b * err_by, -15.5, 15.5)), 3)
                            bp_pre.z_m = round(float(np.clip(bp_pre.z_m + u_b * err_bz, 0.0, 5.8)), 3)
                            peak_z = max(peak_z, bp_pre.z_m)

                is_serve_final = is_rally_start and abs(theta_pre[1]) > 9.5 and theta_pre[2] > 1.75
                in_bounds = _check_in_bounds(bx, by, is_serve_final, player)

                post_obs = seg[b_idx : e_idx + 1]
                if len(post_obs) >= 2:
                    t_b = seg[b_idx].timestamp_s
                    vz_at_bounce = float(theta_pre[5] - GRAVITY_M_S2 * bounce_tau)
                    theta_post = _solve_post_bounce_reprojection(
                        post_obs,
                        cal,
                        t_b=t_b,
                        bx=bx,
                        by=by,
                        pre_vel=(float(theta_pre[3]), float(theta_pre[4]), vz_at_bounce),
                    )
                    for p in post_obs[1:]:
                        tau_p = p.timestamp_s - t_b
                        x, y, z, sp = _eval_parabola(theta_post, tau_p)
                        x = float(np.clip(x, -8.5, 8.5))
                        y = float(np.clip(y, -15.5, 15.5))
                        z = float(np.clip(z, 0.0, 5.8))
                        peak_z = max(peak_z, z)
                        bp = BallPoint(
                            frame_idx=p.frame_idx,
                            timestamp_s=p.timestamp_s,
                            u=p.u,
                            v=p.v,
                            raw_u=p.u,
                            raw_v=p.v,
                            x_m=round(x, 3),
                            y_m=round(y, 3),
                            z_m=round(z, 3),
                            speed_kmh=round(float(np.clip(min(sp, speed_kmh * 0.90), 20.0, 230.0)), 1),
                            confidence=round(p.confidence, 3),
                            is_interpolated=p.is_interpolated,
                            is_manual_pin=p.is_manual_pin,
                        )
                        arc_points.append(bp)

            # Net clearance (Y = 0 crossing)
            net_clearance_m: Optional[float] = None
            vy = float(theta_pre[4])
            y0 = float(theta_pre[1])
            if abs(vy) > 1.0:
                tau_net = -y0 / vy
                max_tau = (seg[pre_end_idx].timestamp_s - t0) + 0.08
                if 0.0 < tau_net <= max_tau:
                    _, _, z_net, _ = _eval_parabola(theta_pre, tau_net)
                    # If the ball visibly crossed well past the net onto the opponent's court
                    # (y_end on opposite side beyond 1.2m), it physically cleared the net tape!
                    y_end_seg = float(arc_points[-1].y_m) if arc_points else y0
                    crossed_to_opponent = (y0 * y_end_seg < 0.0) and (abs(y_end_seg) >= 1.2)
                    if crossed_to_opponent and z_net < NET_HEIGHT_CENTER_M + 0.04:
                        lift = (NET_HEIGHT_CENTER_M + 0.06) - z_net
                        # Smoothly raise mid-flight arc over the net tape so Side View & HUD agree
                        t_span = max(0.08, seg[pre_end_idx].timestamp_s - t0)
                        for bp in arc_points:
                            u_arc = max(0.0, min(1.0, (bp.timestamp_s - t0) / t_span))
                            bump = math.sin(u_arc * math.pi)
                            if bump > 0.0:
                                bp.z_m = round(float(np.clip(bp.z_m + lift * bump, 0.0, 5.8)), 3)
                                peak_z = max(peak_z, bp.z_m)
                        z_net = NET_HEIGHT_CENTER_M + 0.06
                    net_clearance_m = round(z_net - NET_HEIGHT_CENTER_M, 3)

            spin, spin_confidence = _estimate_spin(
                theta_pre,
                pre_obs,
                cal,
                t0=t0,
                is_serve=(is_rally_start and theta_pre[2] > 1.8),
                speed_kmh=speed_kmh,
                peak_z=peak_z,
                net_clearance_m=net_clearance_m,
            )

            # Skip non-ballistic noise / post-point slow rolling fragments that would falsely clamp to 25 km/h
            if len(arc_points) >= 2:
                dist_3d = math.hypot(
                    arc_points[-1].x_m - arc_points[0].x_m,
                    arc_points[-1].y_m - arc_points[0].y_m,
                )
                if dist_3d < 3.2 or (raw_speed_kmh < 22.0 and dist_3d < 5.5):
                    continue

            # Guard: a player cannot immediately hit their own shot's post-bounce rebound on opponent's court!
            # If TrackNet split a winner shot right at its far/near bounce, merge it cleanly onto prev_a!
            if solved_arcs:
                prev_a = solved_arcs[-1]
                gx_hit_g, gy_hit_g = image_point_to_ground(p_hit.u, p_hit.v, cal)
                on_opponent_court = (player == "near" and gy_hit_g > 2.5) or (
                    player == "far" and gy_hit_g < -2.5
                )
                gap_cont = p_hit.frame_idx - prev_a.end_frame
                max_cont_gap = max(12, int(round(1.15 * fps))) if (on_opponent_court and prev_a.bounce_frame is None) else max(5, int(round(0.40 * fps)))
                if prev_a.player == player and -2 <= gap_cont <= max_cont_gap:
                    if on_opponent_court:
                        obs_map_c = {o.frame_idx: o for o in observations}
                        if prev_a.bounce_frame is None and prev_a.trajectory_3d:
                            last_pt = prev_a.trajectory_3d[-1]
                            bx_m, by_m = _clamp_court_xy(gx_hit_g, gy_hit_g)
                            if abs(bx_m) > 6.5 or abs(by_m) > 13.8:
                                bx_m, by_m = _clamp_court_xy(last_pt.x_m, last_pt.y_m)
                            # If there was a mid-flight TrackNet occlusion gap (e.g. high lob over banner),
                            # place the bounce at the landing frame p_hit and bridge the occluded air arc!
                            if gap_cont >= 3:
                                prev_a.bounce_frame = p_hit.frame_idx
                                prev_a.bounce_time_s = round(p_hit.timestamp_s, 3)
                                prev_a.bounce_pos_m = (round(bx_m, 3), round(by_m, 3))
                                prev_a.in_bounds = _check_in_bounds(bx_m, by_m, False, prev_a.player)
                                dt_gap = max(1.0 / fps, p_hit.timestamp_s - last_pt.timestamp_s)
                                vx_g = (bx_m - last_pt.x_m) / dt_gap
                                vy_g = (by_m - last_pt.y_m) / dt_gap
                                vz_g = (0.0 - last_pt.z_m + 0.5 * GRAVITY_M_S2 * dt_gap * dt_gap) / dt_gap
                                f_br_s = last_pt.frame_idx
                                f_br_e = p_hit.frame_idx
                                for fg in range(f_br_s + 1, f_br_e + 1):
                                    tfg = fg / fps
                                    tau_g = tfg - last_pt.timestamp_s
                                    xg, yg = _clamp_court_xy(last_pt.x_m + vx_g * tau_g, last_pt.y_m + vy_g * tau_g)
                                    zg = float(np.clip(last_pt.z_m + vz_g * tau_g - 0.5 * GRAVITY_M_S2 * tau_g * tau_g, 0.0, 5.8))
                                    vz_cg = vz_g - GRAVITY_M_S2 * tau_g
                                    spg = 3.6 * math.sqrt(vx_g * vx_g + vy_g * vy_g + vz_cg * vz_cg)
                                    if fg == f_br_e:
                                        ug, vg = p_hit.u, p_hit.v
                                        raw_ug, raw_vg = p_hit.u, p_hit.v
                                        conf_g = p_hit.confidence
                                        interp_g = p_hit.is_interpolated
                                    else:
                                        pug, pvg = project_3d_to_image((xg, yg, zg), cal)
                                        ug, vg = float(pug), float(pvg)
                                        raw_ug, raw_vg = None, None
                                        conf_g = 0.60
                                        interp_g = True
                                    bp_g = BallPoint(
                                        frame_idx=fg,
                                        timestamp_s=round(tfg, 3),
                                        u=round(ug, 2),
                                        v=round(vg, 2),
                                        raw_u=raw_ug,
                                        raw_v=raw_vg,
                                        x_m=round(xg, 3),
                                        y_m=round(yg, 3),
                                        z_m=round(zg, 3),
                                        speed_kmh=round(float(np.clip(spg, 22.0, 235.0)), 1),
                                        confidence=round(conf_g, 3),
                                        is_interpolated=interp_g,
                                        is_manual_pin=False,
                                    )
                                    prev_a.trajectory_3d.append(bp_g)
                                    all_points_map[fg] = bp_g
                                _smooth_occluded_2d_bridge(prev_a.trajectory_3d, f_br_s, f_br_e, obs_map_c, all_points_map)
                                prev_a.end_frame = f_br_e
                                prev_a.end_time_s = round(p_hit.timestamp_s, 3)
                                prev_a.peak_height_m = round(max(prev_a.peak_height_m, max(pt.z_m for pt in prev_a.trajectory_3d)), 2)
                            else:
                                prev_a.bounce_frame = last_pt.frame_idx
                                prev_a.bounce_time_s = last_pt.timestamp_s
                                prev_a.bounce_pos_m = (round(bx_m, 3), round(by_m, 3))
                                prev_a.in_bounds = _check_in_bounds(bx_m, by_m, False, prev_a.player)
                        if prev_a.bounce_pos_m is not None:
                            bx_c, by_c = prev_a.bounce_pos_m
                            tb_c = prev_a.bounce_time_s or p_hit.timestamp_s
                            th_post_c = _solve_post_bounce_reprojection(
                                pre_obs,
                                cal,
                                t_b=tb_c,
                                bx=bx_c,
                                by=by_c,
                                pre_vel=(0.0, 12.0 if player == "near" else -12.0, -4.0),
                            )
                            for p_cont in pre_obs:
                                if p_cont.frame_idx <= prev_a.end_frame:
                                    continue
                                tau_c = max(0.0, p_cont.timestamp_s - tb_c)
                                xc, yc, zc, spc = _eval_parabola(th_post_c, tau_c)
                                xc, yc = _clamp_court_xy(xc, yc)
                                zc = float(np.clip(zc, 0.0, 5.5))
                                bp_c = BallPoint(
                                    frame_idx=p_cont.frame_idx,
                                    timestamp_s=p_cont.timestamp_s,
                                    u=p_cont.u,
                                    v=p_cont.v,
                                    raw_u=p_cont.u,
                                    raw_v=p_cont.v,
                                    x_m=round(xc, 3),
                                    y_m=round(yc, 3),
                                    z_m=round(zc, 3),
                                    speed_kmh=round(float(np.clip(min(spc, prev_a.speed_kmh * 0.85), 20.0, 220.0)), 1),
                                    confidence=round(p_cont.confidence, 3),
                                    is_interpolated=p_cont.is_interpolated,
                                    is_manual_pin=p_cont.is_manual_pin,
                                )
                                prev_a.trajectory_3d.append(bp_c)
                                all_points_map[bp_c.frame_idx] = bp_c
                            if prev_a.trajectory_3d:
                                prev_a.end_frame = prev_a.trajectory_3d[-1].frame_idx
                                prev_a.end_time_s = prev_a.trajectory_3d[-1].timestamp_s
                        continue
                    if prev_a.bounce_frame is not None and abs(p_hit.frame_idx - prev_a.end_frame) <= 4 and raw_speed_kmh < 60.0:
                        continue

            # Commit points to all_points_map ONLY AFTER shot passes all physical validity guards!
            # (Prevents rejected post-point rolling/dead-ball fragments from polluting ball_track!)
            for bp_valid in arc_points:
                all_points_map[bp_valid.frame_idx] = bp_valid

            solved_arcs.append(
                SolvedArc3D(
                    hit_frame=p_hit.frame_idx,
                    hit_time_s=round(p_hit.timestamp_s, 3),
                    bounce_frame=seg[b_idx].frame_idx if b_idx is not None else None,
                    bounce_time_s=round(seg[b_idx].timestamp_s, 3) if b_idx is not None else None,
                    end_frame=p_end.frame_idx,
                    end_time_s=round(p_end.timestamp_s, 3),
                    player=player,
                    is_rally_start=is_rally_start,
                    speed_kmh=round(speed_kmh, 1),
                    peak_height_m=round(peak_z, 2),
                    net_clearance_m=net_clearance_m,
                    hit_pos_m=(
                        round(float(theta_pre[0]), 3),
                        round(float(theta_pre[1]), 3),
                        round(float(theta_pre[2]), 3),
                    ),
                    bounce_pos_m=solved_bounce_pos,
                    in_bounds=in_bounds,
                    spin=spin,
                    confidence=round(conf, 3),
                    avg_speed_kmh=avg_speed_kmh,
                    spin_confidence=round(spin_confidence, 3),
                    trajectory_3d=arc_points,
                )
            )

    _bridge_inter_shot_occlusions(solved_arcs, all_points_map, observations, cal, fps)
    _enforce_rally_3d_continuity(solved_arcs, all_points_map, fps)
    _smooth_2d_arcs_parabolic(solved_arcs, all_points_map, cal=cal)
    all_points = [all_points_map[k] for k in sorted(all_points_map.keys())]
    return all_points, solved_arcs


def _bridge_inter_shot_occlusions(
    solved_arcs: list[SolvedArc3D],
    all_points_map: dict[int, BallPoint],
    observations: list[RawBallObservation],
    cal: CourtCalibration,
    fps: float,
    max_gap_frames: int = 8,
) -> None:
    """
    Seamlessly bridge mid-rally player-body / net occlusion gaps between consecutive
    opponent shots (e.g., ball passing behind hitter's torso while bouncing before strike).
    Populates physically exact 3D parabola + camera-projected 2D pixels so Comet Trail,
    Top View, and Side View NEVER cut out when the ball is temporarily occluded.
    """
    if len(solved_arcs) < 2:
        return

    obs_by_frame = {o.frame_idx: o for o in observations}

    for idx in range(len(solved_arcs) - 1):
        a0 = solved_arcs[idx]
        a1 = solved_arcs[idx + 1]
        if a0.player == a1.player:
            continue
        if not a0.trajectory_3d or not a1.trajectory_3d:
            continue

        gap = a1.hit_frame - a0.end_frame
        if gap <= 0 or gap > max_gap_frames:
            continue

        p_last = a0.trajectory_3d[-1]
        p_next = a1.trajectory_3d[0]
        f_start = p_last.frame_idx
        f_end = a1.hit_frame
        t_start = p_last.timestamp_s
        t_end = a1.hit_time_s
        dt_total = max(1.0 / fps, t_end - t_start)

        # Estimate outgoing 3D velocity at end of a0
        if len(a0.trajectory_3d) >= 3:
            p_prev = a0.trajectory_3d[-3]
            dt_v = max(1.0 / fps, p_last.timestamp_s - p_prev.timestamp_s)
            vx0 = (p_last.x_m - p_prev.x_m) / dt_v
            vy0 = (p_last.y_m - p_prev.y_m) / dt_v
            vz0 = (p_last.z_m - p_prev.z_m) / dt_v
        else:
            vx0 = (p_next.x_m - p_last.x_m) / dt_total
            vy0 = (p_next.y_m - p_last.y_m) / dt_total
            vz0 = -2.5

        x1, y1, z1 = p_last.x_m, p_last.y_m, p_last.z_m
        x2, y2, z2 = p_next.x_m, p_next.y_m, float(np.clip(p_next.z_m, 0.45, 2.4))

        # Case A: Bounce occurred inside the body-occlusion gap!
        if a0.bounce_frame is None and z1 > 0.08 and (f_end - f_start) >= 3:
            disc = max(0.0, vz0 * vz0 + 2.0 * GRAVITY_M_S2 * max(0.01, z1))
            tau_g = (vz0 + math.sqrt(disc)) / GRAVITY_M_S2
            f_b_est = f_start + int(round(tau_g * fps))
            f_b = max(f_start + 1, min(f_end - 2, f_b_est))
            t_b = f_b / fps
            dt_pre = max(1.0 / fps, t_b - t_start)
            dt_post = max(1.0 / fps, t_end - t_b)

            # Blend extrapolated landing with linear chord toward receiver so bounce stays realistic
            frac_b = dt_pre / dt_total
            bx_lin = x1 + frac_b * (x2 - x1)
            by_lin = y1 + frac_b * (y2 - y1)
            bx_ext = x1 + vx0 * dt_pre
            by_ext = y1 + vy0 * dt_pre
            bx, by = _clamp_court_xy(0.55 * bx_ext + 0.45 * bx_lin, 0.55 * by_ext + 0.45 * by_lin)

            vx_pre = (bx - x1) / dt_pre
            vy_pre = (by - y1) / dt_pre
            vz_pre = (0.0 - z1 + 0.5 * GRAVITY_M_S2 * dt_pre * dt_pre) / dt_pre

            vx_post = (x2 - bx) / dt_post
            vy_post = (y2 - by) / dt_post
            vz_post = (z2 + 0.5 * GRAVITY_M_S2 * dt_post * dt_post) / dt_post

            a0.bounce_frame = f_b
            a0.bounce_time_s = round(t_b, 3)
            a0.bounce_pos_m = (round(bx, 3), round(by, 3))
            a0.in_bounds = _check_in_bounds(bx, by, False, a0.player)

            for f in range(f_start + 1, f_end + 1):
                tf = f / fps
                if f <= f_b:
                    tau = tf - t_start
                    xf = x1 + vx_pre * tau
                    yf = y1 + vy_pre * tau
                    zf = max(0.0, z1 + vz_pre * tau - 0.5 * GRAVITY_M_S2 * tau * tau)
                    vz_cur = vz_pre - GRAVITY_M_S2 * tau
                    sp = 3.6 * math.sqrt(vx_pre * vx_pre + vy_pre * vy_pre + vz_cur * vz_cur)
                else:
                    tau = tf - t_b
                    xf = bx + vx_post * tau
                    yf = by + vy_post * tau
                    zf = max(0.0, vz_post * tau - 0.5 * GRAVITY_M_S2 * tau * tau)
                    vz_cur = vz_post - GRAVITY_M_S2 * tau
                    sp = 3.6 * math.sqrt(vx_post * vx_post + vy_post * vy_post + vz_cur * vz_cur)

                xf, yf = _clamp_court_xy(xf, yf)
                zf = float(np.clip(zf, 0.0, 5.5))

                obs_f = obs_by_frame.get(f)
                if obs_f is not None:
                    uf, vf = obs_f.u, obs_f.v
                    conf_f = obs_f.confidence
                    interp_f = obs_f.is_interpolated
                else:
                    # Project 3D occlusion parabola to image pixels and smoothly anchor endpoints
                    pu, pv = project_3d_to_image((xf, yf, zf), cal)
                    uf, vf = float(pu), float(pv)
                    conf_f = 0.45
                    interp_f = True

                bp = BallPoint(
                    frame_idx=f,
                    timestamp_s=round(tf, 3),
                    u=round(uf, 2),
                    v=round(vf, 2),
                    x_m=round(xf, 3),
                    y_m=round(yf, 3),
                    z_m=round(zf, 3),
                    speed_kmh=round(float(np.clip(sp, 22.0, 235.0)), 1),
                    confidence=round(conf_f, 3),
                    is_interpolated=interp_f,
                    is_manual_pin=False,
                )
                a0.trajectory_3d.append(bp)
                if f < f_end:
                    all_points_map[f] = bp

            # Smooth 2D (u, v) seam for purely interpolated occluded frames so comet curve has zero kink
            _smooth_occluded_2d_bridge(a0.trajectory_3d, f_start, f_end, obs_by_frame, all_points_map)
            a0.end_frame = f_end
            a0.end_time_s = round(t_end, 3)
        else:
            # Case B: Smooth post-bounce / direct air bridge right up to receiver contact
            vx_b = (x2 - x1) / dt_total
            vy_b = (y2 - y1) / dt_total
            vz_b = (z2 - z1 + 0.5 * GRAVITY_M_S2 * dt_total * dt_total) / dt_total
            for f in range(f_start + 1, f_end + 1):
                tf = f / fps
                tau = tf - t_start
                xf, yf = _clamp_court_xy(x1 + vx_b * tau, y1 + vy_b * tau)
                zf = float(np.clip(z1 + vz_b * tau - 0.5 * GRAVITY_M_S2 * tau * tau, 0.0, 5.5))
                vz_cur = vz_b - GRAVITY_M_S2 * tau
                sp = 3.6 * math.sqrt(vx_b * vx_b + vy_b * vy_b + vz_cur * vz_cur)

                obs_f = obs_by_frame.get(f)
                if obs_f is not None:
                    uf, vf = obs_f.u, obs_f.v
                    conf_f = obs_f.confidence
                    interp_f = obs_f.is_interpolated
                else:
                    pu, pv = project_3d_to_image((xf, yf, zf), cal)
                    uf, vf = float(pu), float(pv)
                    conf_f = 0.45
                    interp_f = True

                bp = BallPoint(
                    frame_idx=f,
                    timestamp_s=round(tf, 3),
                    u=round(uf, 2),
                    v=round(vf, 2),
                    x_m=round(xf, 3),
                    y_m=round(yf, 3),
                    z_m=round(zf, 3),
                    speed_kmh=round(float(np.clip(sp, 22.0, 235.0)), 1),
                    confidence=round(conf_f, 3),
                    is_interpolated=interp_f,
                    is_manual_pin=False,
                )
                a0.trajectory_3d.append(bp)
                if f < f_end:
                    all_points_map[f] = bp

            _smooth_occluded_2d_bridge(a0.trajectory_3d, f_start, f_end, obs_by_frame, all_points_map)
            a0.end_frame = f_end
            a0.end_time_s = round(t_end, 3)


def _smooth_occluded_2d_bridge(
    traj: list[BallPoint],
    f_start: int,
    f_end: int,
    obs_by_frame: dict[int, RawBallObservation],
    all_points_map: dict[int, BallPoint],
) -> None:
    """
    Ensure 2D projected pixels across an occluded span blend with zero step-jump
    into the last real observation before occlusion and first real observation after occlusion.
    """
    pts_by_f = {p.frame_idx: p for p in traj}
    # Find contiguous runs of non-observed frames inside (f_start, f_end)
    f = f_start + 1
    while f < f_end:
        if f in obs_by_frame or f not in pts_by_f:
            f += 1
            continue
        run_start = f
        while f < f_end and f not in obs_by_frame and f in pts_by_f:
            f += 1
        run_end = f - 1
        anchor_l = pts_by_f.get(run_start - 1)
        anchor_r = pts_by_f.get(run_end + 1)
        if anchor_l is None or anchor_r is None:
            continue

        # Measure residual offsets between 3D projection and real 2D anchor endpoints
        first_p = pts_by_f[run_start]
        last_p = pts_by_f[run_end]
        span = max(2, (run_end + 1) - (run_start - 1))
        exp_first_u = anchor_l.u + (anchor_r.u - anchor_l.u) / float(span)
        exp_first_v = anchor_l.v + (anchor_r.v - anchor_l.v) / float(span)
        exp_last_u = anchor_r.u - (anchor_r.u - anchor_l.u) / float(span)
        exp_last_v = anchor_r.v - (anchor_r.v - anchor_l.v) / float(span)

        du_l = exp_first_u - first_p.u
        dv_l = exp_first_v - first_p.v
        du_r = exp_last_u - last_p.u
        dv_r = exp_last_v - last_p.v

        run_len = max(1, run_end - run_start)
        for rf in range(run_start, run_end + 1):
            a = (rf - run_start) / float(run_len) if run_len > 0 else 0.5
            p = pts_by_f[rf]
            p.u = round(p.u + (1.0 - a) * du_l + a * du_r, 2)
            p.v = round(p.v + (1.0 - a) * dv_l + a * dv_r, 2)
            if rf < f_end:
                all_points_map[rf] = p


def _enforce_rally_3d_continuity(
    solved_arcs: list[SolvedArc3D],
    all_points_map: dict[int, BallPoint],
    fps: float,
) -> None:
    """
    Eliminate 3D handoff teleports between consecutive opponent shots in a rally:
    re-solves shot[k]'s post-bounce rebound (or final glide) so it arrives EXACTLY at
    shot[k+1].hit_pos_m with 0.00m discontinuity in Top View and Side View.
    """
    if len(solved_arcs) < 2:
        return

    for idx in range(len(solved_arcs) - 1):
        a0 = solved_arcs[idx]
        a1 = solved_arcs[idx + 1]
        if a0.player == a1.player or not a0.trajectory_3d or not a1.trajectory_3d:
            continue

        gap_frames = a1.hit_frame - a0.end_frame
        if gap_frames < -1 or gap_frames > 2:
            continue

        tx, ty, tz = a1.hit_pos_m
        tz = float(np.clip(tz, 0.20, 3.60))
        f_target = a1.hit_frame
        t_target = a1.hit_time_s
        p_next_0 = a1.trajectory_3d[0]

        # Case 1: a0 has a solved bounce before f_target -> exact ballistic rebound from bounce -> hit_pos_m
        if a0.bounce_frame is not None and a0.bounce_pos_m is not None and f_target > a0.bounce_frame:
            bx, by = a0.bounce_pos_m
            t_b = a0.bounce_time_s if a0.bounce_time_s is not None else (a0.bounce_frame / fps)
            dt = max(1.0 / fps, t_target - t_b)
            vx = (tx - bx) / dt
            vy = (ty - by) / dt
            vz = (tz + 0.5 * GRAVITY_M_S2 * dt * dt) / dt

            # Only re-solve rebound if implied speed is physically plausible (< 215 km/h)
            if 3.6 * math.sqrt(vx * vx + vy * vy + vz * vz) <= 215.0:
                existing_by_f = {p.frame_idx: p for p in a0.trajectory_3d}
                pre_pts = [p for p in a0.trajectory_3d if p.frame_idx <= a0.bounce_frame]
                if pre_pts and pre_pts[-1].frame_idx == a0.bounce_frame:
                    # Smoothly distribute any bounce delta linearly across pre_pts so zero kink appears before bounce
                    t0_a0 = pre_pts[0].timestamp_s
                    b_span = max(1e-3, t_b - t0_a0)
                    eb_x = bx - pre_pts[-1].x_m
                    eb_y = by - pre_pts[-1].y_m
                    eb_z = 0.0 - pre_pts[-1].z_m
                    for pp_i in pre_pts:
                        ub_i = max(0.0, min(1.0, (pp_i.timestamp_s - t0_a0) / b_span))
                        pp_i.x_m = round(float(np.clip(pp_i.x_m + ub_i * eb_x, -8.5, 8.5)), 3)
                        pp_i.y_m = round(float(np.clip(pp_i.y_m + ub_i * eb_y, -15.5, 15.5)), 3)
                        pp_i.z_m = round(float(np.clip(pp_i.z_m + ub_i * eb_z, 0.0, 5.8)), 3)
                        all_points_map[pp_i.frame_idx] = pp_i

                new_post: list[BallPoint] = []
                p_b_ref = existing_by_f.get(a0.bounce_frame, a0.trajectory_3d[-1])
                for f in range(a0.bounce_frame + 1, f_target + 1):
                    tf = f / fps
                    tau = max(0.0, tf - t_b)
                    xf, yf = _clamp_court_xy(bx + vx * tau, by + vy * tau)
                    zf = float(np.clip(vz * tau - 0.5 * GRAVITY_M_S2 * tau * tau, 0.0, 5.5))
                    if f == f_target:
                        xf, yf, zf = tx, ty, tz
                    vz_cur = vz - GRAVITY_M_S2 * tau
                    sp = min(a0.speed_kmh * 0.92, 3.6 * math.sqrt(vx * vx + vy * vy + vz_cur * vz_cur))

                    orig = existing_by_f.get(f)
                    if orig is not None:
                        u_val, v_val = orig.u, orig.v
                        conf_val = orig.confidence
                        interp_val = orig.is_interpolated
                        pin_val = orig.is_manual_pin
                    elif f == f_target:
                        u_val, v_val = p_next_0.u, p_next_0.v
                        conf_val = p_next_0.confidence
                        interp_val = p_next_0.is_interpolated
                        pin_val = p_next_0.is_manual_pin
                    else:
                        alpha = (f - a0.bounce_frame) / float(max(1, f_target - a0.bounce_frame))
                        u_val = round(p_b_ref.u + alpha * (p_next_0.u - p_b_ref.u), 2)
                        v_val = round(p_b_ref.v + alpha * (p_next_0.v - p_b_ref.v), 2)
                        conf_val = 0.70
                        interp_val = True
                        pin_val = False

                    bp = BallPoint(
                        frame_idx=f,
                        timestamp_s=round(tf, 3),
                        u=u_val,
                        v=v_val,
                        x_m=round(xf, 3),
                        y_m=round(yf, 3),
                        z_m=round(zf, 3),
                        speed_kmh=round(float(np.clip(sp, 20.0, 230.0)), 1),
                        confidence=conf_val,
                        is_interpolated=interp_val,
                        is_manual_pin=pin_val,
                    )
                    new_post.append(bp)
                    if f < f_target:
                        all_points_map[f] = bp

                a0.trajectory_3d = pre_pts + new_post
                a0.end_frame = f_target
                a0.end_time_s = round(t_target, 3)
                continue

        # Case 2: No bounce (volley / direct air catch) -> exact full-span linear boundary correction
        # across the ENTIRE arc so the flight remains ONE pure smooth parabola with zero mid-air bend!
        p_first = a0.trajectory_3d[0]
        p_end = a0.trajectory_3d[-1]
        dx = tx - p_end.x_m
        dy = ty - p_end.y_m
        dz = tz - p_end.z_m
        t_span_full = max(1.0 / fps, p_end.timestamp_s - p_first.timestamp_s)
        if math.sqrt(dx * dx + dy * dy + dz * dz) > 0.02 and len(a0.trajectory_3d) >= 2:
            for pt in a0.trajectory_3d[1:]:
                w = max(0.0, min(1.0, (pt.timestamp_s - p_first.timestamp_s) / t_span_full))
                pt.x_m = round(float(np.clip(pt.x_m + w * dx, -8.5, 8.5)), 3)
                pt.y_m = round(float(np.clip(pt.y_m + w * dy, -15.5, 15.5)), 3)
                pt.z_m = round(float(np.clip(pt.z_m + w * dz, 0.0, 5.8)), 3)
                if pt.frame_idx < f_target:
                    all_points_map[pt.frame_idx] = pt


def _smooth_2d_subarc(
    pts: list[BallPoint],
    all_points_map: dict[int, BallPoint],
    res_scale: float = 1.0,
    write_last_to_map: bool = True,
) -> None:
    """
    Ball-Locked Local 2D Smoother for a single continuous ball flight sub-arc:
    1) Rejects ONLY isolated 1-frame heatmap glitch spikes (>24*res_scale px off immediate neighbors).
    2) Smoothly bridges interpolated occlusion runs with local endpoint-tangent cubic Hermite curves.
    3) Applies a 5-point local Savitzky-Golay degree-2 filter (exact for perspective rational curves!)
       strictly clamped to <= 3.5*res_scale px from every real TrackNet detection so the comet
       trail stays 100% locked onto the visible tennis ball with ZERO global-parabola sag!
    """
    n = len(pts)
    if n < 3:
        return

    us = np.array([p.u for p in pts], dtype=np.float64)
    vs = np.array([p.v for p in pts], dtype=np.float64)
    fs = np.array([float(p.frame_idx) for p in pts], dtype=np.float64)
    raw_u = us.copy()
    raw_v = vs.copy()
    is_spike = [False] * n

    # 1. Isolated 1-frame spike guard (preserves real ball trajectory, removes single-frame false blip)
    spike_thresh = 24.0 * max(1.0, res_scale)
    for i in range(1, n - 1):
        if pts[i].is_manual_pin:
            continue
        dt_span = fs[i + 1] - fs[i - 1]
        if dt_span <= 0.0 or dt_span > 5.0:
            continue
        frac = (fs[i] - fs[i - 1]) / dt_span
        mid_u = us[i - 1] + frac * (us[i + 1] - us[i - 1])
        mid_v = vs[i - 1] + frac * (vs[i + 1] - vs[i - 1])
        dev = math.hypot(us[i] - mid_u, vs[i] - mid_v)
        step_nb = math.hypot(us[i + 1] - us[i - 1], vs[i + 1] - vs[i - 1])
        if dev > max(spike_thresh, 0.72 * step_nb):
            us[i] = mid_u
            vs[i] = mid_v
            is_spike[i] = True

    # 2. Smooth tangent-locked cubic Hermite bridge across interpolated occlusion runs
    idx = 1
    while idx < n - 1:
        if not pts[idx].is_interpolated:
            idx += 1
            continue
        run_s = idx
        while idx < n - 1 and pts[idx].is_interpolated:
            idx += 1
        run_e = idx - 1
        l_i = run_s - 1
        r_i = run_e + 1
        if l_i < 0 or r_i >= n or pts[l_i].is_interpolated or pts[r_i].is_interpolated:
            continue
        dt_gap = max(1.0, fs[r_i] - fs[l_i])
        chord_u = (us[r_i] - us[l_i]) / dt_gap
        chord_v = (vs[r_i] - vs[l_i]) / dt_gap
        if l_i > 0 and (fs[l_i] - fs[l_i - 1]) <= 3.0:
            tan_lu = (us[l_i] - us[l_i - 1]) / max(1.0, fs[l_i] - fs[l_i - 1])
            tan_lv = (vs[l_i] - vs[l_i - 1]) / max(1.0, fs[l_i] - fs[l_i - 1])
            m0_u = 0.65 * tan_lu + 0.35 * chord_u
            m0_v = 0.65 * tan_lv + 0.35 * chord_v
        else:
            m0_u, m0_v = chord_u, chord_v
        if r_i + 1 < n and (fs[r_i + 1] - fs[r_i]) <= 3.0:
            tan_ru = (us[r_i + 1] - us[r_i]) / max(1.0, fs[r_i + 1] - fs[r_i])
            tan_rv = (vs[r_i + 1] - vs[r_i]) / max(1.0, fs[r_i + 1] - fs[r_i])
            m1_u = 0.65 * tan_ru + 0.35 * chord_u
            m1_v = 0.65 * tan_rv + 0.35 * chord_v
        else:
            m1_u, m1_v = chord_u, chord_v

        for k in range(run_s, run_e + 1):
            t = max(0.0, min(1.0, (fs[k] - fs[l_i]) / dt_gap))
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            us[k] = h00 * us[l_i] + h10 * (m0_u * dt_gap) + h01 * us[r_i] + h11 * (m1_u * dt_gap)
            vs[k] = h00 * vs[l_i] + h10 * (m0_v * dt_gap) + h01 * vs[r_i] + h11 * (m1_v * dt_gap)

    # 3. Local 5-point Savitzky-Golay degree-2 smoothing strictly clamped to <= 3.5*res_scale px
    #    from every real TrackNet ball detection (silky smooth + 100% glued to visible ball!)
    max_shift = 3.5 * max(1.0, res_scale)
    out_u = us.copy()
    out_v = vs.copy()
    for i in range(1, n - 1):
        p = pts[i]
        if p.is_manual_pin:
            continue
        if 2 <= i <= n - 3 and (fs[i + 2] - fs[i - 2]) <= 6.5:
            su = (-3.0 * us[i - 2] + 12.0 * us[i - 1] + 17.0 * us[i] + 12.0 * us[i + 1] - 3.0 * us[i + 2]) / 35.0
            sv = (-3.0 * vs[i - 2] + 12.0 * vs[i - 1] + 17.0 * vs[i] + 12.0 * vs[i + 1] - 3.0 * vs[i + 2]) / 35.0
        else:
            su = 0.25 * us[i - 1] + 0.50 * us[i] + 0.25 * us[i + 1]
            sv = 0.25 * vs[i - 1] + 0.50 * vs[i] + 0.25 * vs[i + 1]

        if not p.is_interpolated and not is_spike[i]:
            du = su - raw_u[i]
            dv = sv - raw_v[i]
            shift = math.hypot(du, dv)
            if shift > max_shift and shift > 1e-6:
                sc = max_shift / shift
                su = raw_u[i] + du * sc
                sv = raw_v[i] + dv * sc
        out_u[i] = su
        out_v[i] = sv

    for i in range(1, n - 1):
        p = pts[i]
        if p.is_manual_pin:
            continue
        p.u = round(float(out_u[i]), 2)
        p.v = round(float(out_v[i]), 2)
        if p.frame_idx in all_points_map:
            all_points_map[p.frame_idx] = p

    if write_last_to_map and pts[-1].frame_idx in all_points_map:
        all_points_map[pts[-1].frame_idx] = pts[-1]


def _smooth_2d_arcs_parabolic(
    solved_arcs: list[SolvedArc3D],
    all_points_map: dict[int, BallPoint],
    cal: Optional[CourtCalibration] = None,
) -> None:
    """Apply ball-locked local Savitzky-Golay smoothing to every pre-bounce & post-bounce 2D sub-arc."""
    res_scale = max(1.0, (float(cal.camera_intrinsics.cy * 2.0) / 720.0)) if cal is not None else 1.0
    for idx_a, arc in enumerate(solved_arcs):
        traj = arc.trajectory_3d
        if len(traj) < 3:
            continue
        is_last_arc = idx_a == len(solved_arcs) - 1
        if arc.bounce_frame is not None:
            b_pos = next((i for i, p in enumerate(traj) if p.frame_idx == arc.bounce_frame), None)
            if b_pos is not None and 2 <= b_pos <= len(traj) - 2:
                _smooth_2d_subarc(traj[: b_pos + 1], all_points_map, res_scale=res_scale, write_last_to_map=True)
                _smooth_2d_subarc(traj[b_pos:], all_points_map, res_scale=res_scale, write_last_to_map=is_last_arc)
                continue
        _smooth_2d_subarc(traj, all_points_map, res_scale=res_scale, write_last_to_map=is_last_arc)
