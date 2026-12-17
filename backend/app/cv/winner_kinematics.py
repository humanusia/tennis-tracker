from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.cv.court_geometry import project_3d_to_image
from app.schemas.models import CourtCalibration, Handedness, PlayerTrackFrame, ShotEvent

IMPACT_PHASE = 0.42

BONE_CONNECTIONS: list[tuple[str, str]] = [
    ("pelvis", "spine"),
    ("spine", "chest"),
    ("chest", "neck"),
    ("neck", "head"),
    ("chest", "l_shoulder"),
    ("l_shoulder", "l_elbow"),
    ("l_elbow", "l_wrist"),
    ("chest", "r_shoulder"),
    ("r_shoulder", "r_elbow"),
    ("r_elbow", "r_wrist"),
    ("pelvis", "l_hip"),
    ("l_hip", "l_knee"),
    ("l_knee", "l_ankle"),
    ("pelvis", "r_hip"),
    ("r_hip", "r_knee"),
    ("r_knee", "r_ankle"),
]


@dataclass
class MannequinPose3D:
    joints: dict[str, tuple[float, float, float]]
    racket_butt: tuple[float, float, float]
    racket_throat: tuple[float, float, float]
    racket_throat_left: tuple[float, float, float]
    racket_throat_right: tuple[float, float, float]
    racket_hoop: list[tuple[float, float, float]]
    racket_dir: tuple[float, float, float]
    racket_hoop_u: tuple[float, float, float]
    sweetspot: tuple[float, float, float]
    dominant_side: str  # "r" or "l"
    facing_dir_y: float  # +1.0 (near court facing +Y net) or -1.0 (far court facing -Y net)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(t: float) -> float:
    x = _clamp(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ease_out_cubic(t: float) -> float:
    x = _clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - x) ** 3


def _lerp_vec(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + (b - a) * _clamp(t, 0.0, 1.0)


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return v / n


def _solve_arm_ik(
    shoulder: np.ndarray,
    target_wrist: np.ndarray,
    upper_len: float,
    lower_len: float,
    bend_hint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical 2-bone IK returning (elbow/knee, clamped_wrist/ankle)."""
    diff = target_wrist - shoulder
    dist = float(np.linalg.norm(diff))
    max_reach = upper_len + lower_len - 0.012
    min_reach = abs(upper_len - lower_len) + 0.04
    if dist < 1e-6:
        dir_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        dist = min_reach
    else:
        dir_v = diff / dist
        dist = max(min_reach, min(max_reach, dist))

    wrist = shoulder + dir_v * dist
    cos_a = (upper_len * upper_len + dist * dist - lower_len * lower_len) / (2.0 * upper_len * dist)
    cos_a = max(-0.999, min(0.999, cos_a))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    perp = bend_hint - np.dot(bend_hint, dir_v) * dir_v
    if float(np.linalg.norm(perp)) < 1e-5:
        perp = np.cross(dir_v, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        if float(np.linalg.norm(perp)) < 1e-5:
            perp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    perp = _norm(perp)

    elbow = shoulder + (dir_v * cos_a + perp * sin_a) * upper_len
    return elbow, wrist


def resolve_effective_hit_pos(
    shot: ShotEvent,
    player_tracks: list[PlayerTrackFrame],
) -> tuple[float, float, float]:
    hx, hy, hz = shot.hit_pos_m
    hz = float(np.clip(hz, 0.35, 3.2))

    on_correct_side = (shot.player == "near" and hy <= -0.6) or (shot.player == "far" and hy >= 0.6)
    if on_correct_side:
        return float(np.clip(hx, -6.2, 6.2)), float(np.clip(hy, -13.2, 13.2)), hz

    near_tracks = [
        t for t in player_tracks
        if t.side == shot.player and abs(t.frame_idx - shot.hit_frame) <= 15
    ]
    if near_tracks:
        best = min(near_tracks, key=lambda t: abs(t.frame_idx - shot.hit_frame))
        if (shot.player == "near" and best.foot_y_m <= -0.8) or (shot.player == "far" and best.foot_y_m >= 0.8):
            return float(np.clip(best.foot_x_m, -5.8, 5.8)), float(np.clip(best.foot_y_m, -12.8, 12.8)), hz

    if shot.shot_type == "volley":
        default_y = -3.4 if shot.player == "near" else 3.4
    elif shot.shot_type == "serve":
        default_y = -11.8 if shot.player == "near" else 11.8
    else:
        default_y = -10.5 if shot.player == "near" else 10.5
    return float(np.clip(hx, -5.2, 5.2)), default_y, hz


def resolve_player_anchor_xy(
    shot: ShotEvent,
    player_tracks: list[PlayerTrackFrame],
    handedness: Handedness,
) -> tuple[float, float]:
    hx, hy, _ = resolve_effective_hit_pos(shot, player_tracks)
    dir_y = 1.0 if hy <= 0.0 else -1.0
    dom_sign = 1.0 if handedness == "right" else -1.0

    near_tracks = [
        t for t in player_tracks
        if t.side == shot.player and abs(t.frame_idx - shot.hit_frame) <= 12
    ]
    if near_tracks:
        best = min(near_tracks, key=lambda t: abs(t.frame_idx - shot.hit_frame))
        same_half = (dir_y > 0 and best.foot_y_m <= -0.9) or (dir_y < 0 and best.foot_y_m >= 0.9)
        if same_half and math.hypot(best.foot_x_m - hx, best.foot_y_m - hy) <= 2.8:
            return float(np.clip(best.foot_x_m, -6.2, 6.2)), float(best.foot_y_m)

    lat = -0.56 * dir_y * dom_sign
    y_off = -0.34 * dir_y
    if shot.shot_type in ("serve", "overhead"):
        lat = -0.14 * dir_y * dom_sign
        y_off = -0.22 * dir_y
    elif shot.shot_type == "backhand":
        lat = 0.56 * dir_y * dom_sign

    ideal_x = float(np.clip(hx + lat, -6.2, 6.2))
    ideal_y = float(np.clip(hy + y_off, -13.5, -1.0)) if dir_y > 0 else float(np.clip(hy + y_off, 1.0, 13.5))
    return ideal_x, ideal_y


def get_winner_callout_label(shot: ShotEvent) -> str:
    """Return clean broadcast winner callout label (e.g. 'FOREHAND WINNER!', 'DROPSHOT WINNER!')."""
    if shot.shot_type == "serve":
        return "ACE / SERVE WINNER!"
    if shot.shot_type == "overhead":
        return "SMASH WINNER!"
    if shot.shot_type == "volley":
        return "VOLLEY WINNER!"
    if shot.shot_type == "backhand":
        return "BACKHAND WINNER!"
    if shot.shot_type == "slice":
        if shot.bounce_pos_m is not None and abs(shot.bounce_pos_m[1]) <= 5.2 and shot.speed_kmh < 78.0:
            return "DROPSHOT WINNER!"
        return "SLICE WINNER!"
    if shot.shot_type == "forehand":
        if shot.bounce_pos_m is not None and abs(shot.bounce_pos_m[1]) <= 4.6 and shot.speed_kmh < 68.0:
            return "DROPSHOT WINNER!"
        return "FOREHAND WINNER!"
    return "POINT WINNER!"


@dataclass
class _RealPoseSample:
    foot_x: float
    foot_y: float
    hip_dx: float
    hip_z: float
    sh_mid_dx: float
    sh_z: float
    lw_dx: float
    lw_z: float
    lw_conf: float
    rw_dx: float
    rw_z: float
    rw_conf: float
    la_dx: float
    la_z: float
    ra_dx: float
    ra_z: float
    has_kps: bool


def _sample_real_player_motion(
    shot: ShotEvent,
    player_tracks: Optional[list[PlayerTrackFrame]],
    calibration: Optional[CourtCalibration],
    phase: float,
    fallback_foot_xy: tuple[float, float],
) -> Optional[_RealPoseSample]:
    if not player_tracks:
        return None
    pre_f, post_f = 14.0, 16.0
    target_f = (
        shot.hit_frame - (1.0 - phase / IMPACT_PHASE) * pre_f
        if phase <= IMPACT_PHASE
        else shot.hit_frame + ((phase - IMPACT_PHASE) / (1.0 - IMPACT_PHASE)) * post_f
    )
    win = [
        t for t in player_tracks
        if t.side == shot.player and (shot.hit_frame - 20) <= t.frame_idx <= (shot.hit_frame + 22)
    ]
    if len(win) < 3:
        return None

    dir_y = 1.0 if fallback_foot_xy[1] <= 0.0 else -1.0
    sigma = 2.2

    w_foot = foot_x = foot_y = 0.0
    w_kp = hip_dx = hip_z = sh_mid_dx = sh_z = 0.0
    w_lw = lw_dx = lw_z = 0.0
    w_rw = rw_dx = rw_z = 0.0
    w_la = la_dx = la_z = 0.0
    w_ra = ra_dx = ra_z = 0.0

    for t in win:
        df = t.frame_idx - target_f
        if abs(df) > 7.5:
            continue
        same_half = (dir_y > 0 and t.foot_y_m <= -0.8) or (dir_y < 0 and t.foot_y_m >= 0.8)
        if not same_half:
            continue
        w = math.exp(-0.5 * (df / sigma) ** 2)
        foot_x += w * t.foot_x_m
        foot_y += w * t.foot_y_m
        w_foot += w

        kps = t.pose_keypoints
        if not kps:
            continue
        bx1, by1, bx2, by2 = t.bbox
        bh = max(40.0, by2 - by1)
        px_per_m = bh / 1.72
        if calibration is not None:
            try:
                p0 = project_3d_to_image((t.foot_x_m, t.foot_y_m, 0.0), calibration)
                p1 = project_3d_to_image((t.foot_x_m, t.foot_y_m, 1.75), calibration)
                span = abs(p0[1] - p1[1])
                if 35.0 <= span <= 480.0:
                    px_per_m = span / 1.75
            except Exception:
                pass
        px_per_m = _clamp(px_per_m, 26.0, 320.0)

        la = kps.get("l_ankle")
        ra = kps.get("r_ankle")
        good_a = [a for a in (la, ra) if a is not None and a[2] >= 0.22]
        anc_u = sum(a[0] for a in good_a) / len(good_a) if good_a else 0.5 * (bx1 + bx2)
        anc_v = max(a[1] for a in good_a) if good_a else by2

        def _lift(kp: Optional[tuple[float, float, float]]) -> Optional[tuple[float, float, float]]:
            if kp is None or kp[2] < 0.22:
                return None
            return (
                _clamp((kp[0] - anc_u) / px_per_m, -1.15, 1.15),
                _clamp((anc_v - kp[1]) / px_per_m, 0.03, 2.55),
                kp[2],
            )

        ls, rs = _lift(kps.get("l_shoulder")), _lift(kps.get("r_shoulder"))
        lh, rh = _lift(kps.get("l_hip")), _lift(kps.get("r_hip"))
        if ls and rs and lh and rh:
            w_kp += w
            hip_dx += w * 0.5 * (lh[0] + rh[0])
            hip_z += w * _clamp(0.5 * (lh[1] + rh[1]), 0.52, 1.15)
            sh_mid_dx += w * 0.5 * (ls[0] + rs[0])
            sh_z += w * _clamp(0.5 * (ls[1] + rs[1]), 0.92, 1.68)

        lw = _lift(kps.get("l_wrist"))
        if lw:
            ww = w * lw[2]
            lw_dx += ww * lw[0]
            lw_z += ww * lw[1]
            w_lw += ww
        rw = _lift(kps.get("r_wrist"))
        if rw:
            ww = w * rw[2]
            rw_dx += ww * rw[0]
            rw_z += ww * rw[1]
            w_rw += ww
        la_l = _lift(la)
        if la_l:
            ww = w * la_l[2]
            la_dx += ww * la_l[0]
            la_z += ww * la_l[1]
            w_la += ww
        ra_l = _lift(ra)
        if ra_l:
            ww = w * ra_l[2]
            ra_dx += ww * ra_l[0]
            ra_z += ww * ra_l[1]
            w_ra += ww

    if w_foot < 1e-4:
        return None
    return _RealPoseSample(
        foot_x=_clamp(foot_x / w_foot, -6.4, 6.4),
        foot_y=_clamp(foot_y / w_foot, -13.6, -1.0) if dir_y > 0 else _clamp(foot_y / w_foot, 1.0, 13.6),
        hip_dx=hip_dx / w_kp if w_kp > 1e-4 else 0.0,
        hip_z=hip_z / w_kp if w_kp > 1e-4 else 0.86,
        sh_mid_dx=sh_mid_dx / w_kp if w_kp > 1e-4 else 0.0,
        sh_z=sh_z / w_kp if w_kp > 1e-4 else 1.36,
        lw_dx=lw_dx / w_lw if w_lw > 1e-4 else -0.25,
        lw_z=lw_z / w_lw if w_lw > 1e-4 else 1.0,
        lw_conf=w_lw / max(w_foot, 1e-4),
        rw_dx=rw_dx / w_rw if w_rw > 1e-4 else 0.25,
        rw_z=rw_z / w_rw if w_rw > 1e-4 else 1.0,
        rw_conf=w_rw / max(w_foot, 1e-4),
        la_dx=la_dx / w_la if w_la > 1e-4 else -0.18,
        la_z=la_z / w_la if w_la > 1e-4 else 0.05,
        ra_dx=ra_dx / w_ra if w_ra > 1e-4 else 0.18,
        ra_z=ra_z / w_ra if w_ra > 1e-4 else 0.05,
        has_kps=w_kp >= 0.15,
    )


def compute_mannequin_pose(
    shot: ShotEvent,
    foot_xy: tuple[float, float],
    handedness: Handedness,
    phase: float,
    player_tracks: Optional[list[PlayerTrackFrame]] = None,
    calibration: Optional[CourtCalibration] = None,
) -> MannequinPose3D:
    """
    Compute realistic 3D Body-kun pose for a tennis winner shot by retargeting
    real YOLOv8n-Pose skeleton & court footwork (with seamless procedural fallback).
    """
    p = _clamp(phase, 0.0, 1.0)
    anchor_x, anchor_y = foot_xy

    dir_y = 1.0 if anchor_y <= 0.0 else -1.0
    fwd = np.array([0.0, dir_y, 0.0], dtype=np.float64)
    right_v = np.array([dir_y, 0.0, 0.0], dtype=np.float64)
    up_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    dom_is_right = handedness == "right"
    dom_side = "r" if dom_is_right else "l"
    dom_sign = 1.0 if dom_is_right else -1.0

    real_sample = _sample_real_player_motion(shot, player_tracks, calibration, p, foot_xy)
    real_impact = _sample_real_player_motion(shot, player_tracks, calibration, IMPACT_PHASE, foot_xy)

    base_x = real_sample.foot_x if real_sample is not None else anchor_x
    base_y = real_sample.foot_y if real_sample is not None else anchor_y

    raw_hx, raw_hy, raw_hz = shot.hit_pos_m
    imp_fx = real_impact.foot_x if real_impact is not None else anchor_x
    imp_fy = real_impact.foot_y if real_impact is not None else anchor_y
    hit_lat_rel_dom = (raw_hx - imp_fx) * dir_y * dom_sign

    is_serve = shot.shot_type in ("serve", "overhead")
    is_slice = shot.shot_type == "slice"
    is_volley = shot.shot_type == "volley"
    is_dropshot = (
        is_slice
        and shot.bounce_pos_m is not None
        and abs(shot.bounce_pos_m[1]) <= 5.2
        and shot.speed_kmh < 78.0
    )
    is_bh_side = shot.shot_type == "backhand" or ((not is_serve) and hit_lat_rel_dom < -0.25)

    two_handed_bh = shot.shot_type == "backhand" or (
        is_bh_side
        and real_impact is not None
        and real_impact.has_kps
        and real_impact.lw_conf > 0.3
        and real_impact.rw_conf > 0.3
        and math.hypot(real_impact.lw_dx - real_impact.rw_dx, real_impact.lw_z - real_impact.rw_z) < 0.28
    )

    out_dir = np.array([0.0, dir_y, 0.18], dtype=np.float64)
    if shot.bounce_pos_m is not None and shot.bounce_pos_m[1] * dir_y > 0.2:
        out_dir = _norm(
            np.array(
                [shot.bounce_pos_m[0] - raw_hx, shot.bounce_pos_m[1] - raw_hy, 0.35 if is_dropshot else (-0.12 if is_serve else 0.16)],
                dtype=np.float64,
            )
        )

    same_half_hit = (dir_y > 0 and raw_hy <= -0.5) or (dir_y < 0 and raw_hy >= 0.5)
    if same_half_hit and math.hypot(raw_hx - imp_fx, raw_hy - imp_fy) <= 1.55:
        z_min = 0.58 if (is_dropshot or is_slice) else 0.55
        z_max = 3.05 if is_serve else 1.75
        hit_pt = np.array([raw_hx, raw_hy, _clamp(0.78 if raw_hz < 0.45 else raw_hz, z_min, z_max)], dtype=np.float64)
    else:
        lat_hit = (-0.58 if is_bh_side else (0.14 if is_serve else 0.58)) * dom_sign
        fwd_hit = 0.32 if is_serve else (0.54 if is_dropshot else 0.48)
        z_hit = 2.48 if is_serve else (0.78 if is_dropshot else (1.15 if is_volley else _clamp(raw_hz, 0.75, 1.32)))
        hit_pt = np.array([imp_fx, imp_fy, 0.0], dtype=np.float64) + right_v * lat_hit + fwd * fwd_hit + up_v * z_hit

    step_t = (
        0.25 * _smoothstep(p / 0.22)
        if p <= 0.22
        else (0.25 + 0.75 * _smoothstep((p - 0.22) / 0.33) if p <= 0.55 else 1.0)
    )

    jump_z = 0.0
    if is_serve and 0.24 <= p <= 0.66:
        peak_j = min(0.36, max(0.14, float(hit_pt[2]) - 2.05))
        jump_z = peak_j * math.sin(((p - 0.24) / 0.42) * math.pi)
    elif (not is_volley) and (not is_dropshot) and shot.speed_kmh >= 105.0 and 0.34 <= p <= 0.54:
        jump_z = 0.06 * math.sin(((p - 0.34) / 0.20) * math.pi)

    proc_crouch = 0.10
    if p < 0.28:
        proc_crouch = 0.07 + 0.12 * _smoothstep(p / 0.28)
    elif p <= IMPACT_PHASE:
        proc_crouch = 0.19 - 0.11 * _smoothstep((p - 0.28) / (IMPACT_PHASE - 0.28))
    elif p <= 0.75:
        proc_crouch = 0.08 + 0.04 * _smoothstep((p - IMPACT_PHASE) / (0.75 - IMPACT_PHASE))

    pelvis_x = base_x + _clamp(real_sample.hip_dx, -0.35, 0.35) if (real_sample and real_sample.has_kps) else base_x + float(fwd[0]) * 0.24 * step_t
    pelvis_y = base_y + float(fwd[1]) * (0.10 if real_sample else 0.24) * step_t
    pelvis_z = (
        _clamp(0.65 * real_sample.hip_z + 0.35 * (0.91 - proc_crouch) + jump_z, 0.58, 1.18)
        if (real_sample and real_sample.has_kps)
        else (0.91 - proc_crouch + jump_z)
    )
    pelvis = np.array([pelvis_x, pelvis_y, pelvis_z], dtype=np.float64)

    coil_dir = -dom_sign if is_bh_side else dom_sign
    max_coil = 0.48 if is_volley else (0.68 if is_dropshot else (1.02 if is_serve else 1.08))
    follow_yaw = -0.25 if is_volley else (-0.22 if is_dropshot else (-0.62 if is_serve else -0.74))

    if p <= 0.24:
        u = _smoothstep(p / 0.24)
        shoulder_yaw = coil_dir * (0.25 + (max_coil - 0.25) * u)
        hip_yaw = coil_dir * (0.16 + (max_coil * 0.55 - 0.16) * u)
    elif p <= IMPACT_PHASE:
        u = _smoothstep((p - 0.24) / (IMPACT_PHASE - 0.24))
        u_hip = _ease_out_cubic(min(1.0, (p - 0.22) / (IMPACT_PHASE - 0.22)))
        hip_yaw = coil_dir * (max_coil * 0.55 * (1.0 - u_hip) - 0.08 * u_hip)
        shoulder_yaw = coil_dir * (max_coil * (1.0 - u) + 0.08 * u)
    elif p <= 0.78:
        u = _smoothstep((p - IMPACT_PHASE) / (0.78 - IMPACT_PHASE))
        hip_yaw = coil_dir * (-0.08 * (1.0 - u) + follow_yaw * 0.42 * u)
        shoulder_yaw = coil_dir * (0.08 * (1.0 - u) + follow_yaw * u)
    else:
        u = _smoothstep((p - 0.78) / 0.22)
        hip_yaw = coil_dir * (follow_yaw * 0.42 * (1.0 - 0.35 * u))
        shoulder_yaw = coil_dir * (follow_yaw * (1.0 - 0.30 * u))

    lat_lean = _clamp((real_sample.sh_mid_dx - real_sample.hip_dx) * 1.15, -0.34, 0.34) if (real_sample and real_sample.has_kps) else 0.0
    tilt_fwd = 0.24 if is_dropshot else (0.15 + 0.05 * math.sin(min(1.0, p / 0.6) * math.pi))
    if is_serve:
        if p <= 0.28:
            tilt_fwd = -0.20 * _smoothstep(p / 0.28)
        elif p <= 0.58:
            tilt_fwd = -0.20 + 0.42 * _smoothstep((p - 0.28) / 0.30)
        else:
            tilt_fwd = 0.22 - 0.08 * _smoothstep((p - 0.58) / 0.42)

    hip_fwd = _norm(fwd * math.cos(hip_yaw) + right_v * math.sin(hip_yaw))
    hip_right = _norm(np.cross(hip_fwd, up_v))
    torso_fwd = _norm(fwd * math.cos(shoulder_yaw) + right_v * math.sin(shoulder_yaw))
    torso_right = _norm(np.cross(torso_fwd, up_v))
    torso_up = _norm(up_v + fwd * tilt_fwd + np.array([lat_lean, 0.0, 0.0], dtype=np.float64))

    spine = pelvis + torso_up * 0.22
    chest = spine + torso_up * 0.24
    neck = chest + torso_up * 0.12
    head = neck + torso_up * 0.15

    r_shoulder = chest + torso_right * 0.195
    l_shoulder = chest - torso_right * 0.195
    l_hip = pelvis - hip_right * 0.105
    r_hip = pelvis + hip_right * 0.105

    back_heel = 0.0 if is_serve else 0.06 * _smoothstep(max(0.0, p - 0.36) / 0.32)
    if real_sample and real_sample.has_kps:
        spread_l = _clamp(real_sample.la_dx, -0.58, 0.58)
        spread_r = _clamp(real_sample.ra_dx, -0.58, 0.58)
        stride = 0.22 if is_bh_side else 0.18
        l_d = stride + 0.12 * step_t if ((dom_is_right and not is_bh_side) or (not dom_is_right and is_bh_side)) else -stride * 0.85
        r_d = -stride * 0.85 if ((dom_is_right and not is_bh_side) or (not dom_is_right and is_bh_side)) else stride + 0.12 * step_t
        l_ankle_t = np.array([base_x + spread_l, base_y + dir_y * l_d, 0.04 + _clamp(real_sample.la_z - 0.04, 0.0, 0.14) + jump_z * 0.85], dtype=np.float64)
        r_ankle_t = np.array([base_x + spread_r, base_y + dir_y * r_d, 0.04 + _clamp(real_sample.ra_z - 0.04, 0.0, 0.14) + jump_z * 0.85], dtype=np.float64)
    else:
        if is_serve:
            ff = np.array([base_x, base_y, 0.04 + jump_z * 0.85]) - right_v * (dom_sign * 0.16) + fwd * (0.24 + 0.20 * step_t)
            bf = np.array([base_x, base_y, 0.04 + jump_z * 0.95]) + right_v * (dom_sign * 0.20) - fwd * (0.20 - 0.16 * step_t)
            if p > 0.55:
                bf[2] += 0.16 * _smoothstep((p - 0.55) / 0.25)
        elif is_bh_side:
            ff = np.array([base_x, base_y, 0.04 + jump_z * 0.8]) + right_v * (dom_sign * 0.14) + fwd * (0.20 + 0.22 * step_t)
            bf = np.array([base_x, base_y, 0.04 + back_heel + jump_z * 0.8]) - right_v * (dom_sign * 0.26) - fwd * 0.20
        else:
            ff = np.array([base_x, base_y, 0.04 + jump_z * 0.8]) - right_v * (dom_sign * 0.24) + fwd * (0.16 + 0.20 * step_t)
            bf = np.array([base_x, base_y, 0.04 + back_heel + jump_z * 0.8]) + right_v * (dom_sign * 0.28) - fwd * 0.16
        r_ankle_t, l_ankle_t = (bf, ff) if ((dom_is_right and not is_bh_side) or (not dom_is_right and is_bh_side)) else (ff, bf)

    l_knee, l_ankle = _solve_arm_ik(l_hip, l_ankle_t, 0.44, 0.43, _norm(fwd - hip_right * 0.14))
    r_knee, r_ankle = _solve_arm_ik(r_hip, r_ankle_t, 0.44, 0.43, _norm(fwd + hip_right * 0.14))

    dom_shoulder = r_shoulder if dom_is_right else l_shoulder
    non_shoulder = l_shoulder if dom_is_right else r_shoulder
    side_mult = -dom_sign if is_bh_side else dom_sign

    if is_serve:
        impact_r_dir = _norm(up_v * 0.90 + fwd * 0.36 + right_v * (dom_sign * 0.14))
    elif is_dropshot or is_slice:
        impact_r_dir = _norm(right_v * (side_mult * 0.72) + fwd * 0.56 + up_v * 0.12)
    elif is_volley:
        impact_r_dir = _norm(right_v * (side_mult * 0.62) + fwd * 0.52 + up_v * 0.44)
    else:
        impact_r_dir = _norm(right_v * (side_mult * 0.84) + fwd * 0.42 + up_v * 0.16)

    to_hit = hit_pt - dom_shoulder
    dist_hit = float(np.linalg.norm(to_hit))
    reach_hit = dom_shoulder + to_hit * (0.94 / dist_hit) if dist_hit > 0.94 else hit_pt
    impact_wrist = reach_hit - impact_r_dir * 0.42

    if is_serve:
        prep_w = dom_shoulder + right_v * (dom_sign * 0.28) - fwd * 0.16 + up_v * 0.28
        prep_r = _norm(up_v * 0.80 - fwd * 0.35 + right_v * (dom_sign * 0.28))
        drop_w = dom_shoulder + right_v * (dom_sign * 0.14) - fwd * 0.22 + up_v * 0.22
        drop_r = _norm(-up_v * 0.82 - fwd * 0.40 + right_v * (dom_sign * 0.15))
        follow_w = dom_shoulder - right_v * (dom_sign * 0.24) + fwd * 0.28 - up_v * 0.22
        follow_r = _norm(-right_v * (dom_sign * 0.48) + fwd * 0.34 - up_v * 0.76)
    elif is_dropshot or is_slice:
        prep_w = dom_shoulder + right_v * (side_mult * 0.34) - fwd * 0.18 + up_v * 0.20
        prep_r = _norm(right_v * (side_mult * 0.45) - fwd * 0.40 + up_v * 0.74)
        drop_w = dom_shoulder + right_v * (side_mult * 0.40) + fwd * 0.04 + up_v * 0.04
        drop_r = _norm(right_v * (side_mult * 0.65) + fwd * 0.20 + up_v * 0.42)
        follow_w = dom_shoulder + right_v * (side_mult * 0.12) + fwd * 0.46 - up_v * 0.02
        follow_r = _norm(right_v * (side_mult * 0.20) + fwd * 0.86 + up_v * 0.34)
    elif is_bh_side:
        prep_w = dom_shoulder - right_v * (dom_sign * 0.32) - fwd * 0.32 + up_v * 0.04
        prep_r = _norm(-right_v * (dom_sign * 0.42) - fwd * 0.78 + up_v * 0.26)
        drop_w = dom_shoulder - right_v * (dom_sign * 0.35) - fwd * 0.22 - up_v * 0.18
        drop_r = _norm(-right_v * (dom_sign * 0.56) - fwd * 0.62 - up_v * 0.32)
        follow_w = dom_shoulder + right_v * (dom_sign * 0.26) + fwd * 0.28 + up_v * 0.30
        follow_r = _norm(right_v * (dom_sign * 0.60) + fwd * 0.26 + up_v * 0.72)
    elif is_volley:
        prep_w = dom_shoulder + right_v * (side_mult * 0.34) + fwd * 0.14 + up_v * 0.14
        prep_r = _norm(right_v * (side_mult * 0.38) + fwd * 0.42 + up_v * 0.82)
        drop_w, drop_r = prep_w, prep_r
        follow_w = dom_shoulder + right_v * (side_mult * 0.14) + fwd * 0.46 + up_v * 0.04
        follow_r = _norm(right_v * (side_mult * 0.24) + fwd * 0.76 + up_v * 0.55)
    else:
        prep_w = dom_shoulder + right_v * (dom_sign * 0.36) - fwd * 0.30 + up_v * 0.14
        prep_r = _norm(right_v * (dom_sign * 0.36) - fwd * 0.66 + up_v * 0.60)
        drop_w = dom_shoulder + right_v * (dom_sign * 0.42) - fwd * 0.22 - up_v * 0.20
        drop_r = _norm(right_v * (dom_sign * 0.52) - fwd * 0.66 - up_v * 0.38)
        follow_w = dom_shoulder - right_v * (dom_sign * 0.28) + fwd * 0.26 + up_v * 0.28
        follow_r = _norm(-right_v * (dom_sign * 0.64) + fwd * 0.20 + up_v * 0.68)

    if p <= 0.20:
        u = _smoothstep(p / 0.20)
        start_w = dom_shoulder + right_v * (side_mult * 0.22) + fwd * 0.22 - up_v * 0.06
        start_r = _norm(fwd * 0.74 + up_v * 0.64)
        proc_w = _lerp_vec(start_w, prep_w, u)
        racket_dir = _norm(_lerp_vec(start_r, prep_r, u))
    elif p <= 0.31:
        u = _smoothstep((p - 0.20) / 0.11)
        proc_w = _lerp_vec(prep_w, drop_w, u)
        racket_dir = _norm(_lerp_vec(prep_r, drop_r, u))
    elif p <= IMPACT_PHASE:
        u = _smoothstep((p - 0.31) / (IMPACT_PHASE - 0.31))
        proc_w = _lerp_vec(drop_w, impact_wrist, u)
        racket_dir = _norm(_lerp_vec(drop_r, impact_r_dir, u))
    elif p <= 0.80:
        u = _ease_out_cubic((p - IMPACT_PHASE) / (0.80 - IMPACT_PHASE))
        proc_w = _lerp_vec(impact_wrist, follow_w, u)
        racket_dir = _norm(_lerp_vec(impact_r_dir, follow_r, u))
    else:
        u = _smoothstep((p - 0.80) / 0.20)
        proc_w = _lerp_vec(follow_w, follow_w - up_v * 0.04, u)
        racket_dir = follow_r

    dom_w_target = proc_w.copy()
    dom_conf = (real_sample.rw_conf if dom_is_right else real_sample.lw_conf) if real_sample else 0.0
    if real_sample and real_sample.has_kps and dom_conf >= 0.25:
        r_dx = real_sample.rw_dx if dom_is_right else real_sample.lw_dx
        r_z = real_sample.rw_z if dom_is_right else real_sample.lw_z
        imp_lock = math.exp(-(((p - IMPACT_PHASE) / 0.12) ** 2))
        rw = 0.62 * (1.0 - 0.65 * imp_lock)
        dom_w_target[0] = proc_w[0] * (1.0 - rw) + (base_x + r_dx) * rw
        dom_w_target[2] = proc_w[2] * (1.0 - rw) + _clamp(r_z, 0.42, 2.35) * rw

    dom_bend = _norm(right_v * (dom_sign * 0.48) - up_v * 0.58 - fwd * 0.20)
    dom_elbow, dom_wrist = _solve_arm_ik(dom_shoulder, dom_w_target, 0.29, 0.27, dom_bend)

    if is_serve:
        if p <= 0.32:
            tu = _smoothstep(p / 0.28)
            non_target = non_shoulder + fwd * (0.28 * tu) + up_v * (0.48 * tu)
        else:
            tuck_u = _smoothstep((p - 0.32) / 0.24)
            non_target = _lerp_vec(non_shoulder + fwd * 0.28 + up_v * 0.48, chest + fwd * 0.18 - up_v * 0.16, tuck_u)
    elif two_handed_bh:
        non_target = dom_wrist + racket_dir * 0.105
    else:
        track_pt = non_shoulder + right_v * (side_mult * 0.20) + fwd * 0.30 + up_v * 0.04
        tuck_pt = non_shoulder - right_v * (side_mult * 0.28) + fwd * 0.12 - up_v * 0.14
        proc_non = track_pt if p <= 0.28 else _lerp_vec(track_pt, tuck_pt, _smoothstep((p - 0.28) / 0.26))
        non_conf = (real_sample.lw_conf if dom_is_right else real_sample.rw_conf) if real_sample else 0.0
        if real_sample and real_sample.has_kps and non_conf >= 0.25:
            n_dx = real_sample.lw_dx if dom_is_right else real_sample.rw_dx
            n_z = real_sample.lw_z if dom_is_right else real_sample.rw_z
            non_target = np.array(
                [proc_non[0] * 0.35 + (base_x + n_dx) * 0.65, proc_non[1], proc_non[2] * 0.35 + _clamp(n_z, 0.42, 2.05) * 0.65],
                dtype=np.float64,
            )
        else:
            non_target = proc_non

    non_bend = _norm(-right_v * (dom_sign * 0.52) - up_v * 0.54 - fwd * 0.18)
    non_elbow, non_wrist = _solve_arm_ik(non_shoulder, non_target, 0.29, 0.27, non_bend)

    if dom_is_right:
        r_elbow, r_wrist, l_elbow, l_wrist = dom_elbow, dom_wrist, non_elbow, non_wrist
    else:
        l_elbow, l_wrist, r_elbow, r_wrist = dom_elbow, dom_wrist, non_elbow, non_wrist

    racket_butt = dom_wrist - racket_dir * 0.045
    racket_throat = racket_butt + racket_dir * 0.21
    hoop_center = racket_butt + racket_dir * 0.515

    hoop_u = np.cross(racket_dir, out_dir)
    if float(np.linalg.norm(hoop_u)) < 0.15:
        hoop_u = np.cross(racket_dir, up_v)
        if float(np.linalg.norm(hoop_u)) < 0.15:
            hoop_u = np.cross(racket_dir, right_v)
    hoop_u = _norm(hoop_u)

    rx_h, ry_h = 0.16, 0.12
    racket_hoop: list[tuple[float, float, float]] = []
    for k in range(16):
        ang = (2.0 * math.pi * k) / 16.0
        pt = hoop_center + racket_dir * (rx_h * math.cos(ang)) + hoop_u * (ry_h * math.sin(ang))
        racket_hoop.append((float(pt[0]), float(pt[1]), float(pt[2])))

    throat_base = racket_butt + racket_dir * 0.37
    racket_throat_l = throat_base - hoop_u * 0.072
    racket_throat_r = throat_base + hoop_u * 0.072

    def _t(v: np.ndarray) -> tuple[float, float, float]:
        return (float(v[0]), float(v[1]), float(v[2]))

    return MannequinPose3D(
        joints={
            "pelvis": _t(pelvis),
            "spine": _t(spine),
            "chest": _t(chest),
            "neck": _t(neck),
            "head": _t(head),
            "l_shoulder": _t(l_shoulder),
            "l_elbow": _t(l_elbow),
            "l_wrist": _t(l_wrist),
            "r_shoulder": _t(r_shoulder),
            "r_elbow": _t(r_elbow),
            "r_wrist": _t(r_wrist),
            "l_hip": _t(l_hip),
            "l_knee": _t(l_knee),
            "l_ankle": _t(l_ankle),
            "r_hip": _t(r_hip),
            "r_knee": _t(r_knee),
            "r_ankle": _t(r_ankle),
        },
        racket_butt=_t(racket_butt),
        racket_throat=_t(racket_throat),
        racket_throat_left=_t(racket_throat_l),
        racket_throat_right=_t(racket_throat_r),
        racket_hoop=racket_hoop,
        racket_dir=_t(racket_dir),
        racket_hoop_u=_t(hoop_u),
        sweetspot=_t(hoop_center),
        dominant_side=dom_side,
        facing_dir_y=dir_y,
    )


def eval_winner_ball_pos(
    shot: ShotEvent,
    phase: float,
    sweetspot_pos: tuple[float, float, float],
    player_tracks: Optional[list[PlayerTrackFrame]] = None,
) -> tuple[tuple[float, float, float], list[tuple[float, float, float]]]:
    p = _clamp(phase, 0.0, 1.0)
    hx, hy, hz = resolve_effective_hit_pos(shot, player_tracks or [])
    dir_y = 1.0 if hy <= 0.0 else -1.0

    incoming_start = np.array([_clamp(hx * 0.45, -4.5, 4.5), hy + dir_y * 6.5, max(1.1, hz + 0.7)], dtype=np.float64)
    sweet = np.array(sweetspot_pos, dtype=np.float64)
    has_valid_traj = len(shot.trajectory_3d) >= 2 and all(abs(pt.y_m) <= 15.5 for pt in shot.trajectory_3d)

    def _sample_shot(u01: float) -> np.ndarray:
        u = _clamp(u01, 0.0, 1.0)
        if has_valid_traj:
            traj = shot.trajectory_3d
            f_idx = u * (len(traj) - 1)
            i0 = min(len(traj) - 1, int(math.floor(f_idx)))
            i1 = min(len(traj) - 1, i0 + 1)
            a = f_idx - i0
            return np.array(
                [
                    traj[i0].x_m + a * (traj[i1].x_m - traj[i0].x_m),
                    traj[i0].y_m + a * (traj[i1].y_m - traj[i0].y_m),
                    max(0.04, traj[i0].z_m + a * (traj[i1].z_m - traj[i0].z_m)),
                ],
                dtype=np.float64,
            )
        bx = shot.bounce_pos_m[0] if shot.bounce_pos_m is not None else _clamp(-hx * 0.6, -3.5, 3.5)
        by = shot.bounce_pos_m[1] if (shot.bounce_pos_m is not None and shot.bounce_pos_m[1] * dir_y > 0.2) else dir_y * 8.5
        arc_z = hz * (1.0 - u) + max(1.3, shot.peak_height_m) * 4.0 * u * (1.0 - u) * 0.45
        return np.array([hx + (bx - hx) * u, hy + (by - hy) * u, max(0.04, arc_z)], dtype=np.float64)

    def _eval_at(ph: float) -> tuple[float, float, float]:
        if ph < IMPACT_PHASE:
            u = _clamp(ph / IMPACT_PHASE, 0.0, 1.0)
            pos = _lerp_vec(incoming_start, sweet, u)
            pos[2] = max(0.08, float(pos[2]) + 0.55 * math.sin(u * math.pi))
            return (float(pos[0]), float(pos[1]), float(pos[2]))
        u = (ph - IMPACT_PHASE) / (1.0 - IMPACT_PHASE)
        out_pt = _sample_shot(u)
        if u < 0.12:
            out_pt = _lerp_vec(sweet, out_pt, _smoothstep(u / 0.12))
        return (float(out_pt[0]), float(out_pt[1]), float(out_pt[2]))

    cur = _eval_at(p)
    trail = [_eval_at(max(0.0, p - k * 0.013)) for k in range(18, -1, -1)]
    return cur, trail
