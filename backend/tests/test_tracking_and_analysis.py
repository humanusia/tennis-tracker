"""Focused tests: tracking outlier rejection, gap policy, speed, spin, shot class."""
from __future__ import annotations

import math

import numpy as np

from app.config import GRAVITY_M_S2, HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M
from app.cv.ball_tracker import (
    RawBallObservation,
    _Tracklet,
    _parabolic_gap_fill_and_smooth,
    _remove_spike_outliers,
    _select_single_ball_track,
)
from app.cv.court_geometry import compute_calibration_from_corners, project_3d_to_image
from app.cv.physics_3d import SolvedArc3D, _estimate_spin, compute_ballistic_launch_speed_kmh
from app.cv.shot_classifier import classify_shots
from app.schemas.models import CourtCorners, CourtPoint2D, PlayerTrackFrame

FPS = 30.0


def _obs(frame: int, u: float, v: float, conf: float = 0.9) -> RawBallObservation:
    return RawBallObservation(frame_idx=frame, timestamp_s=frame / FPS, u=u, v=v, confidence=conf)


def _calibration():
    import cv2

    C = np.array([0.0, -21.5, 6.8], dtype=np.float64)
    target = np.array([0.0, 1.0, 0.2], dtype=np.float64)
    z_cam = target - C
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack([x_cam, y_cam, z_cam])
    tvec = (-R @ C).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    K = np.array([[980.0, 0.0, 640.0], [0.0, 980.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_3d = np.array(
        [
            [-HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0],
            [HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0],
            [HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0],
            [-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0],
        ],
        dtype=np.float64,
    ).reshape(-1, 1, 3)
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    p = proj.reshape(-1, 2)
    corners = CourtCorners(
        far_left=CourtPoint2D(x=float(p[0][0]), y=float(p[0][1])),
        far_right=CourtPoint2D(x=float(p[1][0]), y=float(p[1][1])),
        near_right=CourtPoint2D(x=float(p[2][0]), y=float(p[2][1])),
        near_left=CourtPoint2D(x=float(p[3][0]), y=float(p[3][1])),
    )
    return compute_calibration_from_corners(corners, frame_width=1280, frame_height=720)


def test_small_snapback_spike_removed_but_hit_kink_kept() -> None:
    # Smooth flight with one 28px false detection that snaps back to the line.
    pts = [_obs(i, 400.0 + 14.0 * i, 300.0 - 3.0 * i) for i in range(9)]
    pts[4] = _obs(4, pts[4].u, pts[4].v - 28.0)
    cleaned = _remove_spike_outliers(pts)
    assert 4 not in [p.frame_idx for p in cleaned]
    assert len(cleaned) == 8

    # Real hit: direction reverses and the ball keeps going the new way.
    hit = [_obs(i, 400.0 + 16.0 * i, 300.0 - 2.0 * i) for i in range(5)]
    hit += [_obs(5 + i, 464.0 - 15.0 * i, 292.0 + 4.0 * i) for i in range(1, 5)]
    cleaned_hit = _remove_spike_outliers(hit)
    assert len(cleaned_hit) == len(hit)


def test_gap_fill_short_only_and_flagged() -> None:
    base = [_obs(i, 400.0 + 12.0 * i, 300.0) for i in range(5)]
    short_gap = base + [_obs(i, 400.0 + 12.0 * i, 300.0) for i in range(7, 11)]
    filled = _parabolic_gap_fill_and_smooth(short_gap, FPS, max_fill_gap=6)
    interp = [p for p in filled if p.is_interpolated]
    assert [p.frame_idx for p in interp] == [5, 6]
    assert all(p.confidence < 0.9 for p in interp)

    long_gap = base + [_obs(i, 400.0 + 12.0 * i, 300.0) for i in range(17, 21)]
    filled_long = _parabolic_gap_fill_and_smooth(long_gap, FPS, max_fill_gap=10)
    assert not [p for p in filled_long if p.is_interpolated]
    assert max(p.frame_idx for p in filled_long if p.frame_idx < 17) == 4


def test_gap_fill_tracklet_continuity_gate_rejects_teleport() -> None:
    main = _Tracklet(
        obs=[_obs(i, 400.0 + 12.0 * i, 300.0) for i in range(11) if i != 5],
        scores=[0.95] * 10,
    )
    false = _Tracklet(
        obs=[_obs(5, 900.0, 120.0)]
        + [_obs(i, 400.0 + 12.0 * i, 300.0) for i in range(11, 17)],
        scores=[0.8] * 7,
    )
    selected = _select_single_ball_track([main, false])
    by_frame = {p.frame_idx: p for p in selected}
    assert 5 not in by_frame  # teleport into the gap rejected
    assert by_frame[11].u == 532.0  # continuous extension still accepted


def test_launch_speed_drag_applies_to_horizontal_only() -> None:
    start, end, dt = (0.0, -11.5, 2.7), (0.8, 5.8, 0.0), 0.36
    got = compute_ballistic_launch_speed_kmh(start, end, dt, apply_air_drag=True)
    vx, vy = (end[0] - start[0]) / dt, (end[1] - start[1]) / dt
    vz0 = (end[2] - start[2] + 0.5 * GRAVITY_M_S2 * dt * dt) / dt
    dist = math.dist(start, end)
    kd = 0.0185 * min(dist, 26.0)
    drag_mult = min(1.32, max(1.02, (math.exp(kd) - 1.0) / kd))
    expected = 3.6 * math.sqrt((math.hypot(vx, vy) * drag_mult) ** 2 + vz0**2)
    assert abs(got - expected) < 0.5
    # And it must be below the old double-counted value (whole vector scaled).
    old = 3.6 * math.sqrt(vx * vx + vy * vy + vz0 * vz0) * drag_mult
    assert got < old


def _spin_case(g_eff: float, speed_kmh: float = 105.0):
    cal = _calibration()
    p0, pb, dt = (1.5, -10.5, 1.0), (-1.0, 8.0, 0.0), 0.62
    vx, vy = (pb[0] - p0[0]) / dt, (pb[1] - p0[1]) / dt
    vz_true = (pb[2] - p0[2] + 0.5 * g_eff * dt * dt) / dt
    vz_grav = (pb[2] - p0[2] + 0.5 * GRAVITY_M_S2 * dt * dt) / dt
    obs = []
    for i in range(19):
        tau = dt * i / 18.0
        x, y = p0[0] + vx * tau, p0[1] + vy * tau
        z = max(0.0, p0[2] + vz_true * tau - 0.5 * g_eff * tau * tau)
        u, v = project_3d_to_image((x, y, z), cal)
        obs.append(
            RawBallObservation(
                frame_idx=i, timestamp_s=tau, u=float(u), v=float(v), confidence=0.95
            )
        )
    theta = np.array([p0[0], p0[1], p0[2], vx, vy, vz_grav], dtype=np.float64)
    return _estimate_spin(
        theta, obs, cal, t0=0.0, is_serve=False, speed_kmh=speed_kmh,
        peak_z=1.6, net_clearance_m=0.4,
    )


def test_spin_inference_topspin_backspin_flat() -> None:
    spin_top, conf_top = _spin_case(GRAVITY_M_S2 + 2.6)
    assert spin_top == "topspin" and conf_top >= 0.6
    spin_back, conf_back = _spin_case(GRAVITY_M_S2 - 2.6, speed_kmh=80.0)
    assert spin_back == "slice" and conf_back >= 0.6  # backspin = slice spin label
    spin_flat, _ = _spin_case(GRAVITY_M_S2, speed_kmh=120.0)
    assert spin_flat == "flat"


def _arc(**kw) -> SolvedArc3D:
    base = dict(
        hit_frame=0, hit_time_s=0.0, bounce_frame=18, bounce_time_s=0.6,
        end_frame=24, end_time_s=0.8, player="near", is_rally_start=False,
        speed_kmh=105.0, peak_height_m=1.6, net_clearance_m=0.4,
        hit_pos_m=(1.5, -10.5, 1.0), bounce_pos_m=(-1.0, 8.0),
        in_bounds=True, spin="topspin", confidence=0.9, trajectory_3d=[],
        avg_speed_kmh=92.0, spin_confidence=0.8,
    )
    base.update(kw)
    return SolvedArc3D(**base)


def _player(frame: int, foot_x: float, foot_y: float) -> PlayerTrackFrame:
    return PlayerTrackFrame(
        frame_idx=frame, timestamp_s=frame / FPS, side="near",
        bbox=(600.0, 300.0, 660.0, 520.0), foot_x_m=foot_x, foot_y_m=foot_y,
    )


def test_shot_classification_context_and_confidence() -> None:
    serve = _arc(is_rally_start=True, hit_pos_m=(0.5, -11.6, 2.75), speed_kmh=185.0, spin="flat")
    shots = classify_shots([serve], [_player(0, 0.5, -11.8)])
    assert shots[0].shot_type == "serve" and shots[0].shot_confidence >= 0.85
    assert shots[0].avg_speed_kmh == 92.0 and shots[0].spin_confidence == 0.8

    rally = _arc(hit_frame=60, hit_time_s=2.0, end_frame=84, end_time_s=2.8)
    overhead = _arc(
        hit_frame=120, hit_time_s=4.0, end_frame=140, end_time_s=4.66,
        hit_pos_m=(0.8, -4.0, 2.5), speed_kmh=130.0,
    )
    shots = classify_shots([rally, overhead], [_player(60, 0.2, -10.8), _player(120, 0.6, -4.2)])
    assert shots[1].shot_type == "overhead"

    # Weak spin evidence must not force a slice label.
    weak_slice = _arc(
        hit_frame=60, hit_time_s=2.0, end_frame=90, end_time_s=3.0,
        spin="slice", spin_confidence=0.35, speed_kmh=70.0, hit_pos_m=(1.8, -10.8, 0.9),
    )
    shots = classify_shots([rally, weak_slice], [_player(60, 0.9, -11.0)])
    assert shots[1].shot_type == "forehand"

    strong_slice = _arc(
        hit_frame=60, hit_time_s=2.0, end_frame=90, end_time_s=3.0,
        spin="slice", spin_confidence=0.8, speed_kmh=70.0, hit_pos_m=(1.8, -10.8, 0.9),
    )
    shots = classify_shots([rally, strong_slice], [_player(60, 0.9, -11.0)])
    assert shots[1].shot_type == "slice" and shots[1].spin == "slice"

    # No pose/player and centre contact: unknown, not a guess.
    centre = _arc(hit_frame=60, hit_time_s=2.0, end_frame=90, end_time_s=3.0,
                  hit_pos_m=(0.1, -10.5, 1.0))
    shots = classify_shots([rally, centre], [])
    assert shots[1].shot_type == "unknown" and shots[1].shot_confidence <= 0.35
