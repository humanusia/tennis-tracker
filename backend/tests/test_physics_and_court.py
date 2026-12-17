from __future__ import annotations

import math

import numpy as np

from app.config import GRAVITY_M_S2, HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, NET_HEIGHT_CENTER_M
from app.cv.ball_tracker import RawBallObservation
from app.cv.court_geometry import (
    compute_calibration_from_corners,
    project_3d_to_image,
)
from app.cv.physics_3d import solve_3d_trajectories
from app.schemas.models import CourtCorners, CourtPoint2D


def _synthetic_camera_corners() -> tuple[CourtCorners, np.ndarray, np.ndarray, np.ndarray]:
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
    return corners, K, rvec, tvec


def test_calibration_roundtrip_and_camera_pose() -> None:
    corners, _, _, _ = _synthetic_camera_corners()
    cal = compute_calibration_from_corners(corners, frame_width=1280, frame_height=720)

    assert cal.reprojection_error_px < 1.0
    assert cal.camera_position_m[2] > 5.0  # above court
    assert cal.camera_position_m[1] < -15.0  # behind near baseline
    assert 850.0 < cal.camera_intrinsics.fx < 1150.0

    # Round-trip check on net center post top
    u, v = project_3d_to_image((0.0, 0.0, NET_HEIGHT_CENTER_M), cal)
    assert 500.0 < u < 780.0
    assert 200.0 < v < 520.0


def test_3d_trajectory_solver_accuracy_with_noise() -> None:
    corners, _, _, _ = _synthetic_camera_corners()
    cal = compute_calibration_from_corners(corners, frame_width=1280, frame_height=720)

    # Simulate a near->far forehand drive + bounce + rebound + far return so changepoint detects 2 hits
    fps = 30.0
    p0 = (2.2, -10.5, 0.95)
    pb = (-2.4, 8.2, 0.0)
    dt1 = 0.60  # hit -> bounce
    vx1 = (pb[0] - p0[0]) / dt1
    vy1 = (pb[1] - p0[1]) / dt1
    vz1 = (pb[2] - p0[2] + 0.5 * GRAVITY_M_S2 * dt1 * dt1) / dt1
    true_speed_kmh = 3.6 * math.sqrt(vx1 * vx1 + vy1 * vy1 + vz1 * vz1)

    tau_net = -p0[1] / vy1
    true_z_net = p0[2] + vz1 * tau_net - 0.5 * GRAVITY_M_S2 * tau_net * tau_net
    true_net_clear = true_z_net - NET_HEIGHT_CENTER_M

    # Post-bounce to far baseline hit
    p_ret = (-2.9, 11.2, 0.90)
    dt2 = 0.25
    vx2 = (p_ret[0] - pb[0]) / dt2
    vy2 = (p_ret[1] - pb[1]) / dt2
    vz2 = (p_ret[2] - pb[2] + 0.5 * GRAVITY_M_S2 * dt2 * dt2) / dt2

    # Return shot back toward near court so hit_2 triggers cleanly
    pb2 = (2.0, -7.0, 0.0)
    dt3 = 0.65
    vx3 = (pb2[0] - p_ret[0]) / dt3
    vy3 = (pb2[1] - p_ret[1]) / dt3
    vz3 = (pb2[2] - p_ret[2] + 0.5 * GRAVITY_M_S2 * dt3 * dt3) / dt3

    rng = np.random.default_rng(7)
    obs: list[RawBallObservation] = []
    total_f = int(round((dt1 + dt2 + dt3) * fps))
    for fidx in range(total_f + 1):
        t = fidx / fps
        if t <= dt1:
            tau = t
            pos = (p0[0] + vx1 * tau, p0[1] + vy1 * tau, max(0.0, p0[2] + vz1 * tau - 0.5 * GRAVITY_M_S2 * tau * tau))
        elif t <= dt1 + dt2:
            tau = t - dt1
            pos = (pb[0] + vx2 * tau, pb[1] + vy2 * tau, max(0.0, pb[2] + vz2 * tau - 0.5 * GRAVITY_M_S2 * tau * tau))
        else:
            tau = t - (dt1 + dt2)
            pos = (p_ret[0] + vx3 * tau, p_ret[1] + vy3 * tau, max(0.0, p_ret[2] + vz3 * tau - 0.5 * GRAVITY_M_S2 * tau * tau))

        u, v = project_3d_to_image(pos, cal)
        obs.append(
            RawBallObservation(
                frame_idx=fidx,
                timestamp_s=t,
                u=float(u + rng.normal(0.0, 0.8)),
                v=float(v + rng.normal(0.0, 0.8)),
                confidence=0.9,
            )
        )

    _, arcs = solve_3d_trajectories(obs, cal, fps, apply_air_drag=False)
    assert len(arcs) >= 2
    first = arcs[0]
    rel_err = abs(first.speed_kmh - true_speed_kmh) / true_speed_kmh
    assert rel_err < 0.08, f"Expected speed near {true_speed_kmh:.1f}, got {first.speed_kmh:.1f}"
    assert first.net_clearance_m is not None
    assert abs(first.net_clearance_m - true_net_clear) < 0.25
    assert first.in_bounds is True

    # Consecutive rally shots must hand off with 0.00m 3D teleport
    p_end_0 = arcs[0].trajectory_3d[-1]
    p_start_1 = arcs[1].trajectory_3d[0]
    handoff_jump = math.sqrt(
        (p_end_0.x_m - p_start_1.x_m) ** 2
        + (p_end_0.y_m - p_start_1.y_m) ** 2
        + (p_end_0.z_m - p_start_1.z_m) ** 2
    )
    assert handoff_jump < 0.02, f"Expected 0m 3D handoff jump, got {handoff_jump:.3f}m"


def test_offscreen_cropped_court_calibration() -> None:
    """Cropped near corners outside 1280x720 bounds must still calibrate with sub-pixel accuracy."""
    import cv2

    C = np.array([0.0, -17.5, 4.2], dtype=np.float64)
    target = np.array([0.0, 2.0, 0.2], dtype=np.float64)
    z_cam = target - C
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack([x_cam, y_cam, z_cam])
    tvec = (-R @ C).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    K = np.array([[1100.0, 0.0, 640.0], [0.0, 1100.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)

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
    # Near baseline is off-screen (<0 and >1280, >720)
    assert p[3][0] < 0 or p[3][1] > 720

    corners = CourtCorners(
        far_left=CourtPoint2D(x=float(p[0][0]), y=float(p[0][1])),
        far_right=CourtPoint2D(x=float(p[1][0]), y=float(p[1][1])),
        near_right=CourtPoint2D(x=float(p[2][0]), y=float(p[2][1])),
        near_left=CourtPoint2D(x=float(p[3][0]), y=float(p[3][1])),
    )
    cal = compute_calibration_from_corners(corners, frame_width=1280, frame_height=720)
    assert cal.reprojection_error_px < 1.0
    assert cal.camera_position_m[2] > 2.0
    assert cal.camera_position_m[1] < -10.0


def test_parabolic_apex_not_split_into_fake_hit() -> None:
    """
    A high near->far shot passing smoothly through its gravity apex above the horizon
    must NOT be split into two fake hits and must NOT explode Y past physical bounds.
    """
    corners, _, _, _ = _synthetic_camera_corners()
    cal = compute_calibration_from_corners(corners, frame_width=1280, frame_height=720)

    fps = 30.0
    p0 = (2.5, -10.8, 1.05)
    pb = (-2.2, 8.8, 0.0)
    dt = 0.90  # lob with prominent gravity apex
    vx = (pb[0] - p0[0]) / dt
    vy = (pb[1] - p0[1]) / dt
    vz = (pb[2] - p0[2] + 0.5 * GRAVITY_M_S2 * dt * dt) / dt
    true_speed_kmh = 3.6 * math.sqrt(vx * vx + vy * vy + vz * vz)

    obs: list[RawBallObservation] = []
    for fidx in range(int(round(dt * fps)) + 1):
        t = fidx / fps
        pos = (p0[0] + vx * t, p0[1] + vy * t, max(0.0, p0[2] + vz * t - 0.5 * GRAVITY_M_S2 * t * t))
        u, v = project_3d_to_image(pos, cal)
        obs.append(RawBallObservation(frame_idx=fidx, timestamp_s=t, u=u, v=v, confidence=0.9))

    pts, arcs = solve_3d_trajectories(obs, cal, fps, apply_air_drag=False)
    assert len(arcs) == 1
    assert abs(arcs[0].speed_kmh - true_speed_kmh) / true_speed_kmh < 0.10
    assert all(abs(p.y_m) <= 16.0 and abs(p.x_m) <= 9.0 for p in pts)


def test_itf_air_drag_serve_launch_speed_recovery() -> None:
    """
    A real 188 km/h serve decelerates under ITF aerodynamic drag (k_d = 0.0185 m^-1)
    across 17.6m to the service box. With apply_air_drag=True, launch speed must recover ~188 km/h.
    """
    corners, _, _, _ = _synthetic_camera_corners()
    cal = compute_calibration_from_corners(corners, frame_width=1280, frame_height=720)

    fps = 25.0
    k_d = 0.0185
    p0 = np.array([1.2, -11.5, 2.55], dtype=np.float64)
    pb = np.array([-3.2, 5.5, 0.0], dtype=np.float64)
    vec = pb - p0
    D = float(np.linalg.norm(vec))
    u_dir = vec / D

    true_v0_kmh = 188.0
    v0 = true_v0_kmh / 3.6
    # Under exponential drag ds/dt = v0 * exp(-k_d * s), exact s(t) = ln(1 + k_d * v0 * t) / k_d
    t_bounce = (math.exp(k_d * D) - 1.0) / (k_d * v0)
    # Choose initial vz so ball lands at z=0 at t_bounce under gravity
    vz0 = (0.0 - p0[2] + 0.5 * GRAVITY_M_S2 * t_bounce * t_bounce) / t_bounce

    obs: list[RawBallObservation] = []
    n_f = int(round(t_bounce * fps))
    for fidx in range(n_f + 1):
        t = min(t_bounce, fidx / fps)
        s = math.log(1.0 + k_d * v0 * t) / k_d
        x = float(p0[0] + u_dir[0] * s)
        y = float(p0[1] + u_dir[1] * s)
        z = max(0.0, float(p0[2] + vz0 * t - 0.5 * GRAVITY_M_S2 * t * t))
        u, v = project_3d_to_image((x, y, z), cal)
        obs.append(RawBallObservation(frame_idx=fidx, timestamp_s=fidx / fps, u=u, v=v, confidence=0.95))

    # Append 6 post-bounce frames so the serve bounce vertex at f=n_f is observed cleanly
    v_bnc = v0 * math.exp(-k_d * D)
    vx_post = float(u_dir[0] * v_bnc * 0.72)
    vy_post = float(u_dir[1] * v_bnc * 0.72)
    vz_post = 6.2
    for step in range(1, 7):
        fidx = n_f + step
        tau = step / fps
        x = float(pb[0] + vx_post * tau)
        y = float(pb[1] + vy_post * tau)
        z = max(0.0, float(vz_post * tau - 0.5 * GRAVITY_M_S2 * tau * tau))
        u, v = project_3d_to_image((x, y, z), cal)
        obs.append(RawBallObservation(frame_idx=fidx, timestamp_s=fidx / fps, u=u, v=v, confidence=0.95))

    from app.schemas.models import PlayerTrackFrame

    # Provide server stance at baseline (as supplied by YOLOv8-Pose on real video)
    su, sv = project_3d_to_image((1.2, -11.5, 0.0), cal)
    server_tracks = [
        PlayerTrackFrame(
            frame_idx=0,
            timestamp_s=0.0,
            side="near",
            bbox=(su - 35.0, sv - 160.0, su + 35.0, sv),
            foot_x_m=1.2,
            foot_y_m=-11.5,
        )
    ]

    _, arcs_drag = solve_3d_trajectories(obs, cal, fps, player_tracks=server_tracks, apply_air_drag=True)
    _, arcs_vac = solve_3d_trajectories(obs, cal, fps, player_tracks=server_tracks, apply_air_drag=False)
    assert len(arcs_drag) == 1
    assert arcs_drag[0].bounce_frame is not None
    # Drag-compensated launch speed must sit within 8% of true 188 km/h and recover >20 km/h over vacuum mean
    rel_err = abs(arcs_drag[0].speed_kmh - true_v0_kmh) / true_v0_kmh
    assert rel_err < 0.08, f"Expected speed within 8% of {true_v0_kmh} km/h, got {arcs_drag[0].speed_kmh}"
    assert arcs_drag[0].speed_kmh > arcs_vac[0].speed_kmh + 20.0


def test_smooth_player_tracks_rejects_umpire_teleport() -> None:
    from app.cv.neural_tracker import smooth_player_tracks
    from app.schemas.models import PlayerTrackFrame

    fps = 25.0
    tracks: list[PlayerTrackFrame] = []
    for f in range(40):
        # Smoothly jogging far player at ~3.0 m/s
        x = -2.0 + 0.12 * f
        y = 11.2 - 0.04 * f
        # Inject a 3-frame umpire/sideline teleport at frames 18..20 (~65 m/s jump!)
        if f in (18, 19, 20):
            x, y = 6.2, 5.5
        tracks.append(
            PlayerTrackFrame(
                frame_idx=f,
                timestamp_s=round(f / fps, 3),
                side="far",
                bbox=(600.0 + f, 120.0, 640.0 + f, 190.0),
                foot_x_m=round(x, 3),
                foot_y_m=round(y, 3),
            )
        )

    smoothed = smooth_player_tracks(tracks, fps=fps)
    assert len(smoothed) == 40
    # Verify ZERO steps exceed 9.0 m/s and the umpire teleport is completely gone
    for i in range(1, len(smoothed)):
        sp = math.hypot(smoothed[i].foot_x_m - smoothed[i - 1].foot_x_m, smoothed[i].foot_y_m - smoothed[i - 1].foot_y_m) * fps
        assert sp <= 9.1, f"Step {i} too fast: {sp:.2f} m/s"
    assert abs(smoothed[19].foot_x_m - (-2.0 + 0.12 * 19)) < 0.8


def test_spike_outlier_removal_and_pose_shot_classification() -> None:
    from app.cv.ball_tracker import _remove_spike_outliers
    from app.cv.physics_3d import SolvedArc3D
    from app.cv.shot_classifier import classify_shots
    from app.schemas.models import BallPoint, PlayerTrackFrame

    # 1. Single-frame spike outlier gets cleanly stripped
    obs = [
        RawBallObservation(0, 0.00, 500.0, 250.0, 0.9),
        RawBallObservation(1, 0.04, 480.0, 245.0, 0.9),
        RawBallObservation(2, 0.08, 460.0, 120.0, 0.8),  # 120px spike!
        RawBallObservation(3, 0.12, 440.0, 235.0, 0.9),
        RawBallObservation(4, 0.16, 420.0, 230.0, 0.9),
    ]
    cleaned = _remove_spike_outliers(obs)
    assert [o.frame_idx for o in cleaned] == [0, 1, 3, 4]

    # 2. Pose-driven Serve + 2-Handed Backhand + Short Dropshot classification
    near_serve_pose = PlayerTrackFrame(
        frame_idx=0,
        timestamp_s=0.0,
        side="near",
        bbox=(700.0, 340.0, 790.0, 520.0),
        foot_x_m=1.5,
        foot_y_m=-11.0,
        pose_keypoints={
            "nose": (740.0, 395.0, 0.8),
            "l_shoulder": (730.0, 410.0, 0.8),
            "r_shoulder": (760.0, 410.0, 0.8),
            "l_wrist": (745.0, 345.0, 0.85),
            "r_wrist": (750.0, 340.0, 0.90),  # raised high above nose!
            "l_hip": (735.0, 455.0, 0.8),
            "r_hip": (758.0, 455.0, 0.8),
        },
    )
    near_2hbh_pose = PlayerTrackFrame(
        frame_idx=40,
        timestamp_s=1.6,
        side="near",
        bbox=(520.0, 380.0, 610.0, 520.0),
        foot_x_m=-1.2,
        foot_y_m=-10.2,
        pose_keypoints={
            "nose": (565.0, 400.0, 0.8),
            "l_shoulder": (550.0, 420.0, 0.85),
            "r_shoulder": (582.0, 420.0, 0.85),
            "l_wrist": (525.0, 455.0, 0.88),
            "r_wrist": (532.0, 456.0, 0.88),  # both wrists together on left (non-dominant) side!
            "l_hip": (555.0, 465.0, 0.8),
            "r_hip": (578.0, 465.0, 0.8),
        },
    )
    bp_s = BallPoint(frame_idx=0, timestamp_s=0.0, u=745.0, v=300.0, x_m=1.5, y_m=-11.0, z_m=2.6, speed_kmh=175.0, confidence=0.9)
    bp_bh = BallPoint(frame_idx=40, timestamp_s=1.6, u=510.0, v=450.0, x_m=-1.8, y_m=-10.2, z_m=0.9, speed_kmh=112.0, confidence=0.9)
    bp_ds = BallPoint(frame_idx=70, timestamp_s=2.8, u=435.0, v=375.0, x_m=-3.1, y_m=-5.1, z_m=0.6, speed_kmh=42.0, confidence=0.9)

    arcs = [
        SolvedArc3D(0, 0.0, 10, 0.4, 18, 0.72, "near", True, 175.0, 2.6, 0.25, (1.5, -11.0, 2.6), (-3.5, 5.5), True, "flat", 0.9, [bp_s]),
        SolvedArc3D(40, 1.6, 56, 2.24, 65, 2.6, "near", False, 112.0, 1.8, 0.55, (-1.8, -10.2, 0.9), (2.5, 9.2), True, "topspin", 0.9, [bp_bh]),
        SolvedArc3D(70, 2.8, 95, 3.8, 102, 4.08, "near", False, 42.0, 1.6, 0.75, (-3.1, -5.1, 0.6), (-3.7, 3.8), True, "flat", 0.9, [bp_ds]),
    ]
    shots = classify_shots(arcs, [near_serve_pose, near_2hbh_pose], "right", "right")
    assert [s.shot_type for s in shots] == ["serve", "backhand", "slice"]
