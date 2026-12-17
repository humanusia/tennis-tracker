from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.config import (
    GRAVITY_M_S2,
    HALF_DOUBLES_WIDTH_M,
    HALF_LENGTH_M,
    HALF_SINGLES_WIDTH_M,
    NET_HEIGHT_CENTER_M,
    NET_HEIGHT_POST_M,
    NET_POST_OFFSET_X_M,
    SERVICE_LINE_DIST_M,
    get_ffmpeg_path,
)
from app.schemas.models import CourtCorners, CourtPoint2D


@dataclass
class ScriptedShot:
    start_s: float
    end_s: float
    hit_pos: tuple[float, float, float]
    bounce_pos: tuple[float, float]
    end_pos: tuple[float, float, float]
    bounce_frac: float  # fraction of shot duration where bounce happens
    player: str  # "near" or "far"
    racket_side: str  # "right" or "left" relative to player


def _build_camera_matrices(width: int = 1280, height: int = 720) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    C = np.array([0.0, -21.5, 6.8], dtype=np.float64)
    target = np.array([0.0, 1.0, 0.2], dtype=np.float64)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    z_cam = target - C
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, up_world)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)

    R = np.vstack([x_cam, y_cam, z_cam])
    tvec = (-R @ C).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)

    f = 980.0
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, rvec, tvec, C


def _proj(pts_3d: list[tuple[float, float, float]], K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    arr = np.array(pts_3d, dtype=np.float64).reshape(-1, 1, 3)
    out, _ = cv2.projectPoints(arr, rvec, tvec, K, None)
    return out.reshape(-1, 2)


def _solve_segment_vel(p0: tuple[float, float, float], p1: tuple[float, float, float], dt: float) -> tuple[float, float, float]:
    vx = (p1[0] - p0[0]) / dt
    vy = (p1[1] - p0[1]) / dt
    vz = (p1[2] - p0[2] + 0.5 * GRAVITY_M_S2 * dt * dt) / dt
    return vx, vy, vz


def _eval_shot_pos(shot: ScriptedShot, t_s: float) -> Optional[tuple[float, float, float]]:
    if t_s < shot.start_s or t_s > shot.end_s:
        return None
    dur = shot.end_s - shot.start_s
    t_b = shot.start_s + dur * shot.bounce_frac
    b3 = (shot.bounce_pos[0], shot.bounce_pos[1], 0.0)
    if t_s <= t_b:
        dt = max(0.05, t_b - shot.start_s)
        vx, vy, vz = _solve_segment_vel(shot.hit_pos, b3, dt)
        tau = t_s - shot.start_s
        x = shot.hit_pos[0] + vx * tau
        y = shot.hit_pos[1] + vy * tau
        z = max(0.0, shot.hit_pos[2] + vz * tau - 0.5 * GRAVITY_M_S2 * tau * tau)
        return x, y, z
    dt = max(0.05, shot.end_s - t_b)
    vx, vy, vz = _solve_segment_vel(b3, shot.end_pos, dt)
    tau = t_s - t_b
    x = b3[0] + vx * tau
    y = b3[1] + vy * tau
    z = max(0.0, vz * tau - 0.5 * GRAVITY_M_S2 * tau * tau)
    return x, y, z


def _render_static_court_bg(width: int, height: int, K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Dark stadium backdrop gradient
    for y in range(height):
        alpha = y / float(height)
        img[y, :] = (
            int(28 + 16 * alpha),
            int(22 + 18 * alpha),
            int(16 + 10 * alpha),
        )

    # Outer green court apron
    apron_3d = [
        (-8.6, 16.5, 0.0),
        (8.6, 16.5, 0.0),
        (8.6, -16.5, 0.0),
        (-8.6, -16.5, 0.0),
    ]
    apron_2d = _proj(apron_3d, K, rvec, tvec).astype(np.int32)
    cv2.fillConvexPoly(img, apron_2d, (64, 96, 44), lineType=cv2.LINE_AA)

    # Inner US Open Blue court surface
    court_3d = [
        (-HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0),
        (HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0),
        (HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
        (-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
    ]
    court_2d = _proj(court_3d, K, rvec, tvec).astype(np.int32)
    cv2.fillConvexPoly(img, court_2d, (150, 88, 38), lineType=cv2.LINE_AA)

    # Subtle realistic hard-court grain
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # White ITF lines
    lines_3d = [
        ((-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (-HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0)),
        ((HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0)),
        ((-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0)),
        ((-HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0), (HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0)),
        ((-HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (-HALF_SINGLES_WIDTH_M, HALF_LENGTH_M, 0.0)),
        ((HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (HALF_SINGLES_WIDTH_M, HALF_LENGTH_M, 0.0)),
        ((-HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M, 0.0), (HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M, 0.0)),
        ((-HALF_SINGLES_WIDTH_M, SERVICE_LINE_DIST_M, 0.0), (HALF_SINGLES_WIDTH_M, SERVICE_LINE_DIST_M, 0.0)),
        ((0.0, -SERVICE_LINE_DIST_M, 0.0), (0.0, SERVICE_LINE_DIST_M, 0.0)),
        ((0.0, -HALF_LENGTH_M, 0.0), (0.0, -HALF_LENGTH_M + 0.2, 0.0)),
        ((0.0, HALF_LENGTH_M, 0.0), (0.0, HALF_LENGTH_M - 0.2, 0.0)),
    ]
    for p1, p2 in lines_3d:
        pts = _proj([p1, p2], K, rvec, tvec).astype(np.int32)
        cv2.line(img, tuple(pts[0]), tuple(pts[1]), (242, 242, 242), 3, cv2.LINE_AA)

    # Net dark translucent band + white top tape + posts
    net_quad_3d = [
        (-NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M),
        (0.0, 0.0, NET_HEIGHT_CENTER_M),
        (NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M),
        (NET_POST_OFFSET_X_M, 0.0, 0.05),
        (-NET_POST_OFFSET_X_M, 0.0, 0.05),
    ]
    net_2d = _proj(net_quad_3d, K, rvec, tvec).astype(np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [net_2d], (25, 25, 25))
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)

    cv2.line(img, tuple(net_2d[0]), tuple(net_2d[1]), (245, 245, 245), 3, cv2.LINE_AA)
    cv2.line(img, tuple(net_2d[1]), tuple(net_2d[2]), (245, 245, 245), 3, cv2.LINE_AA)
    # Net posts
    posts = _proj(
        [
            (-NET_POST_OFFSET_X_M, 0.0, 0.0),
            (-NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M),
            (NET_POST_OFFSET_X_M, 0.0, 0.0),
            (NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M),
        ],
        K,
        rvec,
        tvec,
    ).astype(np.int32)
    cv2.line(img, tuple(posts[0]), tuple(posts[1]), (45, 45, 45), 4, cv2.LINE_AA)
    cv2.line(img, tuple(posts[2]), tuple(posts[3]), (45, 45, 45), 4, cv2.LINE_AA)

    return img


def _draw_player(
    frame: np.ndarray,
    pos_xy: tuple[float, float],
    jersey_bgr: tuple[int, int, int],
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    swing_phase: float = 0.0,
    racket_side: float = 1.0,
) -> None:
    px, py = pos_xy
    pts = _proj(
        [
            (px - 0.16, py, 0.0),     # 0 left foot
            (px + 0.16, py, 0.0),     # 1 right foot
            (px, py, 0.88),           # 2 hip
            (px, py, 1.46),           # 3 shoulder
            (px, py, 1.72),           # 4 head
            (px + racket_side * 0.48, py + swing_phase * 0.25, 1.25),  # 5 racket hand
        ],
        K,
        rvec,
        tvec,
    ).astype(np.int32)

    lf, rf, hip, sh, head, hand = [tuple(p) for p in pts]
    scale = max(0.35, min(1.5, abs(head[1] - hip[1]) / 36.0))
    lw = max(2, int(round(5 * scale)))

    # Shadow
    cv2.ellipse(frame, (int(0.5 * (lf[0] + rf[0])), lf[1]), (int(18 * scale), int(6 * scale)), 0, 0, 360, (35, 50, 28), -1)
    # Legs
    cv2.line(frame, lf, hip, (215, 215, 225), lw, cv2.LINE_AA)
    cv2.line(frame, rf, hip, (215, 215, 225), lw, cv2.LINE_AA)
    # Torso
    cv2.line(frame, hip, sh, jersey_bgr, max(3, int(round(11 * scale))), cv2.LINE_AA)
    # Head
    cv2.circle(frame, head, max(4, int(round(7.5 * scale))), (140, 175, 220), -1, cv2.LINE_AA)
    # Racket arm + head
    cv2.line(frame, sh, hand, (140, 175, 220), max(2, int(round(4 * scale))), cv2.LINE_AA)
    r_tip = (int(hand[0] + racket_side * 12 * scale), int(hand[1] - 10 * scale))
    cv2.line(frame, hand, r_tip, (30, 30, 30), max(1, int(round(2 * scale))), cv2.LINE_AA)
    cv2.ellipse(frame, r_tip, (max(3, int(6 * scale)), max(4, int(9 * scale))), 25, 0, 360, (40, 40, 40), 2, cv2.LINE_AA)


def generate_demo_match(output_mp4_path: str | Path) -> tuple[Path, CourtCorners]:
    """
    Generate a 1280x720 @ 30fps, 14-second synthetic 3D tennis match MP4
    with 2 distinct rallies separated by realistic dead time, animated players,
    and true 3D gravity ball physics.
    """
    out_path = Path(output_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height, fps = 1280, 720, 30.0
    total_frames = int(14.0 * fps)
    K, rvec, tvec, _ = _build_camera_matrices(width, height)
    bg = _render_static_court_bg(width, height, K, rvec, tvec)

    # Canonical ground-truth doubles corners for reference/tests
    corners_3d = [
        (-HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0),
        (HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0),
        (HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
        (-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
    ]
    c_2d = _proj(corners_3d, K, rvec, tvec)
    gt_corners = CourtCorners(
        far_left=CourtPoint2D(x=float(c_2d[0][0]), y=float(c_2d[0][1])),
        far_right=CourtPoint2D(x=float(c_2d[1][0]), y=float(c_2d[1][1])),
        near_right=CourtPoint2D(x=float(c_2d[2][0]), y=float(c_2d[2][1])),
        near_left=CourtPoint2D(x=float(c_2d[3][0]), y=float(c_2d[3][1])),
    )

    # Scripted 2-rally match (Rally 1: 0.45s - 7.35s, Dead time: 7.35s - 9.75s, Rally 2: 9.75s - 13.55s)
    shots = [
        # Rally 1 (fast realistic serve ~150 km/h, crisp groundstrokes & volley)
        ScriptedShot(
            start_s=0.45, end_s=1.25,
            hit_pos=(0.9, -11.8, 2.55), bounce_pos=(-2.1, 4.9), end_pos=(-3.1, 10.7, 0.95),
            bounce_frac=0.52, player="near", racket_side="right",
        ),
        ScriptedShot(
            start_s=1.25, end_s=2.65,
            hit_pos=(-3.1, 10.7, 0.95), bounce_pos=(2.1, -6.9), end_pos=(2.8, -11.0, 0.92),
            bounce_frac=0.68, player="far", racket_side="right",
        ),
        ScriptedShot(
            start_s=2.65, end_s=3.90,
            hit_pos=(2.8, -11.0, 0.92), bounce_pos=(-2.5, 8.9), end_pos=(-3.1, 11.3, 0.80),
            bounce_frac=0.72, player="near", racket_side="right",
        ),
        ScriptedShot(
            start_s=3.90, end_s=5.30,
            hit_pos=(-3.1, 11.3, 0.80), bounce_pos=(0.7, -2.0), end_pos=(1.2, -3.9, 1.15),
            bounce_frac=0.76, player="far", racket_side="right",
        ),
        ScriptedShot(
            start_s=5.30, end_s=6.65,
            hit_pos=(1.2, -3.9, 1.15), bounce_pos=(-3.3, 7.8), end_pos=(-4.5, 13.4, 0.55),
            bounce_frac=0.64, player="near", racket_side="right",
        ),
        # Rally 2 (after 2.85s dead time pause!)
        ScriptedShot(
            start_s=9.50, end_s=10.35,
            hit_pos=(-0.8, 11.8, 2.50), bounce_pos=(2.0, -4.8), end_pos=(2.9, -10.9, 0.90),
            bounce_frac=0.52, player="far", racket_side="right",
        ),
        ScriptedShot(
            start_s=10.35, end_s=12.10,
            hit_pos=(2.9, -10.9, 0.90), bounce_pos=(0.2, 2.4), end_pos=(0.4, 4.1, 2.38),
            bounce_frac=0.80, player="near", racket_side="right",
        ),
        ScriptedShot(
            start_s=12.10, end_s=13.30,
            hit_pos=(0.4, 4.1, 2.38), bounce_pos=(-2.6, -8.6), end_pos=(-3.7, -13.6, 0.65),
            bounce_frac=0.64, player="far", racket_side="right",
        ),
    ]

    def interp_player_pos(t_s: float, side: str) -> tuple[float, float]:
        # Keyframes for smooth realistic footwork
        if side == "near":
            kfs = [
                (0.0, -0.35, -12.35),
                (0.45, 0.35, -12.0),
                (1.25, 0.6, -11.5),
                (2.65, 2.25, -11.1),
                (4.0, 1.2, -8.2),
                (5.30, 0.65, -4.0),
                (7.2, 0.2, -10.0),
                (9.50, 1.4, -11.8),
                (10.35, 2.35, -11.0),
                (14.0, 0.5, -11.8),
            ]
        else:
            kfs = [
                (0.0, 0.25, 12.45),
                (0.45, -1.2, 11.7),
                (1.25, -3.75, 10.8),
                (2.7, -1.6, 11.4),
                (3.90, -3.7, 11.4),
                (5.4, -1.8, 10.5),
                (8.0, -0.2, 12.0),
                (9.50, -0.3, 12.0),
                (11.1, 0.1, 7.5),
                (12.10, 0.8, 4.2),
                (14.0, 0.4, 8.5),
            ]

        for i in range(len(kfs) - 1):
            t0, x0, y0 = kfs[i]
            t1, x1, y1 = kfs[i + 1]
            if t0 <= t_s <= t1:
                a = (t_s - t0) / max(1e-6, t1 - t0)
                return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
        return kfs[-1][1], kfs[-1][2]

    ffmpeg_exe = get_ffmpeg_path()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", f"{fps}",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for fidx in range(total_frames):
            t_s = fidx / fps
            frame = bg.copy()

            near_xy = interp_player_pos(t_s, "near")
            far_xy = interp_player_pos(t_s, "far")

            # Draw far player first (painter's algorithm)
            _draw_player(frame, far_xy, (42, 72, 225), K, rvec, tvec, swing_phase=-1.0, racket_side=-1.0)

            # Find active ball position
            ball_pos: Optional[tuple[float, float, float]] = None
            for sh in shots:
                pos = _eval_shot_pos(sh, t_s)
                if pos is not None:
                    ball_pos = pos
                    break

            # Draw ball shadow + optic-yellow ball if ball is beyond near player or in flight
            if ball_pos is not None:
                bx, by, bz = ball_pos
                # Ground shadow
                sh_2d = _proj([(bx, by, 0.0)], K, rvec, tvec)[0]
                b_2d = _proj([(bx, by, bz)], K, rvec, tvec)[0]
                dist_cam = math.hypot(bx, by + 21.5)
                radius_px = max(4, min(11, int(round(135.0 / max(8.0, dist_cam)))))

                sx, sy = int(round(sh_2d[0])), int(round(sh_2d[1]))
                if 0 <= sx < width and 0 <= sy < height:
                    cv2.ellipse(frame, (sx, sy), (max(3, radius_px), max(2, radius_px // 2)), 0, 0, 360, (32, 46, 24), -1)

                bu, bv = int(round(b_2d[0])), int(round(b_2d[1]))
                if 0 <= bu < width and 0 <= bv < height:
                    # Bright optic-yellow tennis ball (BGR: 48, 246, 226)
                    cv2.circle(frame, (bu, bv), radius_px, (48, 246, 226), -1, cv2.LINE_AA)
                    cv2.circle(frame, (bu, bv), radius_px, (30, 180, 160), 1, cv2.LINE_AA)

            # Draw near player
            _draw_player(frame, near_xy, (235, 165, 45), K, rvec, tvec, swing_phase=1.0, racket_side=1.0)

            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait(timeout=60)
        if ret != 0:
            raise RuntimeError(f"FFmpeg demo encoding failed ({ret}): {stderr_bytes.decode(errors='ignore')}")
    finally:
        if proc.poll() is None:
            proc.kill()

    return out_path, gt_corners
