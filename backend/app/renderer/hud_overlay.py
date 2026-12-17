from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.cv.court_geometry import COURT_WIREFRAME_SEGMENTS_3D, project_3d_batch
from app.schemas.models import (
    BallPoint,
    OverlayOptions,
    ProjectAnalysis,
    ShotEvent,
    ShotType,
)

# Shot colors in RGB (for Pillow) and BGR (for OpenCV)
SHOT_COLORS_RGB: dict[ShotType, tuple[int, int, int]] = {
    "serve": (245, 158, 11),     # Amber
    "forehand": (56, 189, 248),  # Sky Cyan
    "backhand": (167, 139, 250), # Violet
    "volley": (251, 113, 133),   # Rose
    "overhead": (251, 146, 60),  # Orange
    "slice": (52, 211, 153),     # Emerald
    "unknown": (148, 163, 184),  # Slate
}

SHOT_COLORS_BGR: dict[ShotType, tuple[int, int, int]] = {
    k: (v[2], v[1], v[0]) for k, v in SHOT_COLORS_RGB.items()
}


@lru_cache(maxsize=32)
def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def find_active_shot(shots: list[ShotEvent], frame_idx: int) -> Optional[ShotEvent]:
    """Return the shot spanning `frame_idx` (preferring newly struck shot on hit boundary), or latest within 1.5s."""
    for s in reversed(shots):
        if s.hit_frame <= frame_idx <= s.end_frame:
            return s
    prev = [s for s in shots if s.hit_frame <= frame_idx]
    if prev:
        last = prev[-1]
        if frame_idx - last.end_frame <= 45:
            return last
    return None


def _clamp_monotone_tangents(d: float, m1: float, m2: float) -> tuple[float, float]:
    """Fritsch-Carlson 1D monotone tangent clamp guaranteeing zero cubic Hermite overshoot."""
    if abs(d) < 1e-8:
        return 0.0, 0.0
    if m1 * d < 0.0:
        m1 = 0.0
    if m2 * d < 0.0:
        m2 = 0.0
    a = m1 / d
    b = m2 / d
    s2 = a * a + b * b
    if s2 > 9.0:
        tau = 3.0 / math.sqrt(s2)
        m1 *= tau
        m2 *= tau
    return m1, m2


def _hermite_1d(v0: float, v1: float, v2: float, v3: float, dt0: float, dt1: float, dt2: float, u: float) -> float:
    """Evaluate zero-overshoot centripetal Hermite value at u in [0, 1] across [v1, v2]."""
    c1 = (v1 - v0) / dt0 - (v2 - v0) / (dt0 + dt1) + (v2 - v1) / dt1
    c2 = (v2 - v1) / dt1 - (v3 - v1) / (dt1 + dt2) + (v3 - v2) / dt2
    m1, m2 = _clamp_monotone_tangents(v2 - v1, dt1 * c1, dt1 * c2)
    u2 = u * u
    u3 = u2 * u
    return (
        (2.0 * u3 - 3.0 * u2 + 1.0) * v1
        + (u3 - 2.0 * u2 + u) * m1
        + (-2.0 * u3 + 3.0 * u2) * v2
        + (u3 - u2) * m2
    )


def find_ball_at_frame(
    ball_track: list[BallPoint],
    frame_idx: int,
    max_gap_frames: int = 10,
) -> Optional[BallPoint]:
    """Return exact BallPoint at frame_idx, or smoothly interpolate across short occlusion gaps (<=max_gap_frames)."""
    n = len(ball_track)
    if n == 0:
        return None
    cos_kink_32 = math.cos(math.radians(32.0))
    for idx, b in enumerate(ball_track):
        if b.frame_idx == frame_idx:
            return b
        if b.frame_idx > frame_idx:
            if idx > 0:
                prev_b = ball_track[idx - 1]
                gap = b.frame_idx - prev_b.frame_idx
                if 0 < gap <= max_gap_frames:
                    a = (frame_idx - prev_b.frame_idx) / float(gap)
                    p0 = (
                        ball_track[idx - 2]
                        if idx >= 2 and (prev_b.frame_idx - ball_track[idx - 2].frame_idx) <= max_gap_frames
                        else None
                    )
                    p3 = (
                        ball_track[idx + 1]
                        if (idx + 1) < n and (ball_track[idx + 1].frame_idx - b.frame_idx) <= max_gap_frames
                        else None
                    )
                    # Check 2D turn angles at prev_b and b so we never curve across a hit or bounce kink
                    if p0 is not None:
                        v1x, v1y = prev_b.u - p0.u, prev_b.v - p0.v
                        v2x, v2y = b.u - prev_b.u, b.v - prev_b.v
                        s1, s2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                        if s1 > 0.25 and s2 > 0.25 and ((v1x * v2x + v1y * v2y) / (s1 * s2)) < cos_kink_32:
                            p0 = None
                    if p3 is not None:
                        v1x, v1y = b.u - prev_b.u, b.v - prev_b.v
                        v2x, v2y = p3.u - b.u, p3.v - b.v
                        s1, s2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                        if s1 > 0.25 and s2 > 0.25 and ((v1x * v2x + v1y * v2y) / (s1 * s2)) < cos_kink_32:
                            p3 = None

                    u0 = p0.u if p0 is not None else (2.0 * prev_b.u - b.u)
                    v0 = p0.v if p0 is not None else (2.0 * prev_b.v - b.v)
                    u3 = p3.u if p3 is not None else (2.0 * b.u - prev_b.u)
                    v3 = p3.v if p3 is not None else (2.0 * b.v - prev_b.v)

                    dt0 = max(1e-3, math.sqrt(math.hypot(prev_b.u - u0, prev_b.v - v0)))
                    dt1 = max(1e-3, math.sqrt(math.hypot(b.u - prev_b.u, b.v - prev_b.v)))
                    dt2 = max(1e-3, math.sqrt(math.hypot(u3 - b.u, v3 - b.v)))

                    x0 = p0.x_m if p0 is not None else (2.0 * prev_b.x_m - b.x_m)
                    y0 = p0.y_m if p0 is not None else (2.0 * prev_b.y_m - b.y_m)
                    z0 = p0.z_m if p0 is not None else (2.0 * prev_b.z_m - b.z_m)
                    x3 = p3.x_m if p3 is not None else (2.0 * b.x_m - prev_b.x_m)
                    y3 = p3.y_m if p3 is not None else (2.0 * b.y_m - prev_b.y_m)
                    z3 = p3.z_m if p3 is not None else (2.0 * b.z_m - prev_b.z_m)

                    return BallPoint(
                        frame_idx=frame_idx,
                        timestamp_s=round(prev_b.timestamp_s + a * (b.timestamp_s - prev_b.timestamp_s), 3),
                        u=round(_hermite_1d(u0, prev_b.u, b.u, u3, dt0, dt1, dt2, a), 2),
                        v=round(_hermite_1d(v0, prev_b.v, b.v, v3, dt0, dt1, dt2, a), 2),
                        x_m=round(_hermite_1d(x0, prev_b.x_m, b.x_m, x3, dt0, dt1, dt2, a), 3),
                        y_m=round(_hermite_1d(y0, prev_b.y_m, b.y_m, y3, dt0, dt1, dt2, a), 3),
                        z_m=round(max(0.0, _hermite_1d(z0, prev_b.z_m, b.z_m, z3, dt0, dt1, dt2, a)), 3),
                        speed_kmh=round(prev_b.speed_kmh + a * (b.speed_kmh - prev_b.speed_kmh), 1),
                        confidence=round(min(prev_b.confidence, b.confidence) * 0.85, 3),
                        is_interpolated=True,
                    )
            return None
    return None


def _catmull_rom_subdivide(
    pts: list[tuple[float, float]],
    steps: int = 6,
    kink_mask: Optional[list[bool]] = None,
) -> list[tuple[float, float]]:
    """
    Centripetal Catmull-Rom (alpha=0.5) spline subdivision with kink clamping at sharp
    hit/bounce turns (>32 deg) and Fritsch-Carlson overshoot clamping (zero loops/ears).
    """
    raw_n = len(pts)
    if raw_n < 2 or steps <= 1:
        return list(pts)

    has_mask = kink_mask is not None and len(kink_mask) == raw_n
    clean_pts: list[tuple[float, float]] = [pts[0]]
    clean_kinks: list[bool] = [bool(kink_mask[0]) if has_mask else False]
    for idx in range(1, raw_n):
        px, py = pts[idx]
        kx = bool(kink_mask[idx]) if has_mask else False
        dx = px - clean_pts[-1][0]
        dy = py - clean_pts[-1][1]
        d2 = dx * dx + dy * dy
        if d2 < 0.0144 and idx < raw_n - 1:  # deduplicate <0.12px micro-jitter
            if kx:
                clean_kinks[-1] = True
            continue
        if idx == raw_n - 1 and d2 < 1e-8 and len(clean_pts) > 1:
            clean_pts[-1] = (px, py)
            if kx:
                clean_kinks[-1] = True
            continue
        clean_pts.append((px, py))
        clean_kinks.append(kx)

    n = len(clean_pts)
    if n < 2:
        return list(pts)
    if n == 2:
        p_a, p_b = clean_pts[0], clean_pts[1]
        return [
            (p_a[0] + (s / float(steps)) * (p_b[0] - p_a[0]), p_a[1] + (s / float(steps)) * (p_b[1] - p_a[1]))
            for s in range(steps + 1)
        ]

    # Clamp kinks at sharp bounce/hit turns (> 32 deg) as well as any explicit hit/bounce flags
    cos_kink_32 = math.cos(math.radians(32.0))
    is_kink = list(clean_kinks)
    is_kink[0] = True
    is_kink[-1] = True
    for i in range(1, n - 1):
        if is_kink[i]:
            continue
        v1x, v1y = clean_pts[i][0] - clean_pts[i - 1][0], clean_pts[i][1] - clean_pts[i - 1][1]
        v2x, v2y = clean_pts[i + 1][0] - clean_pts[i][0], clean_pts[i + 1][1] - clean_pts[i][1]
        s1 = math.hypot(v1x, v1y)
        s2 = math.hypot(v2x, v2y)
        if s1 > 0.2 and s2 > 0.2:
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (s1 * s2)))
            if cos_a < cos_kink_32:
                is_kink[i] = True

    out: list[tuple[float, float]] = []
    for i in range(n - 1):
        p1 = clean_pts[i]
        p2 = clean_pts[i + 1]
        p0 = (2.0 * p1[0] - p2[0], 2.0 * p1[1] - p2[1]) if is_kink[i] else clean_pts[i - 1]
        p3 = (2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1]) if is_kink[i + 1] else clean_pts[i + 2]

        # Centripetal knot spacing: dt = ||P_{k+1} - P_k||^alpha with alpha = 0.5
        dt0 = max(1e-3, math.sqrt(math.hypot(p1[0] - p0[0], p1[1] - p0[1])))
        dt1 = max(1e-3, math.sqrt(math.hypot(p2[0] - p1[0], p2[1] - p1[1])))
        dt2 = max(1e-3, math.sqrt(math.hypot(p3[0] - p2[0], p3[1] - p2[1])))

        c1x = (p1[0] - p0[0]) / dt0 - (p2[0] - p0[0]) / (dt0 + dt1) + (p2[0] - p1[0]) / dt1
        c2x = (p2[0] - p1[0]) / dt1 - (p3[0] - p1[0]) / (dt1 + dt2) + (p3[0] - p2[0]) / dt2
        m1x, m2x = _clamp_monotone_tangents(p2[0] - p1[0], dt1 * c1x, dt1 * c2x)

        c1y = (p1[1] - p0[1]) / dt0 - (p2[1] - p0[1]) / (dt0 + dt1) + (p2[1] - p1[1]) / dt1
        c2y = (p2[1] - p1[1]) / dt1 - (p3[1] - p1[1]) / (dt1 + dt2) + (p3[1] - p2[1]) / dt2
        m1y, m2y = _clamp_monotone_tangents(p2[1] - p1[1], dt1 * c1y, dt1 * c2y)

        for s in range(steps):
            u = s / float(steps)
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            out.append(
                (
                    h00 * p1[0] + h10 * m1x + h01 * p2[0] + h11 * m2x,
                    h00 * p1[1] + h10 * m1y + h01 * p2[1] + h11 * m2y,
                )
            )
    out.append(clean_pts[-1])
    return out


def _infer_fps_from_analysis(analysis: ProjectAnalysis) -> float:
    for b in reversed(analysis.ball_track):
        if b.frame_idx >= 5 and b.timestamp_s > 0.05:
            fps_est = b.frame_idx / b.timestamp_s
            if 10.0 <= fps_est <= 120.0:
                return fps_est
    for s in reversed(analysis.shots):
        if s.end_frame >= 5 and s.end_time_s > 0.05:
            fps_est = s.end_frame / s.end_time_s
            if 10.0 <= fps_est <= 120.0:
                return fps_est
    return 25.0


def _resolve_rally_start_bounds(
    analysis: ProjectAnalysis,
    frame_idx: int,
    fps: float,
) -> Optional[tuple[int, float]]:
    """
    Return `(min_frame_idx, min_timestamp_s)` for the rally active at `frame_idx`,
    or `None` when `frame_idx` falls in dead time outside active rallies.
    """
    curr_t = frame_idx / fps if fps > 0 else 0.0
    min_frame = 0
    min_time_s = -1.0

    if analysis.rallies:
        matched_rally = None
        for r in analysis.rallies:
            if (r.start_time_s - 0.08) <= curr_t <= (r.end_time_s + 0.16):
                matched_rally = r
                break
        if matched_rally is None:
            return None
        min_time_s = matched_rally.start_time_s - 0.04
        min_frame = max(0, int(math.floor(min_time_s * fps)))

    if analysis.shots:
        sorted_shots = sorted(analysis.shots, key=lambda s: s.hit_frame)
        groups: list[list[ShotEvent]] = [[sorted_shots[0]]]
        for shot in sorted_shots[1:]:
            prev = groups[-1][-1]
            if (shot.hit_time_s - prev.end_time_s) <= 1.85 and (shot.hit_frame - prev.end_frame) <= int(round(1.95 * fps)):
                groups[-1].append(shot)
            else:
                groups.append([shot])

        pre_frames = max(10, int(round(0.45 * fps)))
        post_frames = max(12, int(round(0.65 * fps)))
        matched_grp = False
        for g_idx, grp in enumerate(groups):
            g_start = max(0, grp[0].hit_frame - pre_frames)
            if g_idx > 0:
                g_start = max(g_start, groups[g_idx - 1][-1].end_frame + 2)
            g_end = grp[-1].end_frame + post_frames
            if g_idx + 1 < len(groups):
                g_end = min(g_end, max(grp[-1].end_frame + 1, groups[g_idx + 1][0].hit_frame - pre_frames - 1))
            if g_start <= frame_idx <= g_end:
                min_frame = max(min_frame, g_start)
                matched_grp = True
                break
        if not matched_grp:
            return None

    return min_frame, min_time_s


def extract_active_rally_ribbon(
    analysis: ProjectAnalysis,
    frame_idx: int,
    window_frames: int = 10,
    max_gap_frames: int = 5,
) -> list[BallPoint]:
    """
    Extract active ball trajectory ribbon (~10 frames / ~0.33s comet trail) strictly bounded to the current rally
    and broken across any dead-ball gap (>max_gap_frames) or cross-court reset.
    """
    if not analysis.ball_track:
        return []
    fps = _infer_fps_from_analysis(analysis)
    bounds = _resolve_rally_start_bounds(analysis, frame_idx, fps)
    if bounds is None:
        return []
    rally_min_frame, rally_min_time_s = bounds

    lo_frame = max(frame_idx - window_frames, rally_min_frame)
    ribbon_raw = [
        b
        for b in analysis.ball_track
        if lo_frame <= b.frame_idx <= frame_idx and b.timestamp_s >= rally_min_time_s
    ]
    if not ribbon_raw:
        return []

    chains: list[list[BallPoint]] = []
    for bp in ribbon_raw:
        if not chains:
            chains.append([bp])
        else:
            prev_bp = chains[-1][-1]
            f_gap = bp.frame_idx - prev_bp.frame_idx
            court_jump_m = math.hypot(bp.x_m - prev_bp.x_m, bp.y_m - prev_bp.y_m)
            if f_gap > max_gap_frames or court_jump_m > 10.5:
                chains.append([bp])
            else:
                chains[-1].append(bp)

    active_chain = chains[-1] if chains else []
    if not active_chain or (frame_idx - active_chain[-1].frame_idx) > max_gap_frames:
        return []

    # Anchor leading tip seamlessly to current interpolated/exact ball when within rally & gap limit
    if active_chain[-1].frame_idx < frame_idx:
        curr_ball = find_ball_at_frame(analysis.ball_track, frame_idx, max_gap_frames=max_gap_frames)
        if (
            curr_ball is not None
            and curr_ball.timestamp_s >= rally_min_time_s
            and math.hypot(curr_ball.x_m - active_chain[-1].x_m, curr_ball.y_m - active_chain[-1].y_m) <= 10.5
        ):
            active_chain.append(curr_ball)

    return active_chain


def draw_ar_court_and_ball(
    frame_bgr: np.ndarray,
    analysis: ProjectAnalysis,
    frame_idx: int,
    active_shot: Optional[ShotEvent],
    overlays: OverlayOptions,
) -> np.ndarray:
    """Draw AR court lines, short thin ball-locked Catmull-Rom comet trail, and optional player boxes on main video."""
    out = frame_bgr.copy()
    cal = analysis.calibration

    if overlays.show_ar_court:
        ar_layer = out.copy()
        for p1, p2 in COURT_WIREFRAME_SEGMENTS_3D:
            pts = project_3d_batch([p1, p2], cal).astype(np.int32)
            cv2.line(ar_layer, tuple(pts[0]), tuple(pts[1]), (100, 230, 190), 2, cv2.LINE_AA)
        out = cv2.addWeighted(ar_layer, 0.35, out, 0.65, 0)

    if overlays.show_player_boxes:
        for pt in analysis.player_tracks:
            if pt.frame_idx == frame_idx:
                x1, y1, x2, y2 = [int(round(v)) for v in pt.bbox]
                col = (248, 189, 56) if pt.side == "near" else (133, 113, 251)
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(
                    out,
                    pt.side.upper(),
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    col,
                    1,
                    cv2.LINE_AA,
                )

    # Note: No bounce landing circles on the main court camera view (clean broadcast video;
    # solid bounce dots are rendered exclusively on the Top View & Side View panels).

    if overlays.show_ball_trail:
        trail_len = min(7, max(5, int(round(overlays.trail_length_frames * 0.42))))
        # Anchor tip strictly to curr_ball with <=5-frame gap tolerance (never stretches across cuts)
        curr_ball = find_ball_at_frame(analysis.ball_track, frame_idx, max_gap_frames=5)
        fps = _infer_fps_from_analysis(analysis)
        bounds = _resolve_rally_start_bounds(analysis, frame_idx, fps)

        if curr_ball is not None and bounds is not None:
            rally_min_frame, rally_min_time_s = bounds
            lo_f = max(frame_idx - trail_len, rally_min_frame)
            trail_pts = [
                b
                for b in analysis.ball_track
                if lo_f <= b.frame_idx < frame_idx and b.timestamp_s >= rally_min_time_s
            ]
            if curr_ball.timestamp_s >= rally_min_time_s:
                trail_pts.append(curr_ball)

            # Split into contiguous flight chains breaking cleanly across any gap > 5 frames
            chains: list[list[BallPoint]] = []
            for bp in trail_pts:
                if not chains:
                    chains.append([bp])
                else:
                    prev_bp = chains[-1][-1]
                    jump = math.hypot(bp.u - prev_bp.u, bp.v - prev_bp.v)
                    if (bp.frame_idx - prev_bp.frame_idx) > 5 or jump > 260.0:
                        chains.append([bp])
                    else:
                        chains[-1].append(bp)

            active_chain = chains[-1] if chains else []
            if len(active_chain) >= 2 and active_chain[-1].frame_idx == frame_idx:
                kink_frames = {s.hit_frame for s in analysis.shots} | {
                    s.bounce_frame for s in analysis.shots if s.bounce_frame is not None
                }
                kink_mask = [p.frame_idx in kink_frames for p in active_chain]
                ctrl_2d = [(p.u, p.v) for p in active_chain]
                ctrl_2d[-1] = (curr_ball.u, curr_ball.v)
                smooth_pts = _catmull_rom_subdivide(ctrl_2d, steps=6, kink_mask=kink_mask)
                n_sp = len(smooth_pts)

                if n_sp >= 2:
                    h_img, w_img = out.shape[:2]
                    xs = [p[0] for p in smooth_pts]
                    ys = [p[1] for p in smooth_pts]
                    rx0 = max(0, int(math.floor(min(xs))) - 6)
                    ry0 = max(0, int(math.floor(min(ys))) - 6)
                    rx1 = min(w_img, int(math.ceil(max(xs))) + 7)
                    ry1 = min(h_img, int(math.ceil(max(ys))) + 7)

                    if rx1 > rx0 and ry1 > ry0:
                        rw, rh = rx1 - rx0, ry1 - ry0
                        glow_mask = np.zeros((rh, rw), dtype=np.uint8)
                        core_mask = np.zeros((rh, rw), dtype=np.uint8)

                        for i in range(1, n_sp):
                            u_prog = i / float(n_sp - 1)
                            pt0 = (int(round(smooth_pts[i - 1][0])) - rx0, int(round(smooth_pts[i - 1][1])) - ry0)
                            pt1 = (int(round(smooth_pts[i][0])) - rx0, int(round(smooth_pts[i][1])) - ry0)

                            # Subtle narrow anti-aliased glow (2..3px, low alpha)
                            glow_a = int(round(255.0 * 0.20 * (u_prog ** 1.35)))
                            if glow_a > 1:
                                glow_w = 2 if u_prog < 0.58 else 3
                                cv2.line(glow_mask, pt0, pt1, glow_a, glow_w, cv2.LINE_AA)

                            # Crisp thin core tapering cleanly from 1px tail to 2px tip (NO ball head marker)
                            core_a = int(round(255.0 * (0.10 + 0.86 * (u_prog ** 1.2))))
                            core_w = 1 if u_prog < 0.52 else 2
                            cv2.line(core_mask, pt0, pt1, core_a, core_w, cv2.LINE_AA)

                        use_yellow = getattr(overlays, "trail_color_mode", "yellow") == "yellow"
                        if use_yellow:
                            # Tennis-ball optic yellow-lime (#d8f42e / #e2fa3c -> BGR)
                            glow_col = np.array([38.0, 234.0, 206.0], dtype=np.float32)
                            core_col = np.array([52.0, 246.0, 220.0], dtype=np.float32)
                        else:
                            sc = SHOT_COLORS_BGR.get(
                                active_shot.shot_type if active_shot else "unknown", (100, 242, 190)
                            )
                            glow_col = np.array([float(sc[0]), float(sc[1]), float(sc[2])], dtype=np.float32)
                            core_col = np.clip(glow_col * 1.08, 0.0, 255.0)

                        roi_f = out[ry0:ry1, rx0:rx1].astype(np.float32)
                        ag = (glow_mask.astype(np.float32) / 255.0)[..., None]
                        ac = (core_mask.astype(np.float32) / 255.0)[..., None]
                        roi_f = roi_f * (1.0 - ag) + glow_col * ag
                        roi_f = roi_f * (1.0 - ac) + core_col * ac
                        out[ry0:ry1, rx0:rx1] = np.clip(roi_f, 0.0, 255.0).astype(np.uint8)

    return out


def _text_metrics(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int, int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return int(box[2] - box[0]), int(box[3] - box[1]), int(box[0]), int(box[1])


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    w, h, _, _ = _text_metrics(draw, text, font)
    return w, h


def render_telemetry_banner(
    width: int,
    height: int,
    active_shot: Optional[ShotEvent],
    current_ball: Optional[BallPoint],
    overlays: OverlayOptions,
    current_time_s: float,
    total_shots_so_far: int,
) -> np.ndarray:
    """
    Render crisp, width-and-height responsive broadcast telemetry HUD bar
    (Shot Type + km/h + Net Clearance/Peak + Spin + Winner + In/Out).
    Uses exact Pillow textbbox measurement so narrow 9:16 Reels and PiP banners NEVER overlap or clip.
    """
    canvas = Image.new("RGB", (width, height), (11, 18, 32))
    draw = ImageDraw.Draw(canvas)

    # Top & bottom subtle accent hairlines
    draw.rectangle([(0, 0), (width, 2)], fill=(30, 41, 59))
    draw.rectangle([(0, height - 1), (width, height)], fill=(30, 41, 59))

    # Scale typography cleanly against BOTH width and height (fixes oversized text in narrow 9:16 reels!)
    scale = min(height / 86.0, width / 960.0)
    scale = max(0.58, min(1.55, scale))

    f_label = get_font(max(9, int(round(12 * scale))), bold=True)
    f_big = get_font(max(16, int(round(30 * scale))), bold=True)
    f_med = get_font(max(11, int(round(17 * scale))), bold=True)
    f_small = get_font(max(10, int(round(13 * scale))), bold=False)

    pad_x = max(10, int(round(16 * scale)))
    gap_x = max(10, int(round(18 * scale)))
    mid_y = height // 2

    if active_shot is None:
        lbl = "COURTVISION TELEMETRY"
        sub = f"Waiting for ball impact  •  t = {current_time_s:05.2f}s  •  Shots: {total_shots_so_far}"
        _, lh, _, loy = _text_metrics(draw, lbl, f_label)
        _, sh, _, soy = _text_metrics(draw, sub, f_small)
        gap_w = max(5, int(round(7 * scale)))
        top_y = (height - (lh + gap_w + sh)) // 2
        draw.text((pad_x, top_y - loy), lbl, font=f_label, fill=(148, 163, 184))
        draw.text((pad_x, top_y + lh + gap_w - soy), sub, font=f_small, fill=(203, 213, 225))
        return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)

    shot_col = SHOT_COLORS_RGB.get(active_shot.shot_type, (148, 163, 184))
    spin_colors = {
        "topspin": (252, 211, 77),
        "slice": (110, 231, 183),
        "kick": (196, 181, 253),
        "flat": (203, 213, 225),
    }

    # --- Reserve right-side badges FIRST using exact text measurements so nothing can EVER collide ---
    right_edge = width - pad_x
    badge_h = min(int(height * 0.56), max(28, int(round(44 * scale))))
    badge_y0 = (height - badge_h) // 2
    badge_pad = max(10, int(round(14 * scale)))
    badge_gap = max(6, int(round(10 * scale)))

    if active_shot.in_bounds is not None:
        is_in = active_shot.in_bounds
        in_label = "IN" if is_in else "OUT"
        tw, th, ox, oy = _text_metrics(draw, in_label, f_med)
        bw = max(int(round(48 * scale)), tw + badge_pad * 2)
        bx0 = right_edge - bw
        b_col = (34, 197, 94) if is_in else (239, 68, 68)
        b_bg = (16, 48, 32) if is_in else (58, 20, 24)
        draw.rounded_rectangle(
            [(bx0, badge_y0), (bx0 + bw, badge_y0 + badge_h)],
            radius=max(6, int(round(8 * scale))),
            fill=b_bg,
            outline=b_col,
            width=2,
        )
        draw.text((bx0 + (bw - tw) // 2 - ox, badge_y0 + (badge_h - th) // 2 - oy), in_label, font=f_med, fill=b_col)
        right_edge = bx0 - badge_gap

    if getattr(active_shot, "is_winner", False):
        win_label = "WINNER"
        wt, wh, wox, woy = _text_metrics(draw, win_label, f_med)
        wb_w = wt + badge_pad * 2
        if right_edge - wb_w > width * 0.55:
            wx0 = right_edge - wb_w
            draw.rounded_rectangle(
                [(wx0, badge_y0), (wx0 + wb_w, badge_y0 + badge_h)],
                radius=max(6, int(round(8 * scale))),
                fill=(66, 46, 8),
                outline=(250, 204, 21),
                width=2,
            )
            draw.text((wx0 + (wb_w - wt) // 2 - wox, badge_y0 + (badge_h - wh) // 2 - woy), win_label, font=f_med, fill=(254, 240, 138))
            right_edge = wx0 - badge_gap

    # --- Left-to-right flow cleanly bounded by `right_edge` ---
    x_cursor = pad_x

    # 1. Shot type pill (auto-sized to fit header + shot type cleanly inside border!)
    if overlays.show_shot_type:
        hdr_txt = f"{active_shot.player.upper()} • #{active_shot.index}" if width < 920 else f"{active_shot.player.upper()} PLAYER • #{active_shot.index}"
        type_txt = active_shot.shot_type.upper()
        hw, hh, _, hoy = _text_metrics(draw, hdr_txt, f_label)
        tw, th, _, toy = _text_metrics(draw, type_txt, f_med)
        pill_pad = max(10, int(round(13 * scale)))
        pill_w = max(hw, tw) + pill_pad * 2
        pill_h = min(int(height * 0.74), max(hh + th + 16, int(round(58 * scale))))
        y0 = (height - pill_h) // 2

        draw.rounded_rectangle(
            [(x_cursor, y0), (x_cursor + pill_w, y0 + pill_h)],
            radius=max(7, int(round(9 * scale))),
            fill=(20, 30, 48),
            outline=shot_col,
            width=2,
        )
        inner_gap = max(4, int(round(6 * scale)))
        content_h = hh + inner_gap + th
        ty_top = y0 + (pill_h - content_h) // 2
        draw.text((x_cursor + pill_pad, ty_top - hoy), hdr_txt, font=f_label, fill=(148, 163, 184))
        draw.text((x_cursor + pill_pad, ty_top + hh + inner_gap - toy), type_txt, font=f_med, fill=shot_col)
        x_cursor += pill_w + gap_x

    # 2. Big Speed km/h readout (measured exact width & top-bearing so it never touches Net Clear!)
    if overlays.show_speed_kmh:
        sp_lbl = "BALL SPEED"
        sp_val = f"{active_shot.speed_kmh:.0f} km/h"
        lw_s, lh_s, _, loy_s = _text_metrics(draw, sp_lbl, f_label)
        vw_s, vh_s, _, voy_s = _text_metrics(draw, sp_val, f_big)
        block_w = max(lw_s, vw_s)
        if x_cursor + block_w <= right_edge:
            sp_gap = max(4, int(round(6 * scale)))
            sy_top = (height - (lh_s + sp_gap + vh_s)) // 2
            draw.text((x_cursor, sy_top - loy_s), sp_lbl, font=f_label, fill=(148, 163, 184))
            draw.text((x_cursor, sy_top + lh_s + sp_gap - voy_s), sp_val, font=f_big, fill=(190, 242, 100))
            x_cursor += block_w + gap_x

    # 3. Net Clear / Peak / Spin (exact top-bearing + auto-fit before `right_edge`)
    avail_mid = right_edge - x_cursor
    if overlays.show_net_clearance and avail_mid >= int(round(115 * scale)):
        nc_str = f"{active_shot.net_clearance_m:+.2f}m" if active_shot.net_clearance_m is not None else "—"
        hdr_nc = "NET / PEAK" if avail_mid < int(round(175 * scale)) else "NET CLEAR / PEAK"
        val_nc = f"{nc_str} / {active_shot.peak_height_m:.2f}m"
        spin_label = "BACKSPIN" if active_shot.spin == "slice" else active_shot.spin.upper()
        spin_txt = f"Spin: {spin_label}"
        spin_col = spin_colors.get(active_shot.spin, (148, 163, 184))

        # Auto-pick compact font if value would exceed available slot
        f_val_use = f_med
        if _text_size(draw, val_nc, f_val_use)[0] > avail_mid - 4:
            f_val_use = f_small

        _, h1, _, oy1 = _text_metrics(draw, hdr_nc, f_label)
        _, h2, _, oy2 = _text_metrics(draw, val_nc, f_val_use)
        _, h3, _, oy3 = _text_metrics(draw, spin_txt, f_small)
        row_gap = max(4, int(round(6 * scale)))
        tot_h = h1 + row_gap + h2 + row_gap + h3
        ny_top = (height - tot_h) // 2

        draw.text((x_cursor, ny_top - oy1), hdr_nc, font=f_label, fill=(148, 163, 184))
        draw.text((x_cursor, ny_top + h1 + row_gap - oy2), val_nc, font=f_val_use, fill=(226, 232, 240))
        draw.text((x_cursor, ny_top + h1 + row_gap + h2 + row_gap - oy3), spin_txt, font=f_small, fill=spin_col)

    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
