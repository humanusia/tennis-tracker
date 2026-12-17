from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.config import (
    HALF_DOUBLES_WIDTH_M,
    HALF_LENGTH_M,
    HALF_SINGLES_WIDTH_M,
    NET_HEIGHT_CENTER_M,
    NET_HEIGHT_POST_M,
    NET_POST_OFFSET_X_M,
    SERVICE_LINE_DIST_M,
)
from app.cv.court_geometry import COURT_WIREFRAME_SEGMENTS_3D, project_3d_to_image
from app.cv.winner_kinematics import (
    BONE_CONNECTIONS,
    IMPACT_PHASE,
    compute_mannequin_pose,
    eval_winner_ball_pos,
    get_winner_callout_label,
    resolve_effective_hit_pos,
    resolve_player_anchor_xy,
)
from app.renderer.hud_overlay import SHOT_COLORS_RGB, _catmull_rom_subdivide, get_font
from app.schemas.models import (
    BallPoint,
    Handedness,
    PlayerTrackFrame,
    ProjectAnalysis,
    ShotEvent,
    WinnerStyle,
)


def _winner_callout_rgb(shot: ShotEvent, winner_style: WinnerStyle) -> tuple[int, int, int]:
    if winner_style == "spider_verse":
        return (56, 232, 255) if shot.shot_type != "serve" else (255, 214, 46)
    if winner_style == "neon_broadcast":
        return (163, 246, 75)
    return (255, 168, 38)


def _build_cam(
    eye: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    fov_deg: float = 48.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_c = target - eye
    dist = float(np.linalg.norm(z_c))
    if dist < 1e-5:
        z_c = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        z_c /= dist
    x_c = np.cross(z_c, up)
    xn = float(np.linalg.norm(x_c))
    if xn < 1e-5:
        x_c = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_c /= xn
    y_c = np.cross(z_c, x_c)
    R = np.vstack([x_c, y_c, z_c])
    f = 0.5 * max(width, height) / math.tan(math.radians(fov_deg * 0.5))
    return R, eye, np.array([width * 0.5, height * 0.5], dtype=np.float64), f


def _proj_pt(
    pt: tuple[float, float, float] | np.ndarray,
    R: np.ndarray,
    eye: np.ndarray,
    pp: np.ndarray,
    f: float,
) -> Optional[tuple[float, float, float]]:
    p = np.asarray(pt, dtype=np.float64) - eye
    cam = R @ p
    zc = float(cam[2])
    if zc <= 0.18:
        return None
    u = float(pp[0] + f * (cam[0] / zc))
    v = float(pp[1] + f * (cam[1] / zc))
    return u, v, zc


def _draw_3d_court(
    canvas: np.ndarray,
    R: np.ndarray,
    eye: np.ndarray,
    pp: np.ndarray,
    f: float,
    bounce_xy: Optional[tuple[float, float]] = None,
    bounce_u: float = 0.0,
    in_bounds: Optional[bool] = True,
) -> None:
    def poly3d(pts: list[tuple[float, float, float]], color: tuple[int, int, int]) -> None:
        proj = [_proj_pt(p, R, eye, pp, f) for p in pts]
        if any(q is None for q in proj):
            return
        arr = np.array([[int(round(q[0])), int(round(q[1]))] for q in proj if q is not None], dtype=np.int32)
        cv2.fillConvexPoly(canvas, arr, color, lineType=cv2.LINE_AA)

    def line3d(p1: tuple[float, float, float], p2: tuple[float, float, float], color: tuple[int, int, int], thick: int = 2) -> None:
        q1 = _proj_pt(p1, R, eye, pp, f)
        q2 = _proj_pt(p2, R, eye, pp, f)
        if q1 is None or q2 is None:
            return
        cv2.line(
            canvas,
            (int(round(q1[0])), int(round(q1[1]))),
            (int(round(q2[0])), int(round(q2[1]))),
            color,
            thick,
            cv2.LINE_AA,
        )

    # Clean US Open Hard Court & Emerald Apron (NO flashy ground rings!)
    poly3d([(-8.2, 15.5, 0.0), (8.2, 15.5, 0.0), (8.2, -15.5, 0.0), (-8.2, -15.5, 0.0)], (44, 72, 32))
    poly3d(
        [
            (-HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0),
            (HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M, 0.0),
            (HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
            (-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
        ],
        (156, 86, 30),
    )

    white = (242, 245, 250)
    for x in (-HALF_DOUBLES_WIDTH_M, -HALF_SINGLES_WIDTH_M, HALF_SINGLES_WIDTH_M, HALF_DOUBLES_WIDTH_M):
        for s in range(6):
            y0 = -HALF_LENGTH_M + (2 * HALF_LENGTH_M) * (s / 6.0)
            y1 = -HALF_LENGTH_M + (2 * HALF_LENGTH_M) * ((s + 1) / 6.0)
            line3d((x, y0, 0.0), (x, y1, 0.0), white, 2)
    for y in (-HALF_LENGTH_M, HALF_LENGTH_M):
        line3d((-HALF_DOUBLES_WIDTH_M, y, 0.0), (HALF_DOUBLES_WIDTH_M, y, 0.0), white, 2)
    for y in (-SERVICE_LINE_DIST_M, SERVICE_LINE_DIST_M):
        line3d((-HALF_SINGLES_WIDTH_M, y, 0.0), (HALF_SINGLES_WIDTH_M, y, 0.0), white, 2)
    for s in range(4):
        y0 = -SERVICE_LINE_DIST_M + (2 * SERVICE_LINE_DIST_M) * (s / 4.0)
        y1 = -SERVICE_LINE_DIST_M + (2 * SERVICE_LINE_DIST_M) * ((s + 1) / 4.0)
        line3d((0.0, y0, 0.0), (0.0, y1, 0.0), white, 2)

    # Net posts + subtle mesh + crisp white top tape
    line3d((-NET_POST_OFFSET_X_M, 0.0, 0.0), (-NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M), (55, 65, 80), 4)
    line3d((NET_POST_OFFSET_X_M, 0.0, 0.0), (NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M), (55, 65, 80), 4)
    line3d((-NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M), (0.0, 0.0, NET_HEIGHT_CENTER_M), (245, 248, 255), 3)
    line3d((0.0, 0.0, NET_HEIGHT_CENTER_M), (NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M), (245, 248, 255), 3)
    line3d((-NET_POST_OFFSET_X_M, 0.0, 0.05), (NET_POST_OFFSET_X_M, 0.0, 0.05), (70, 82, 98), 1)

    # Subtle clean bounce mark when ball hits the court
    if bounce_xy is not None and bounce_u > 0.0:
        bx, by = bounce_xy
        rad = 0.14 + 0.28 * bounce_u
        bcol = (85, 225, 110) if in_bounds is not False else (75, 75, 240)
        prev_q = None
        for k in range(21):
            ang = (2.0 * math.pi * k) / 20.0
            q = _proj_pt((bx + rad * math.cos(ang), by + rad * math.sin(ang), 0.015), R, eye, pp, f)
            if q is not None and prev_q is not None:
                cv2.line(canvas, (int(round(prev_q[0])), int(round(prev_q[1]))), (int(round(q[0])), int(round(q[1]))), bcol, 2, cv2.LINE_AA)
            prev_q = q


def _limb_radius_m(a: str, b: str) -> float:
    if {a, b} & {"pelvis", "spine", "chest"} and not ({a, b} & {"l_shoulder", "r_shoulder", "l_hip", "r_hip"}):
        return 0.115
    if "knee" in (a, b) or "hip" in (a, b):
        return 0.068
    if "ankle" in (a, b):
        return 0.054
    return 0.048


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _hash01(seed: float) -> float:
    val = math.sin(seed * 127.1 + 311.7) * 43758.5453
    return val - math.floor(val)


def _build_halftone_pattern(h: int, w: int) -> np.ndarray:
    """Precompute 45-degree rotated Ben-Day comic halftone wave pattern in [0, 1]."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    s45 = 0.70710678
    rx = (xs - ys) * s45
    ry = (xs + ys) * s45
    freq = 0.88
    return (0.5 + 0.25 * np.sin(rx * freq) + 0.25 * np.cos(ry * freq)).astype(np.float32)


def _feathered_player_mask(
    h: int,
    w: int,
    bbox: Optional[tuple[float, float, float, float]],
    pad_frac_x: float = 0.65,
    pad_frac_y: float = 0.32,
) -> np.ndarray:
    """Smooth elliptical mask around the player's body + outstretched racket reach."""
    if bbox is None:
        return np.zeros((h, w), dtype=np.float32)
    x1, y1, x2, y2 = bbox
    bw = max(28.0, x2 - x1)
    bh = max(48.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) - bh * 0.05
    rx = max(24.0, bw * (0.5 + pad_frac_x))
    ry = max(36.0, bh * (0.5 + pad_frac_y))

    ix0 = max(0, int(math.floor(cx - rx * 1.1)))
    ix1 = min(w, int(math.ceil(cx + rx * 1.1)))
    iy0 = max(0, int(math.floor(cy - ry * 1.1)))
    iy1 = min(h, int(math.ceil(cy + ry * 1.1)))
    mask = np.zeros((h, w), dtype=np.float32)
    if ix1 <= ix0 + 2 or iy1 <= iy0 + 2:
        return mask

    yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    sub = np.clip((1.05 - r) / 0.42, 0.0, 1.0)
    mask[iy0:iy1, ix0:ix1] = sub * sub * (3.0 - 2.0 * sub)
    return mask


def _stylize_winner_base_frame(
    frame_bgr: np.ndarray,
    winner_style: WinnerStyle,
    player_bbox: Optional[tuple[float, float, float, float]],
    halftone_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Stylize a real video frame into 1 of 3 distinct cinematic Winner Scene versions:
      - 'spider_verse': Bold cel bands, +48% vibrancy, 45° Ben-Day comic halftone dots, cyan rim & thick comic ink.
      - 'neon_broadcast': Moody dark midnight arena spotlight + glowing electric cyan/lime rim aura on player.
      - 'esports_finisher': High-contrast HDR obsidian-gold grade + blazing fiery orange-gold plasma aura on player.
    """
    h, w = frame_bgr.shape[:2]
    sw = max(320, int(round(w * 0.68)))
    sh = max(180, int(round(h * 0.68)))
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    smooth_s = cv2.bilateralFilter(small, d=7, sigmaColor=58, sigmaSpace=58)
    smooth_s = cv2.bilateralFilter(smooth_s, d=5, sigmaColor=46, sigmaSpace=46)
    smooth = cv2.resize(smooth_s, (w, h), interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    pmask = _feathered_player_mask(h, w, player_bbox, pad_frac_x=0.44, pad_frac_y=0.28)

    if winner_style == "spider_verse":
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.48, 0.0, 255.0)
        v_norm = hsv[:, :, 2] / 255.0
        levels = 4.5
        q_floor = np.floor(v_norm * levels) / levels
        q_frac = (v_norm * levels) - np.floor(v_norm * levels)
        t_s = np.clip((q_frac - 0.25) / 0.50, 0.0, 1.0)
        q_cel = q_floor + (t_s * t_s * (3.0 - 2.0 * t_s)) / levels
        v_mix = 0.22 * v_norm + 0.78 * q_cel
        hsv[:, :, 2] = np.clip(np.power(np.clip(v_mix, 0.0, 1.0), 0.92) * 255.0, 0.0, 255.0)
        cel = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

        # Authentic 45° Ben-Day comic halftone dots in shadows & midtones
        if halftone_grid is not None and halftone_grid.shape == (h, w):
            shadow_w = np.clip((0.74 - v_norm) / 0.52, 0.0, 1.0)
            thresh = 0.54 - shadow_w * 0.34
            ht = np.clip((thresh - halftone_grid + 0.14) / 0.28, 0.0, 1.0)
            cel *= (0.76 + 0.28 * ht)[:, :, None]
            # Subtle comic cyan-indigo shadow ink tint
            cel[:, :, 0] += shadow_w * (1.0 - ht) * 18.0
            cel[:, :, 1] += shadow_w * (1.0 - ht) * 6.0

        # Comic cyan offset print rim on active player edges
        mag_shift = np.roll(mag, 2, axis=1)
        cyan_rim = (np.clip((mag_shift - 38.0) / 72.0, 0.0, 1.0) * pmask * 0.48)[:, :, None]
        cel = cel * (1.0 - cyan_rim) + np.array([255.0, 232.0, 35.0], dtype=np.float32) * cyan_rim

        # Thick dark comic ink contours
        ink = (np.clip((mag - 32.0) / 68.0, 0.0, 1.0) * 0.88)[:, :, None]
        ink_col = np.array([20.0, 12.0, 8.0], dtype=np.float32)
        out = cel * (1.0 - ink) + ink_col * ink
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    if winner_style == "neon_broadcast":
        # Darkened dramatic midnight-navy arena outside the spotlighted player
        raw_f = frame_bgr.astype(np.float32)
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.58
        desat = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        arena_dark = desat * np.array([0.56, 0.40, 0.30], dtype=np.float32)

        hsv_hero = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv_hero[:, :, 1] = np.clip(hsv_hero[:, :, 1] * 1.28, 0.0, 255.0)
        hsv_hero[:, :, 2] = np.clip(hsv_hero[:, :, 2] * 1.14, 0.0, 255.0)
        hero_lit = cv2.cvtColor(hsv_hero.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

        # Wide soft spotlight around player
        spot = _feathered_player_mask(h, w, player_bbox, pad_frac_x=1.85, pad_frac_y=1.15)
        w_hero = np.maximum(spot * 0.88, pmask * 0.96)[:, :, None]
        stage = arena_dark * (1.0 - w_hero) + hero_lit * w_hero

        # Keep optic-yellow tennis ball bright anywhere on court
        y_exc = 0.5 * (raw_f[:, :, 2] + raw_f[:, :, 1]) - raw_f[:, :, 0]
        ball_m = (np.clip((y_exc - 36.0) / 45.0, 0.0, 1.0) * np.clip((raw_f[:, :, 1] - 125.0) / 75.0, 0.0, 1.0))[:, :, None]
        stage = stage * (1.0 - ball_m) + np.clip(raw_f * 1.28, 0.0, 255.0) * ball_m

        # Electric Cyan + Neon Lime Rim-Light Aura around the player's silhouette!
        edge_n = np.clip((mag - 26.0) / 68.0, 0.0, 1.0) * pmask
        bloom = cv2.GaussianBlur(edge_n, (11, 11), 3.2)
        stage += bloom[:, :, None] * np.array([250.0, 215.0, 38.0], dtype=np.float32) * 0.95
        stage += (edge_n * 0.52)[:, :, None] * np.array([120.0, 250.0, 200.0], dtype=np.float32)
        return np.clip(stage, 0.0, 255.0).astype(np.uint8)

    # === 'esports_finisher': High-Contrast HDR Obsidian-Gold + Fiery Plasma Aura ===
    raw_f = frame_bgr.astype(np.float32)
    detail = raw_f - smooth.astype(np.float32)
    crisp = np.clip(raw_f + detail * 0.85, 0.0, 255.0) / 255.0
    scurve = crisp * crisp * (3.0 - 2.0 * crisp)
    graded = (0.48 * crisp + 0.52 * scurve) * 255.0
    hsv_e = cv2.cvtColor(np.clip(graded, 0.0, 255.0).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_e[:, :, 1] = np.clip(hsv_e[:, :, 1] * 1.32, 0.0, 255.0)
    out = cv2.cvtColor(hsv_e.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # Warm gold highlights + deep indigo shadows
    lum = (0.114 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.299 * out[:, :, 2]) / 255.0
    hi = np.clip((lum - 0.25) / 0.58, 0.0, 1.0)[:, :, None]
    out += (1.0 - hi) * np.array([14.0, -4.0, -6.0], dtype=np.float32) + hi * np.array([-6.0, 8.0, 20.0], dtype=np.float32)

    # Fiery Orange-Gold Plasma Rim Aura on the player!
    edge_e = np.clip((mag - 28.0) / 68.0, 0.0, 1.0) * pmask
    fire_bloom = cv2.GaussianBlur(edge_e, (11, 11), 3.4)
    out += fire_bloom[:, :, None] * np.array([26.0, 108.0, 255.0], dtype=np.float32) * 1.05
    out += (edge_e * 0.62)[:, :, None] * np.array([65.0, 225.0, 255.0], dtype=np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _blend_motion_echo_afterimages(
    base_bgr: np.ndarray,
    curr_raw_bgr: np.ndarray,
    raw_frames: dict[int, np.ndarray],
    f_idx: int,
    player_tracks: list[PlayerTrackFrame],
    side: str,
    winner_style: WinnerStyle,
    strength: float,
) -> np.ndarray:
    """
    Overlay real-pixel Swing Motion-Echo Afterimages trailing behind the moving player!
    Computes |past_raw - curr_raw| inside the feathered past player bbox so static court lines
    have zero ghosting and ONLY the moving body/limbs/racket leave colored trails.
    """
    if strength <= 0.04:
        return base_bgr

    h, w = base_bgr.shape[:2]
    out = base_bgr.astype(np.float32)

    if winner_style == "spider_verse":
        echo_specs = [(6, np.array([142.0, 56.0, 248.0], dtype=np.float32), 0.44), (3, np.array([248.0, 228.0, 36.0], dtype=np.float32), 0.56)]
    elif winner_style == "neon_broadcast":
        echo_specs = [(6, np.array([56.0, 242.0, 175.0], dtype=np.float32), 0.44), (3, np.array([250.0, 200.0, 52.0], dtype=np.float32), 0.58)]
    else:
        echo_specs = [(6, np.array([96.0, 48.0, 245.0], dtype=np.float32), 0.46), (3, np.array([36.0, 170.0, 255.0], dtype=np.float32), 0.58)]

    for lag, bgr_tint, max_alpha in echo_specs:
        past_f = f_idx - lag
        past_raw = raw_frames.get(past_f)
        if past_raw is None:
            continue
        past_bb = _interp_player_bbox_at_f(player_tracks, side, float(past_f))
        if past_bb is None:
            continue

        x1, y1, x2, y2 = past_bb
        bw = max(28.0, x2 - x1)
        bh = max(48.0, y2 - y1)
        rx0 = max(0, int(math.floor(x1 - bw * 0.70)))
        rx1 = min(w, int(math.ceil(x2 + bw * 0.70)))
        ry0 = max(0, int(math.floor(y1 - bh * 0.38)))
        ry1 = min(h, int(math.ceil(y2 + bh * 0.20)))
        if rx1 <= rx0 + 4 or ry1 <= ry0 + 4:
            continue

        roi_past = past_raw[ry0:ry1, rx0:rx1]
        roi_curr = curr_raw_bgr[ry0:ry1, rx0:rx1]
        diff = cv2.absdiff(roi_past, roi_curr)
        max_d = np.max(diff, axis=2).astype(np.float32)
        motion_m = np.clip((max_d - 26.0) / 42.0, 0.0, 1.0)

        # Smooth elliptical feather inside ROI
        yy, xx = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        rad = np.sqrt(((xx - cx) / max(20.0, bw * 1.15)) ** 2 + ((yy - cy) / max(30.0, bh * 0.85)) ** 2)
        feather = np.clip((1.05 - rad) / 0.40, 0.0, 1.0)

        alpha = (motion_m * feather * strength * max_alpha)[:, :, None]
        past_lum = (
            0.114 * roi_past[:, :, 0].astype(np.float32)
            + 0.587 * roi_past[:, :, 1].astype(np.float32)
            + 0.299 * roi_past[:, :, 2].astype(np.float32)
        ) / 255.0
        tinted = bgr_tint[None, None, :] * (0.48 + 0.78 * past_lum[:, :, None])
        out[ry0:ry1, rx0:rx1] = out[ry0:ry1, rx0:rx1] * (1.0 - alpha) + tinted * alpha

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _interp_ball_at_f(ball_track: list[BallPoint], f_float: float) -> Optional[BallPoint]:
    if not ball_track:
        return None
    prev_b: Optional[BallPoint] = None
    for b in ball_track:
        if b.frame_idx >= f_float:
            if prev_b is not None and (b.frame_idx - prev_b.frame_idx) <= 14:
                span = max(1e-6, float(b.frame_idx - prev_b.frame_idx))
                a = max(0.0, min(1.0, (f_float - prev_b.frame_idx) / span))
                return BallPoint(
                    frame_idx=int(round(f_float)),
                    timestamp_s=prev_b.timestamp_s + a * (b.timestamp_s - prev_b.timestamp_s),
                    u=prev_b.u + a * (b.u - prev_b.u),
                    v=prev_b.v + a * (b.v - prev_b.v),
                    x_m=prev_b.x_m + a * (b.x_m - prev_b.x_m),
                    y_m=prev_b.y_m + a * (b.y_m - prev_b.y_m),
                    z_m=prev_b.z_m + a * (b.z_m - prev_b.z_m),
                    speed_kmh=prev_b.speed_kmh + a * (b.speed_kmh - prev_b.speed_kmh),
                    confidence=min(prev_b.confidence, b.confidence),
                    is_interpolated=True,
                )
            if abs(b.frame_idx - f_float) <= 4.0:
                return b
            return None
        prev_b = b
    return None


def _interp_player_bbox_at_f(
    tracks: list[PlayerTrackFrame], side: str, f_float: float
) -> Optional[tuple[float, float, float, float]]:
    side_pts = [p for p in tracks if p.side == side]
    if not side_pts:
        return None
    prev_p: Optional[PlayerTrackFrame] = None
    for p in side_pts:
        if p.frame_idx >= f_float:
            if prev_p is not None and (p.frame_idx - prev_p.frame_idx) <= 24:
                span = max(1e-6, float(p.frame_idx - prev_p.frame_idx))
                a = max(0.0, min(1.0, (f_float - prev_p.frame_idx) / span))
                return tuple(prev_p.bbox[j] + a * (p.bbox[j] - prev_p.bbox[j]) for j in range(4))  # type: ignore[return-value]
            return p.bbox
        prev_p = p
    return side_pts[-1].bbox


def _draw_winner_callout_pillow(
    frame_bgr: np.ndarray,
    width: int,
    height: int,
    shot: ShotEvent,
    callout_label: str,
    shot_rgb: tuple[int, int, int],
    f_title,
    f_speed,
    f_badge,
    display_speed_kmh: Optional[float] = None,
    reveal_progress: float = 1.0,
    impact_active: bool = False,
    bounce_reached: bool = True,
    top_y_px: Optional[int] = None,
    opacity: float = 1.0,
) -> np.ndarray:
    """
    Draw pixel-exact centered colorful Kinetic Winner Title + Rolling Speed Odometer & IN badge pill
    accounting for Pillow top-bearing (box[1]) so text NEVER collides with borders or each other
    at any resolution (720p/1080p, 16:9 or 9:16 Reel).
    """
    if opacity <= 0.01:
        return frame_bgr

    pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    rev = max(0.0, min(1.0, reveal_progress))
    scale_punch = 1.08 if impact_active else (0.92 + 0.08 * rev)

    base_sz = getattr(f_title, "size", 36)
    title_font = get_font(max(18, int(round(base_sz * scale_punch))), bold=True)
    tb = draw.textbbox((0, 0), callout_label, font=title_font)
    tw, th = int(tb[2] - tb[0]), int(tb[3] - tb[1])
    max_title_w = int(width * 0.90)
    if tw > max_title_w:
        shrunk_sz = max(18, int(round(getattr(title_font, "size", base_sz) * (max_title_w / float(max(1, tw))))))
        title_font = get_font(shrunk_sz, bold=True)
        tb = draw.textbbox((0, 0), callout_label, font=title_font)
        tw, th = int(tb[2] - tb[0]), int(tb[3] - tb[1])

    # Kinetic slide-in from top + exact top-bearing alignment
    slide_y = int(round((1.0 - rev) * -18.0))
    tx = (width - tw) // 2 - int(tb[0])
    base_top_y = int(height * 0.048) if top_y_px is None else int(top_y_px)
    ty_vis = max(12, base_top_y + slide_y)
    ty_draw = ty_vis - int(tb[1])

    shadow_off = max(2, int(round(th * 0.07)))
    draw.text((tx + shadow_off, ty_draw + shadow_off), callout_label, font=title_font, fill=(6, 10, 18))
    if impact_active:
        # Subtle comic/energy highlight rim offset at impact
        draw.text((tx - 2, ty_draw - 1), callout_label, font=title_font, fill=(254, 240, 138))
    draw.text((tx, ty_draw), callout_label, font=title_font, fill=shot_rgb)

    # Rolling Speed Odometer (0 -> top speed) & IN badge accurately measured with top-bearing
    spd_val = shot.speed_kmh if display_speed_kmh is None else display_speed_kmh
    speed_txt = f"{spd_val:.0f} km/h"
    # Reserve pill width using final target speed string so pill width never jitters while counting up!
    ref_speed_txt = f"{shot.speed_kmh:.0f} km/h"
    sb_ref = draw.textbbox((0, 0), ref_speed_txt, font=f_speed)
    sw_ref, sh = int(sb_ref[2] - sb_ref[0]), int(sb_ref[3] - sb_ref[1])
    sb_cur = draw.textbbox((0, 0), speed_txt, font=f_speed)
    sw_cur = int(sb_cur[2] - sb_cur[0])

    show_in = shot.in_bounds is not False
    in_w = 0
    in_h = 0
    ib = (0, 0, 0, 0)
    in_pad_x = max(8, int(round(sh * 0.36)))
    in_pad_y = max(4, int(round(sh * 0.18)))
    in_gap = max(12, int(round(sh * 0.45)))
    if show_in:
        ib = draw.textbbox((0, 0), "IN", font=f_badge)
        in_tw, in_th = int(ib[2] - ib[0]), int(ib[3] - ib[1])
        in_w = in_tw + in_pad_x * 2
        in_h = in_th + in_pad_y * 2

    pill_pad_x = max(18, int(round(sh * 0.78)))
    pill_pad_y = max(10, int(round(sh * 0.42)))
    content_h = max(sh, in_h)
    pill_h = content_h + pill_pad_y * 2
    pill_w = pill_pad_x * 2 + sw_ref + ((in_gap + in_w) if show_in else 0)
    px0 = (width - pill_w) // 2
    title_to_pill_gap = max(14, int(round(th * 0.36)))
    py0 = ty_vis + th + title_to_pill_gap

    pill_outline = (253, 224, 71) if impact_active else shot_rgb
    draw.rounded_rectangle(
        [(px0, py0), (px0 + pill_w, py0 + pill_h)],
        radius=pill_h // 2,
        fill=(10, 18, 34),
        outline=pill_outline,
        width=3 if impact_active else 2,
    )

    # Right-align rolling odometer inside reserved sw_ref slot so "km/h" stays rock-steady!
    sx_draw = px0 + pill_pad_x + (sw_ref - sw_cur) - int(sb_cur[0])
    sy_draw = py0 + (pill_h - sh) // 2 - int(sb_cur[1])
    draw.text((sx_draw, sy_draw), speed_txt, font=f_speed, fill=(254, 249, 195) if impact_active else (190, 242, 100))

    if show_in:
        in_x = px0 + pill_pad_x + sw_ref + in_gap
        in_y = py0 + (pill_h - in_h) // 2
        in_fill = (20, 92, 54) if bounce_reached else (14, 48, 32)
        in_border = (74, 222, 128) if bounce_reached else (34, 150, 80)
        draw.rounded_rectangle(
            [(in_x, in_y), (in_x + in_w, in_y + in_h)],
            radius=max(5, in_h // 4),
            fill=in_fill,
            outline=in_border,
            width=2 if bounce_reached else 1,
        )
        in_tw, in_th = int(ib[2] - ib[0]), int(ib[3] - ib[1])
        draw.text(
            (in_x + (in_w - in_tw) // 2 - int(ib[0]), in_y + (in_h - in_th) // 2 - int(ib[1])),
            "IN",
            font=f_badge,
            fill=(134, 239, 172) if bounce_reached else (74, 200, 120),
        )

    rendered = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    if opacity < 0.999:
        op = max(0.0, min(1.0, float(opacity)))
        return cv2.addWeighted(rendered, op, frame_bgr, 1.0 - op, 0)
    return rendered


def draw_seamless_winner_callout(
    panel_bgr: np.ndarray,
    shot: ShotEvent,
    winner_style: WinnerStyle,
    frame_f: float,
    fps: float,
    fx_blend: float,
    f_in_start: float,
    is_hitstop: bool = False,
    top_y_px: Optional[int] = None,
    x_bounds: Optional[tuple[int, int]] = None,
    ref_height: Optional[int] = None,
) -> np.ndarray:
    """
    Overlay Kinetic Winner Callout + Rolling Speed Odometer directly onto the target
    Multi-POV video viewport (after _resize_contain / _resize_cover) so typography is
    razor-sharp, never horizontally cropped in 9:16 Reel, and never overlaps PiP cards.
    """
    if fx_blend <= 0.01:
        return panel_bgr

    ph, pw = panel_bgr.shape[:2]
    x0, x1 = (0, pw) if x_bounds is None else (max(0, x_bounds[0]), min(pw, x_bounds[1]))
    sub_w = x1 - x0
    if sub_w < 120 or ph < 80:
        return panel_bgr

    eff_h = ref_height if (ref_height is not None and ref_height > 60) else ph
    ref_dim = min(sub_w, eff_h)
    f_title = get_font(max(22, int(ref_dim * 0.056)), bold=True)
    f_speed = get_font(max(17, int(ref_dim * 0.038)), bold=True)
    f_badge = get_font(max(11, int(ref_dim * 0.022)), bold=True)

    f_hit = float(shot.hit_frame)
    f_bounce = float(
        shot.bounce_frame
        if shot.bounce_frame is not None
        else f_hit + max(8.0, (shot.end_frame - shot.hit_frame) * 0.65)
    )
    f_full = max(float(f_in_start) + 1.0, f_hit - 0.45 * fps)
    reveal = _smoothstep(float(f_in_start), f_full, frame_f)
    odo_frac = 0.15 + 0.85 * _smoothstep(float(f_in_start), max(float(f_in_start) + 1.0, f_hit), frame_f)
    if is_hitstop or frame_f >= f_hit:
        reveal = 1.0
        odo_frac = 1.0

    imp_active = is_hitstop or (0.0 <= (frame_f - f_hit) <= max(3.0, 0.22 * fps))
    bounce_reached = frame_f >= f_bounce - 0.5
    callout_label = get_winner_callout_label(shot)
    shot_rgb = _winner_callout_rgb(shot, winner_style)

    target_region = panel_bgr if (x0 == 0 and x1 == pw) else panel_bgr[:, x0:x1].copy()
    drawn = _draw_winner_callout_pillow(
        target_region,
        sub_w,
        ph,
        shot,
        callout_label,
        shot_rgb,
        f_title,
        f_speed,
        f_badge,
        display_speed_kmh=shot.speed_kmh * odo_frac,
        reveal_progress=reveal,
        impact_active=imp_active,
        bounce_reached=bounce_reached,
        top_y_px=top_y_px,
        opacity=fx_blend,
    )
    if x0 == 0 and x1 == pw:
        return drawn
    out = panel_bgr.copy()
    out[:, x0:x1] = drawn
    return out


def render_seamless_winner_frame(
    raw_frame_bgr: np.ndarray,
    normal_ar_bgr: np.ndarray,
    frame_f: float,
    fps: float,
    shot: ShotEvent,
    analysis: ProjectAnalysis,
    winner_style: WinnerStyle,
    fx_blend: float,
    recent_raw_frames: dict[int, np.ndarray],
    show_ar_court: bool = True,
    is_hitstop: bool = False,
    hitstop_u: float = 0.0,
    halftone_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Mode 2 ('seamless_fx'): Transform the live main video frame in-place during the Winner Shot
    into 1 continuous scene (ZERO cut / ZERO separate replay clip!) with the chosen animation style,
    real-pixel Motion-Echo Afterimages, anchored micro-punch impact zoom & shake, Blazing 3-Layer
    Comet + Sparks, Impact Shockwave / Speed-Lines / Lightning, and 3D Court Bounce Light Pillar.
    """
    fx_b = max(0.0, min(1.0, float(fx_blend)))
    if fx_b <= 0.005:
        return normal_ar_bgr

    src_h, src_w = raw_frame_bgr.shape[:2]
    f_int = int(round(frame_f))
    f_hit = float(shot.hit_frame)
    f_bounce = float(
        shot.bounce_frame
        if shot.bounce_frame is not None
        else f_hit + max(8.0, (shot.end_frame - shot.hit_frame) * 0.65)
    )

    # 1. Stylize live video frame + blend real-pixel Swing Motion-Echo Afterimages
    #    (active strongly during pre-hit wind-up & backswing as well as contact follow-through!)
    p_bb = _interp_player_bbox_at_f(analysis.player_tracks, shot.player, frame_f)
    if halftone_grid is None and winner_style == "spider_verse":
        halftone_grid = _build_halftone_pattern(src_h, src_w)
    stylized = _stylize_winner_base_frame(raw_frame_bgr, winner_style, p_bb, halftone_grid)
    echo_w = 1.0 - _smoothstep(3.0, 0.92 * fps, abs(frame_f - (f_hit - 0.18 * fps)))
    stylized = _blend_motion_echo_afterimages(
        stylized,
        raw_frame_bgr,
        recent_raw_frames,
        f_int,
        analysis.player_tracks,
        shot.player,
        winner_style,
        strength=(0.35 + 0.65 * echo_w) * fx_b,
    )

    # 2. Exact impact & bounce coordinates
    hit_b = _interp_ball_at_f(analysis.ball_track, f_hit) or (
        shot.trajectory_3d[0] if shot.trajectory_3d else None
    )
    hit_u = float(hit_b.u) if hit_b is not None else src_w * 0.5
    hit_v = float(hit_b.v) if hit_b is not None else src_h * 0.5

    bounce_world_xy: Optional[tuple[float, float]] = None
    if shot.bounce_pos_m is not None:
        bounce_world_xy = (float(shot.bounce_pos_m[0]), float(shot.bounce_pos_m[1]))
        bu, bv = project_3d_to_image(
            (shot.bounce_pos_m[0], shot.bounce_pos_m[1], 0.0), analysis.calibration
        )
        bnc_u = float(np.clip(bu, 20.0, src_w - 20.0))
        bnc_v = float(np.clip(bv, 20.0, src_h - 20.0))
    else:
        b_pt = _interp_ball_at_f(analysis.ball_track, f_bounce)
        bnc_u = float(b_pt.u) if b_pt is not None else hit_u
        bnc_v = float(b_pt.v) if b_pt is not None else hit_v
        if b_pt is not None:
            bounce_world_xy = (float(b_pt.x_m), float(b_pt.y_m))

    # 3. Impact pulse, shockwave phase & anchored micro-punch zoom (1.00x during crossfades -> ZERO ghosting!)
    df_hit = frame_f - f_hit
    imp_pulse = 0.0
    shock_phase = 0.0
    shake_step = -1.0
    if is_hitstop:
        imp_pulse = 0.92
        shock_phase = 0.08 + hitstop_u * 0.36
        shake_step = hitstop_u * 3.0
    elif 0.0 <= df_hit <= 0.56 * fps:
        imp_pulse = max(0.0, 1.0 - df_hit / max(1.0, 0.34 * fps))
        shock_phase = min(1.0, 0.44 + (df_hit / max(1.0, 0.56 * fps)) * 0.56)
        shake_step = 3.0 + df_hit

    # Subtle anticipation zoom building BEFORE racket impact (during full-FX wind-up) + impact punch!
    anticipation_zoom = 0.0
    if -0.52 * fps <= df_hit < 0.0 and fx_b >= 0.98:
        u_ant = _smoothstep(-0.52 * fps, 0.0, df_hit)
        anticipation_zoom = 0.036 * u_ant
    cam_zoom = 1.0 + anticipation_zoom + 0.048 * math.sin(min(1.0, imp_pulse) * math.pi * 0.5)
    shake_dx = 0.0
    shake_dy = 0.0
    if 0.0 <= shake_step <= 9.0:
        damp = math.exp(-shake_step * 0.38) * (src_w * 0.0065)
        shake_dx = math.sin(shake_step * 2.40) * damp
        shake_dy = math.cos(shake_step * 1.95) * damp

    if cam_zoom > 1.001 or abs(shake_dx) > 0.3 or abs(shake_dy) > 0.3:
        cw = max(160.0, src_w / cam_zoom)
        ch = max(120.0, src_h / cam_zoom)
        u_rel = max(0.05, min(0.95, hit_u / float(max(1, src_w))))
        v_rel = max(0.05, min(0.95, hit_v / float(max(1, src_h))))
        x0 = max(0.0, min(src_w - cw, hit_u - u_rel * cw + shake_dx))
        y0 = max(0.0, min(src_h - ch, hit_v - v_rel * ch + shake_dy))
        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1 = min(src_w, max(ix0 + 2, int(round(x0 + cw))))
        iy1 = min(src_h, max(iy0 + 2, int(round(y0 + ch))))
        frame = cv2.resize(stylized[iy0:iy1, ix0:ix1], (src_w, src_h), interpolation=cv2.INTER_LINEAR)
        sx_scale = src_w / float(max(1, ix1 - ix0))
        sy_scale = src_h / float(max(1, iy1 - iy0))
    else:
        frame = stylized.copy()
        ix0, iy0 = 0, 0
        sx_scale, sy_scale = 1.0, 1.0

    def src_to_out(u_s: float, v_s: float) -> tuple[float, float]:
        return (u_s - ix0) * sx_scale, (v_s - iy0) * sy_scale

    # Spider-Verse RGB Chromatic Split punch right during contact!
    if winner_style == "spider_verse" and imp_pulse > 0.15:
        shift_px = max(2, int(round(4.5 * imp_pulse)))
        b_ch, g_ch, r_ch = cv2.split(frame)
        r_ch = np.roll(r_ch, shift_px, axis=1)
        b_ch = np.roll(b_ch, -shift_px, axis=1)
        frame = cv2.merge([b_ch, g_ch, r_ch])

    # 4. Stylized AR Court Lines (Glowing Laser Grid in Neon Broadcast)
    if show_ar_court or winner_style == "neon_broadcast":
        ar_layer = frame.copy()
        for p1, p2 in COURT_WIREFRAME_SEGMENTS_3D:
            q1 = project_3d_to_image(p1, analysis.calibration)
            q2 = project_3d_to_image(p2, analysis.calibration)
            o1 = src_to_out(float(q1[0]), float(q1[1]))
            o2 = src_to_out(float(q2[0]), float(q2[1]))
            p1_o = (int(round(o1[0])), int(round(o1[1])))
            p2_o = (int(round(o2[0])), int(round(o2[1])))
            if winner_style == "neon_broadcast":
                cv2.line(ar_layer, p1_o, p2_o, (240, 210, 35), 4, cv2.LINE_AA)
                cv2.line(ar_layer, p1_o, p2_o, (255, 245, 200), 1, cv2.LINE_AA)
            elif winner_style == "esports_finisher":
                cv2.line(ar_layer, p1_o, p2_o, (40, 185, 250), 1, cv2.LINE_AA)
            else:
                cv2.line(ar_layer, p1_o, p2_o, (170, 235, 110), 1, cv2.LINE_AA)
        ar_alpha = 0.44 if winner_style == "neon_broadcast" else 0.22
        frame = cv2.addWeighted(ar_layer, ar_alpha, frame, 1.0 - ar_alpha, 0)

    # 5. Blazing 3-Layer Comet + Flying Energy Sparks
    b_live = _interp_ball_at_f(analysis.ball_track, frame_f)
    trail_f_min = max(0.0, frame_f - 0.72 * fps)
    trail_pts = [b for b in analysis.ball_track if trail_f_min <= b.frame_idx <= frame_f]
    chain_2d: list[tuple[float, float]] = []
    last_bf = -999
    for b in trail_pts:
        if chain_2d and (b.frame_idx - last_bf) > 12:
            chain_2d.clear()
        chain_2d.append(src_to_out(b.u, b.v))
        last_bf = b.frame_idx
    if b_live is not None and chain_2d and (frame_f - last_bf) <= 12:
        chain_2d.append(src_to_out(b_live.u, b_live.v))

    if winner_style == "spider_verse":
        aura_bgr = (96, 60, 248)
        body_bgr = (28, 224, 252)
    elif winner_style == "neon_broadcast":
        aura_bgr = (242, 212, 34)
        body_bgr = (82, 246, 190)
    else:
        aura_bgr = (26, 112, 252)
        body_bgr = (42, 205, 255)

    if len(chain_2d) >= 2:
        smooth_pts = _catmull_rom_subdivide(chain_2d, steps=6)
        n_sp = len(smooth_pts)
        w_mult = 1.26 if frame_f >= f_hit else 0.96
        glow = frame.copy()
        for k in range(1, n_sp):
            a_k = (k / float(n_sp - 1)) ** 1.3
            p0 = (int(round(smooth_pts[k - 1][0])), int(round(smooth_pts[k - 1][1])))
            p1 = (int(round(smooth_pts[k][0])), int(round(smooth_pts[k][1])))
            cv2.line(glow, p0, p1, aura_bgr, max(2, int(round((3.0 + 8.5 * a_k) * w_mult))), cv2.LINE_AA)
        frame = cv2.addWeighted(glow, 0.38, frame, 0.62, 0)

        for k in range(1, n_sp):
            frac = k / float(n_sp - 1)
            a_k = frac ** 1.25
            p0 = (int(round(smooth_pts[k - 1][0])), int(round(smooth_pts[k - 1][1])))
            p1 = (int(round(smooth_pts[k][0])), int(round(smooth_pts[k][1])))
            cv2.line(frame, p0, p1, body_bgr, max(1, int(round((1.2 + 3.6 * a_k) * w_mult))), cv2.LINE_AA)
            if frac > 0.38:
                cv2.line(frame, p0, p1, (240, 255, 255), max(1, int(round((0.6 + 1.4 * a_k) * w_mult))), cv2.LINE_AA)

        n_sparks = 18 if frame_f >= f_hit else 8
        sp_layer = frame.copy()
        seed_tick = int(round(frame_f * 4.0 + hitstop_u * 9.0))
        for s in range(n_sparks):
            idx_p = int(
                max(0, min(n_sp - 1, round((0.28 + 0.70 * _hash01(s * 17.3 + f_int * 0.7)) * (n_sp - 1))))
            )
            px_s, py_s = smooth_pts[idx_p]
            ph_s = ((seed_tick * 0.08) + _hash01(s * 31.1)) % 1.0
            ang = _hash01(s * 53.7) * math.tau
            drift = ph_s * 17.0 * w_mult
            sx_p = int(round(px_s + math.cos(ang) * drift))
            sy_p = int(round(py_s + math.sin(ang) * drift + ph_s * ph_s * 8.0))
            rad_p = max(1, int(round(1.3 + 2.1 * (1.0 - ph_s))))
            cv2.circle(sp_layer, (sx_p, sy_p), rad_p, body_bgr if s % 2 == 0 else aura_bgr, -1, cv2.LINE_AA)
        frame = cv2.addWeighted(sp_layer, 0.72, frame, 0.28, 0)

    # 6. Impact Shockwave Ring + Manga Action Speed-Lines + Star / Plasma Lightning Burst
    ix_o, iy_o = src_to_out(hit_u, hit_v)
    if 0.02 < shock_phase < 0.96:
        sh_layer = frame.copy()
        sh_rad = int(round(shock_phase * min(src_w, src_h) * 0.56))
        sh_col = (80, 238, 255) if winner_style != "neon_broadcast" else (245, 225, 50)
        cv2.circle(
            sh_layer,
            (int(round(ix_o)), int(round(iy_o))),
            max(8, sh_rad),
            sh_col,
            max(2, int(round(5 * (1.0 - shock_phase)))),
            cv2.LINE_AA,
        )
        sh_w = min(0.55, (1.0 - shock_phase) * 0.65)
        frame = cv2.addWeighted(sh_layer, sh_w, frame, 1.0 - sh_w, 0)

    if imp_pulse > 0.05:
        exp = 1.0 - imp_pulse
        fx_layer = frame.copy()
        diag = math.hypot(src_w, src_h) * 0.55
        for r_i in range(28):
            ang = (r_i / 28.0) * math.tau + 0.11
            r_in = diag * (0.48 + 0.08 * _hash01(r_i * 9.1))
            r_out = diag * 1.15
            p_a = (int(round(ix_o + math.cos(ang) * r_in)), int(round(iy_o + math.sin(ang) * r_in)))
            p_b = (int(round(ix_o + math.cos(ang) * r_out)), int(round(iy_o + math.sin(ang) * r_out)))
            cv2.line(fx_layer, p_a, p_b, body_bgr, 2 if r_i % 3 == 0 else 1, cv2.LINE_AA)

        bolt_seed = int(round(frame_f * 5.0 + hitstop_u * 13.0))
        if winner_style == "esports_finisher":
            for b_i in range(7):
                base_a = (b_i / 7.0) * math.tau + exp * 0.5
                pts_bolt = [(int(round(ix_o + math.cos(base_a) * 6)), int(round(iy_o + math.sin(base_a) * 6)))]
                for seg_i in range(1, 5):
                    rr = 9.0 + seg_i * (11.0 + 13.0 * exp)
                    jit = (_hash01(b_i * 19 + seg_i * 7 + bolt_seed) - 0.5) * 0.45
                    pts_bolt.append(
                        (
                            int(round(ix_o + math.cos(base_a + jit) * rr)),
                            int(round(iy_o + math.sin(base_a + jit) * rr)),
                        )
                    )
                b_c = (130, 245, 255) if b_i % 2 == 0 else (110, 95, 255)
                for s_i in range(1, len(pts_bolt)):
                    cv2.line(fx_layer, pts_bolt[s_i - 1], pts_bolt[s_i], b_c, 2, cv2.LINE_AA)
        else:
            n_rays = 12 if winner_style == "spider_verse" else 8
            for k in range(n_rays):
                ang = (k / float(n_rays)) * math.tau + 0.20
                r0 = 7.0 + 14.0 * exp
                r1 = 22.0 + (38.0 if k % 2 == 0 else 26.0) * exp
                p0 = (int(round(ix_o + math.cos(ang) * r0)), int(round(iy_o + math.sin(ang) * r0)))
                p1 = (int(round(ix_o + math.cos(ang) * r1)), int(round(iy_o + math.sin(ang) * r1)))
                c_ray = (240, 225, 45) if (winner_style == "spider_verse" and k % 3 == 0) else (140, 250, 255)
                cv2.line(fx_layer, p0, p1, c_ray, 3 if k % 2 == 0 else 2, cv2.LINE_AA)

        cv2.circle(
            fx_layer,
            (int(round(ix_o)), int(round(iy_o))),
            max(5, int(round(16 * imp_pulse))),
            (225, 255, 255),
            -1,
            cv2.LINE_AA,
        )
        w_fx = min(0.82, imp_pulse * 0.85)
        frame = cv2.addWeighted(fx_layer, w_fx, frame, 1.0 - w_fx, 0)

    # 7. 3D Perspective Court Bounce Shockwave Rings + Vertical Energy Light Pillar
    if frame_f >= f_bounce - 0.5 and frame_f <= f_bounce + 0.85 * fps:
        bx_o, by_o = src_to_out(bnc_u, bnc_v)
        age = max(0.0, min(1.0, (frame_f - f_bounce) / max(1.0, 0.62 * fps)))
        is_in = shot.in_bounds is not False
        b_main = (
            (245, 200, 48)
            if (is_in and winner_style == "neon_broadcast")
            else (
                (45, 210, 255)
                if (is_in and winner_style == "esports_finisher")
                else ((110, 225, 74) if is_in else (68, 68, 239))
            )
        )
        b_acc = (94, 215, 45) if is_in else (68, 68, 239)

        shk_layer = frame.copy()
        for r_m, col_r, lw_r in [
            (0.18 + 1.35 * age, b_main, 3),
            (0.10 + 0.90 * max(0.0, age - 0.12), b_acc, 2),
        ]:
            if bounce_world_xy is not None:
                ring_pts: list[tuple[int, int]] = []
                for k in range(29):
                    ang = (k / 28.0) * math.tau
                    q_r = project_3d_to_image(
                        (
                            bounce_world_xy[0] + math.cos(ang) * r_m,
                            bounce_world_xy[1] + math.sin(ang) * r_m,
                            0.01,
                        ),
                        analysis.calibration,
                    )
                    ro_x, ro_y = src_to_out(float(q_r[0]), float(q_r[1]))
                    ring_pts.append((int(round(ro_x)), int(round(ro_y))))
                cv2.polylines(shk_layer, [np.array(ring_pts, dtype=np.int32)], False, col_r, lw_r, cv2.LINE_AA)
            else:
                rx_e = max(6, int(round(r_m * 28.0)))
                cv2.ellipse(
                    shk_layer,
                    (int(round(bx_o)), int(round(by_o))),
                    (rx_e, max(3, int(round(rx_e * 0.42)))),
                    0,
                    0,
                    360,
                    col_r,
                    lw_r,
                    cv2.LINE_AA,
                )

        if age < 0.45:
            p_h = int(round(50.0 + 54.0 * (1.0 - age)))
            hw_p = 7
            pillar_poly = np.array(
                [
                    [int(round(bx_o - hw_p)), int(round(by_o))],
                    [int(round(bx_o + hw_p)), int(round(by_o))],
                    [int(round(bx_o + 2)), int(round(by_o - p_h))],
                    [int(round(bx_o - 2)), int(round(by_o - p_h))],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(shk_layer, pillar_poly, b_main, lineType=cv2.LINE_AA)

        w_bnc = max(0.24, 0.88 - 0.62 * age)
        frame = cv2.addWeighted(shk_layer, w_bnc, frame, 1.0 - w_bnc, 0)
        cv2.ellipse(frame, (int(round(bx_o)), int(round(by_o))), (6, 3), 0, 0, 360, b_acc, -1, cv2.LINE_AA)

    if fx_b < 0.999:
        return cv2.addWeighted(frame, fx_b, normal_ar_bgr, 1.0 - fx_b, 0)
    return frame


def _render_video_animated_winner_frames(
    source_video_path: str | Path,
    width: int,
    height: int,
    shot: ShotEvent,
    analysis: ProjectAnalysis,
    n_frames: int = 120,
    winner_style: WinnerStyle = "spider_verse",
) -> Optional[list[np.ndarray]]:
    """
    3-Version Real Video-to-Animation Winner Replay Engine + Full Cinematic FX Suite:
      - Styles: 'spider_verse' | 'neon_broadcast' | 'esports_finisher'
      - FX 1: Impact Freeze-Frame Hit-Stop (~9 frames) + Camera Shake Micro-Punch + Manga Speed-Lines + Shockwave Ring
      - FX 2: Real-pixel Swing Motion-Echo Afterimages trailing behind the moving player (zero box artifacts)
      - FX 3: Blazing 3-Layer Comet + Flying Sparks + 3D Perspective Court Bounce Shockwave & Light Pillar
      - FX 4: Kinetic Title Slam + Rolling Speed Odometer (0 -> km/h) + IN Stamp
    """
    cap = cv2.VideoCapture(str(source_video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_src <= 2:
        cap.release()
        return None

    f_start = max(0, shot.hit_frame - int(round(0.85 * fps)))
    f_end = min(
        total_src - 1,
        max(shot.end_frame + int(round(0.48 * fps)), shot.hit_frame + int(round(1.38 * fps))),
    )
    if f_end - f_start < 4:
        cap.release()
        return None

    halftone_grid = _build_halftone_pattern(src_h, src_w) if winner_style == "spider_verse" else None

    # Read raw source frames once, pre-stylize + blend real Swing Motion-Echo Afterimages!
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    raw_frames: dict[int, np.ndarray] = {}
    for fi in range(f_start, f_end + 1):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        raw_frames[fi] = fr
    cap.release()

    avail_keys = sorted(raw_frames.keys())
    if len(avail_keys) < 3:
        return None
    f_start = avail_keys[0]
    f_end = avail_keys[-1]
    f_hit = float(max(f_start, min(f_end, shot.hit_frame)))
    f_bounce = float(
        shot.bounce_frame
        if shot.bounce_frame is not None
        else f_hit + max(8.0, (shot.end_frame - shot.hit_frame) * 0.65)
    )

    stylized: dict[int, np.ndarray] = {}
    for fi in avail_keys:
        p_bb = _interp_player_bbox_at_f(analysis.player_tracks, shot.player, float(fi))
        base_st = _stylize_winner_base_frame(raw_frames[fi], winner_style, p_bb, halftone_grid)
        # Motion-echo peaks during approach, swing & follow-through around f_hit
        echo_w = 1.0 - _smoothstep(2.0, 0.72 * fps, abs(float(fi) - (f_hit - 1.5)))
        stylized[fi] = _blend_motion_echo_afterimages(
            base_st,
            raw_frames[fi],
            raw_frames,
            fi,
            analysis.player_tracks,
            shot.player,
            winner_style,
            strength=0.32 + 0.68 * echo_w,
        )

    # Build variable slow-motion schedule WITH an authentic Impact Freeze-Frame Hit-Stop plateau!
    n_hitstop = max(3, min(10, int(round(n_frames * 0.085))))
    n_motion = max(4, n_frames - n_hitstop)
    raw_steps: list[float] = []
    for i in range(n_motion):
        u = i / float(max(1, n_motion - 1))
        approx_f = f_start + u * (f_end - f_start)
        dist_hit = abs(approx_f - f_hit) / max(1.0, 0.24 * fps)
        hit_w = math.exp(-0.5 * dist_hit * dist_hit)
        raw_steps.append(0.55 * (1.0 - hit_w) + 0.20 * hit_w)
    cum = np.cumsum(raw_steps)
    cum = (cum - cum[0]) / max(1e-6, float(cum[-1] - cum[0]))
    motion_sched = [f_start + float(c) * (f_end - f_start) for c in cum]

    # Splice the freeze-frame hit-stop plateau right where schedule crosses f_hit
    hit_insert_idx = min(
        range(len(motion_sched)), key=lambda idx: abs(motion_sched[idx] - f_hit)
    )
    hitstop_frames = [f_hit + (k / float(max(1, n_hitstop))) * 0.12 for k in range(n_hitstop)]
    full_schedule: list[tuple[float, bool, float]] = []
    for idx_m, fm in enumerate(motion_sched):
        full_schedule.append((fm, False, 0.0))
        if idx_m == hit_insert_idx:
            for hk, hf in enumerate(hitstop_frames):
                full_schedule.append((min(float(f_end), hf), True, hk / float(max(1, n_hitstop - 1))))
    # Trim/pad to exact n_frames
    if len(full_schedule) > n_frames:
        full_schedule = full_schedule[:n_frames]
    while len(full_schedule) < n_frames:
        full_schedule.append((float(f_end), False, 1.0))

    # Precompute exact real impact & bounce pixels + 3D world bounce coords
    hit_b = _interp_ball_at_f(analysis.ball_track, f_hit) or (shot.trajectory_3d[0] if shot.trajectory_3d else None)
    hit_u = float(hit_b.u) if hit_b is not None else src_w * 0.5
    hit_v = float(hit_b.v) if hit_b is not None else src_h * 0.5

    bounce_world_xy: Optional[tuple[float, float]] = None
    if shot.bounce_pos_m is not None:
        bounce_world_xy = (float(shot.bounce_pos_m[0]), float(shot.bounce_pos_m[1]))
        bu, bv = project_3d_to_image((shot.bounce_pos_m[0], shot.bounce_pos_m[1], 0.0), analysis.calibration)
        bnc_u = float(np.clip(bu, 20.0, src_w - 20.0))
        bnc_v = float(np.clip(bv, 20.0, src_h - 20.0))
    else:
        b_pt = _interp_ball_at_f(analysis.ball_track, f_bounce)
        bnc_u = float(b_pt.u) if b_pt is not None else hit_u
        bnc_v = float(b_pt.v) if b_pt is not None else hit_v
        if b_pt is not None:
            bounce_world_xy = (float(b_pt.x_m), float(b_pt.y_m))

    out_aspect = width / float(max(1, height))
    src_aspect = src_w / float(max(1, src_h))
    if out_aspect >= src_aspect:
        base_cw = float(src_w)
        base_ch = float(src_w) / out_aspect
    else:
        base_ch = float(src_h)
        base_cw = float(src_h) * out_aspect

    ar_segs_src: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for p1, p2 in COURT_WIREFRAME_SEGMENTS_3D:
        q1 = project_3d_to_image(p1, analysis.calibration)
        q2 = project_3d_to_image(p2, analysis.calibration)
        ar_segs_src.append(((float(q1[0]), float(q1[1])), (float(q2[0]), float(q2[1]))))

    callout_label = get_winner_callout_label(shot)
    shot_rgb = _winner_callout_rgb(shot, winner_style)

    f_title = get_font(max(26, int(min(width, height) * 0.058)), bold=True)
    f_speed = get_font(max(19, int(min(width, height) * 0.040)), bold=True)
    f_badge = get_font(max(12, int(min(width, height) * 0.022)), bold=True)

    cam_zoom = 1.12
    cam_cx = hit_u
    cam_cy = hit_v
    peak_zoom = 2.18 if shot.player == "far" else 1.82
    if out_aspect < 0.8:
        peak_zoom = 1.50 if shot.player == "far" else 1.30

    vg_w, vg_h = 96, max(54, int(round(96.0 / max(0.3, out_aspect))))
    gy_grid, gx_grid = np.mgrid[0:vg_h, 0:vg_w].astype(np.float32)
    gx_norm = gx_grid / float(max(1, vg_w - 1))
    gy_norm = gy_grid / float(max(1, vg_h - 1))

    out_frames: list[np.ndarray] = []
    impact_out_frame_idx: Optional[int] = None

    for out_idx, (f_cur, is_hitstop, hs_u) in enumerate(full_schedule):
        if impact_out_frame_idx is None and (is_hitstop or f_cur >= f_hit):
            impact_out_frame_idx = out_idx

        f0 = int(math.floor(f_cur))
        f1 = min(f_end, f0 + 1)
        alpha = max(0.0, min(1.0, f_cur - f0))
        img0 = stylized.get(f0, stylized[f_start])
        img1 = stylized.get(f1, img0)
        blended = img0 if (alpha <= 0.02 or f0 == f1) else cv2.addWeighted(img0, 1.0 - alpha, img1, alpha, 0.0)

        bb = _interp_player_bbox_at_f(analysis.player_tracks, shot.player, f_cur)
        if bb is not None:
            hx_px = 0.5 * (bb[0] + bb[2])
            hy_px = bb[1] + max(20.0, bb[3] - bb[1]) * 0.45
        else:
            hx_px, hy_px = hit_u, hit_v

        b_live = _interp_ball_at_f(analysis.ball_track, f_cur)
        bx_px = float(b_live.u) if b_live is not None else bnc_u
        by_px = float(b_live.v) if b_live is not None else bnc_v

        df_hit = f_cur - f_hit
        if df_hit < 0.0 and not is_hitstop:
            u = _smoothstep(float(f_start), f_hit, f_cur)
            tgt_zoom = 1.10 + (peak_zoom - 1.10) * u
            pull = _smoothstep(f_hit - 0.22 * fps, f_hit, f_cur) * 0.36
            tgt_cx = hx_px * (1.0 - pull) + hit_u * pull
            tgt_cy = hy_px * (1.0 - pull) + hit_v * pull
        elif is_hitstop or df_hit <= 0.22 * fps:
            u = hs_u if is_hitstop else _smoothstep(0.0, 0.22 * fps, df_hit)
            tgt_zoom = peak_zoom + 0.18 * math.sin(u * math.pi)
            tgt_cx = hx_px * 0.52 + hit_u * 0.48
            tgt_cy = hy_px * 0.52 + hit_v * 0.48
        else:
            u = _smoothstep(f_hit + 0.22 * fps, float(f_end), f_cur)
            tgt_zoom = peak_zoom * (1.0 - u) + 1.20 * u
            bw_t = _smoothstep(f_hit + 0.18 * fps, f_hit + 0.52 * fps, f_cur)
            bs_t = _smoothstep(f_bounce - 0.05 * fps, float(f_end), f_cur)
            mid_x = bx_px * (1.0 - bs_t) + bnc_u * bs_t
            mid_y = by_px * (1.0 - bs_t) + bnc_v * bs_t
            tgt_cx = (hx_px * 0.52 + hit_u * 0.48) * (1.0 - bw_t) + mid_x * bw_t
            tgt_cy = (hy_px * 0.52 + hit_v * 0.48) * (1.0 - bw_t) + mid_y * bw_t

        cam_zoom += (tgt_zoom - cam_zoom) * 0.20
        cam_cx += (tgt_cx - cam_cx) * 0.20
        cam_cy += (tgt_cy - cam_cy) * 0.20

        # Impact Camera Shake Micro-Punch!
        frames_since_imp = (out_idx - impact_out_frame_idx) if impact_out_frame_idx is not None else -1
        shake_dx = 0.0
        shake_dy = 0.0
        if 0 <= frames_since_imp <= 9:
            damp = math.exp(-frames_since_imp * 0.34) * (src_w * 0.010)
            shake_dx = math.sin(frames_since_imp * 2.35) * damp
            shake_dy = math.cos(frames_since_imp * 1.90) * damp

        cw = max(160.0, base_cw / max(1.0, cam_zoom))
        ch = max(120.0, base_ch / max(1.0, cam_zoom))
        x0 = max(0.0, min(src_w - cw, (cam_cx + shake_dx) - cw * 0.5))
        y0 = max(0.0, min(src_h - ch, (cam_cy + shake_dy) - ch * 0.5))

        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1 = min(src_w, max(ix0 + 2, int(round(x0 + cw))))
        iy1 = min(src_h, max(iy0 + 2, int(round(y0 + ch))))
        crop = blended[iy0:iy1, ix0:ix1]
        frame = cv2.resize(crop, (width, height), interpolation=cv2.INTER_CUBIC)

        sx_scale = width / float(max(1, ix1 - ix0))
        sy_scale = height / float(max(1, iy1 - iy0))

        def src_to_out(u_s: float, v_s: float) -> tuple[float, float]:
            return (u_s - ix0) * sx_scale, (v_s - iy0) * sy_scale

        # Impact pulse & shockwave progress
        imp_pulse = 0.0
        shock_phase = 0.0
        if is_hitstop:
            imp_pulse = 0.92
            shock_phase = hs_u * 0.45
        elif 0 <= frames_since_imp <= 16:
            imp_pulse = max(0.0, 1.0 - frames_since_imp / 10.0)
            shock_phase = min(1.0, 0.35 + (frames_since_imp / 16.0) * 0.65)

        # Spider-Verse RGB Chromatic Split punch right during contact hit-stop!
        if winner_style == "spider_verse" and imp_pulse > 0.15:
            shift_px = max(2, int(round(5.0 * imp_pulse)))
            b_ch, g_ch, r_ch = cv2.split(frame)
            r_ch = np.roll(r_ch, shift_px, axis=1)
            b_ch = np.roll(b_ch, -shift_px, axis=1)
            frame = cv2.merge([b_ch, g_ch, r_ch])

        # Dynamic spotlight vignette
        fx_out, fy_out = src_to_out(tgt_cx, tgt_cy)
        fx_n = max(0.15, min(0.85, fx_out / float(width)))
        fy_n = max(0.15, min(0.85, fy_out / float(height)))
        dist_f = np.sqrt(((gx_norm - fx_n) * 1.15) ** 2 + (gy_norm - fy_n) ** 2)
        vig_strength = 0.24 if winner_style == "neon_broadcast" else 0.38
        vig_s = 1.0 - np.clip((dist_f - 0.34) / 0.62, 0.0, 1.0) * vig_strength
        vig = cv2.resize(vig_s, (width, height), interpolation=cv2.INTER_LINEAR)
        frame = np.clip(frame.astype(np.float32) * vig[:, :, None], 0.0, 255.0).astype(np.uint8)

        # 1. Stylized AR Court Wireframe (Glowing Laser Grid in Neon Broadcast!)
        ar_layer = frame.copy()
        for q1, q2 in ar_segs_src:
            p1_o = (int(round(src_to_out(q1[0], q1[1])[0])), int(round(src_to_out(q1[0], q1[1])[1])))
            p2_o = (int(round(src_to_out(q2[0], q2[1])[0])), int(round(src_to_out(q2[0], q2[1])[1])))
            if winner_style == "neon_broadcast":
                cv2.line(ar_layer, p1_o, p2_o, (240, 210, 35), 4, cv2.LINE_AA)
                cv2.line(ar_layer, p1_o, p2_o, (255, 245, 200), 1, cv2.LINE_AA)
            elif winner_style == "esports_finisher":
                cv2.line(ar_layer, p1_o, p2_o, (40, 185, 250), 1, cv2.LINE_AA)
            else:
                cv2.line(ar_layer, p1_o, p2_o, (170, 235, 110), 1, cv2.LINE_AA)
        ar_alpha = 0.44 if winner_style == "neon_broadcast" else 0.22
        frame = cv2.addWeighted(ar_layer, ar_alpha, frame, 1.0 - ar_alpha, 0)

        # 2. BLAZING 3-LAYER COMET + FLYING ENERGY SPARKS (zero static ball dot!)
        trail_f_min = max(float(f_start), f_cur - 0.78 * fps)
        trail_pts = [b for b in analysis.ball_track if trail_f_min <= b.frame_idx <= f_cur]
        chain_2d: list[tuple[float, float]] = []
        last_bf = -999
        for b in trail_pts:
            if chain_2d and (b.frame_idx - last_bf) > 12:
                chain_2d.clear()
            chain_2d.append(src_to_out(b.u, b.v))
            last_bf = b.frame_idx
        if b_live is not None and chain_2d and (f_cur - last_bf) <= 12:
            chain_2d.append(src_to_out(b_live.u, b_live.v))

        if winner_style == "spider_verse":
            aura_bgr = (96, 60, 248)
            body_bgr = (28, 224, 252)
        elif winner_style == "neon_broadcast":
            aura_bgr = (242, 212, 34)
            body_bgr = (82, 246, 190)
        else:
            aura_bgr = (26, 112, 252)
            body_bgr = (42, 205, 255)

        if len(chain_2d) >= 2:
            smooth_pts = _catmull_rom_subdivide(chain_2d, steps=6)
            n_sp = len(smooth_pts)
            w_mult = math.sqrt(max(1.0, cam_zoom)) * (1.24 if f_cur >= f_hit else 0.92)
            glow = frame.copy()
            for k in range(1, n_sp):
                a_k = (k / float(n_sp - 1)) ** 1.3
                p0 = (int(round(smooth_pts[k - 1][0])), int(round(smooth_pts[k - 1][1])))
                p1 = (int(round(smooth_pts[k][0])), int(round(smooth_pts[k][1])))
                cv2.line(glow, p0, p1, aura_bgr, max(2, int(round((3.0 + 8.5 * a_k) * w_mult))), cv2.LINE_AA)
            frame = cv2.addWeighted(glow, 0.36, frame, 0.64, 0)

            for k in range(1, n_sp):
                frac = k / float(n_sp - 1)
                a_k = frac ** 1.25
                p0 = (int(round(smooth_pts[k - 1][0])), int(round(smooth_pts[k - 1][1])))
                p1 = (int(round(smooth_pts[k][0])), int(round(smooth_pts[k][1])))
                cv2.line(frame, p0, p1, body_bgr, max(1, int(round((1.1 + 3.6 * a_k) * w_mult))), cv2.LINE_AA)
                if frac > 0.38:
                    cv2.line(frame, p0, p1, (240, 255, 255), max(1, int(round((0.6 + 1.4 * a_k) * w_mult))), cv2.LINE_AA)

            # Deterministic flying energy sparks along comet wake!
            n_sparks = 18 if f_cur >= f_hit else 8
            sp_layer = frame.copy()
            for s in range(n_sparks):
                idx_p = int(
                    max(0, min(n_sp - 1, round((0.28 + 0.70 * _hash01(s * 17.3 + int(f_cur) * 0.7)) * (n_sp - 1))))
                )
                px_s, py_s = smooth_pts[idx_p]
                ph = ((out_idx * 0.09) + _hash01(s * 31.1)) % 1.0
                ang = _hash01(s * 53.7) * math.tau
                drift = ph * 18.0 * w_mult
                sx_p = int(round(px_s + math.cos(ang) * drift))
                sy_p = int(round(py_s + math.sin(ang) * drift + ph * ph * 9.0))
                rad_p = max(1, int(round((1.3 + 2.2 * (1.0 - ph)) * math.sqrt(max(1.0, cam_zoom)))))
                cv2.circle(sp_layer, (sx_p, sy_p), rad_p, body_bgr if s % 2 == 0 else aura_bgr, -1, cv2.LINE_AA)
            frame = cv2.addWeighted(sp_layer, 0.72, frame, 0.28, 0)

        # 3. IMPACT SHOCKWAVE RING + MANGA SPEED-LINES + LIGHTNING / STAR BURST!
        ix_o, iy_o = src_to_out(hit_u, hit_v)
        if 0.02 < shock_phase < 0.96:
            sh_layer = frame.copy()
            sh_rad = int(round(shock_phase * min(width, height) * 0.62))
            sh_col = (80, 238, 255) if winner_style != "neon_broadcast" else (245, 225, 50)
            cv2.circle(sh_layer, (int(round(ix_o)), int(round(iy_o))), max(8, sh_rad), sh_col, max(2, int(round(5 * (1.0 - shock_phase)))), cv2.LINE_AA)
            sh_w = min(0.55, (1.0 - shock_phase) * 0.65)
            frame = cv2.addWeighted(sh_layer, sh_w, frame, 1.0 - sh_w, 0)

        if imp_pulse > 0.05:
            exp = 1.0 - imp_pulse
            fx_layer = frame.copy()

            # Outer Manga Action Speed-Lines around viewport border!
            diag = math.hypot(width, height) * 0.55
            for r_i in range(28):
                ang = (r_i / 28.0) * math.tau + 0.11
                r_in = diag * (0.48 + 0.08 * _hash01(r_i * 9.1))
                r_out = diag * 1.15
                p_a = (int(round(ix_o + math.cos(ang) * r_in)), int(round(iy_o + math.sin(ang) * r_in)))
                p_b = (int(round(ix_o + math.cos(ang) * r_out)), int(round(iy_o + math.sin(ang) * r_out)))
                cv2.line(fx_layer, p_a, p_b, body_bgr, 2 if r_i % 3 == 0 else 1, cv2.LINE_AA)

            if winner_style == "esports_finisher":
                # Crackling jagged plasma lightning bolts around contact!
                for b_i in range(7):
                    base_a = (b_i / 7.0) * math.tau + exp * 0.5
                    pts_bolt = [(int(round(ix_o + math.cos(base_a) * 6)), int(round(iy_o + math.sin(base_a) * 6)))]
                    for seg_i in range(1, 5):
                        rr = (9.0 + seg_i * (10.0 + 12.0 * exp)) * math.sqrt(max(1.0, cam_zoom))
                        jit = (_hash01(b_i * 19 + seg_i * 7 + out_idx) - 0.5) * 0.45
                        pts_bolt.append((int(round(ix_o + math.cos(base_a + jit) * rr)), int(round(iy_o + math.sin(base_a + jit) * rr))))
                    b_c = (130, 245, 255) if b_i % 2 == 0 else (110, 95, 255)
                    for s_i in range(1, len(pts_bolt)):
                        cv2.line(fx_layer, pts_bolt[s_i - 1], pts_bolt[s_i], b_c, 2, cv2.LINE_AA)
            else:
                # 12-Ray Comic / Neon Contact Burst
                n_rays = 12 if winner_style == "spider_verse" else 8
                for k in range(n_rays):
                    ang = (k / float(n_rays)) * math.tau + 0.20
                    r0 = (7.0 + 14.0 * exp) * math.sqrt(max(1.0, cam_zoom))
                    r1 = (20.0 + (36.0 if k % 2 == 0 else 24.0) * exp) * math.sqrt(max(1.0, cam_zoom))
                    p0 = (int(round(ix_o + math.cos(ang) * r0)), int(round(iy_o + math.sin(ang) * r0)))
                    p1 = (int(round(ix_o + math.cos(ang) * r1)), int(round(iy_o + math.sin(ang) * r1)))
                    c_ray = (240, 225, 45) if (winner_style == "spider_verse" and k % 3 == 0) else (140, 250, 255)
                    cv2.line(fx_layer, p0, p1, c_ray, 3 if k % 2 == 0 else 2, cv2.LINE_AA)

            cv2.circle(fx_layer, (int(round(ix_o)), int(round(iy_o))), max(5, int(round(16 * math.sqrt(cam_zoom) * imp_pulse))), (225, 255, 255), -1, cv2.LINE_AA)
            w_fx = min(0.82, imp_pulse * 0.85)
            frame = cv2.addWeighted(fx_layer, w_fx, frame, 1.0 - w_fx, 0)

        # 4. 3D PERSPECTIVE COURT BOUNCE SHOCKWAVE + ENERGY PILLAR
        bounce_reached = f_cur >= f_bounce - 0.5
        if bounce_reached:
            bx_o, by_o = src_to_out(bnc_u, bnc_v)
            age = max(0.0, min(1.0, (f_cur - f_bounce) / max(1.0, 0.62 * fps)))
            is_in = shot.in_bounds is not False
            b_main = (245, 200, 48) if (is_in and winner_style == "neon_broadcast") else ((45, 210, 255) if (is_in and winner_style == "esports_finisher") else ((110, 225, 74) if is_in else (68, 68, 239)))
            b_acc = (94, 215, 45) if is_in else (68, 68, 239)

            shk_layer = frame.copy()
            for r_m, col_r, lw_r in [
                (0.18 + 1.35 * age, b_main, 3),
                (0.10 + 0.90 * max(0.0, age - 0.12), b_acc, 2),
            ]:
                if bounce_world_xy is not None:
                    ring_pts: list[tuple[int, int]] = []
                    for k in range(29):
                        ang = (k / 28.0) * math.tau
                        q_r = project_3d_to_image(
                            (bounce_world_xy[0] + math.cos(ang) * r_m, bounce_world_xy[1] + math.sin(ang) * r_m, 0.01),
                            analysis.calibration,
                        )
                        ro_x, ro_y = src_to_out(float(q_r[0]), float(q_r[1]))
                        ring_pts.append((int(round(ro_x)), int(round(ro_y))))
                    cv2.polylines(shk_layer, [np.array(ring_pts, dtype=np.int32)], False, col_r, lw_r, cv2.LINE_AA)
                else:
                    rx_e = max(6, int(round(r_m * 26.0 * math.sqrt(max(1.0, cam_zoom)))))
                    cv2.ellipse(shk_layer, (int(round(bx_o)), int(round(by_o))), (rx_e, max(3, int(round(rx_e * 0.42)))), 0, 0, 360, col_r, lw_r, cv2.LINE_AA)

            # Vertical energy light pillar right on floor impact
            if age < 0.45:
                p_h = int(round((48.0 + 52.0 * (1.0 - age)) * math.sqrt(max(1.0, cam_zoom))))
                hw_p = max(4, int(round(7.0 * math.sqrt(max(1.0, cam_zoom)))))
                pillar_poly = np.array(
                    [
                        [int(round(bx_o - hw_p)), int(round(by_o))],
                        [int(round(bx_o + hw_p)), int(round(by_o))],
                        [int(round(bx_o + 2)), int(round(by_o - p_h))],
                        [int(round(bx_o - 2)), int(round(by_o - p_h))],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(shk_layer, pillar_poly, b_main, lineType=cv2.LINE_AA)

            w_bnc = max(0.28, 0.88 - 0.58 * age)
            frame = cv2.addWeighted(shk_layer, w_bnc, frame, 1.0 - w_bnc, 0)
            cv2.ellipse(frame, (int(round(bx_o)), int(round(by_o))), (6, 3), 0, 0, 360, b_acc, -1, cv2.LINE_AA)

        # 5. Kinetic Broadcast Callout + Rolling Speed Odometer (0 -> top speed!)
        reveal = _smoothstep(float(f_start) + 1.0, min(f_hit, float(f_start) + 0.40 * fps), f_cur)
        odo_frac = _smoothstep(max(float(f_start), f_hit - 0.42 * fps), f_hit + 0.04 * fps, f_cur)
        if is_hitstop or (impact_out_frame_idx is not None and out_idx >= impact_out_frame_idx):
            odo_frac = 1.0
            reveal = 1.0

        frame = _draw_winner_callout_pillow(
            frame,
            width,
            height,
            shot,
            callout_label,
            shot_rgb,
            f_title,
            f_speed,
            f_badge,
            display_speed_kmh=shot.speed_kmh * odo_frac,
            reveal_progress=reveal,
            impact_active=(is_hitstop or imp_pulse > 0.35),
            bounce_reached=bounce_reached,
        )
        out_frames.append(frame)

    return out_frames


def render_winner_replay_frames(
    width: int,
    height: int,
    shot: ShotEvent,
    analysis: ProjectAnalysis,
    handedness: Handedness,
    n_frames: int = 120,
    source_video_path: Optional[str | Path] = None,
    winner_style: WinnerStyle = "spider_verse",
) -> list[np.ndarray]:
    """
    Render a 4-second (120-frame) Cinematic Winner Replay in 1 of 3 selectable styles
    ('spider_verse', 'neon_broadcast', 'esports_finisher') with Full Cinematic FX Suite.
    Falls back to offline 3D mannequin ONLY when `source_video_path` is omitted.
    """
    if source_video_path is not None:
        animated = _render_video_animated_winner_frames(
            source_video_path=source_video_path,
            width=width,
            height=height,
            shot=shot,
            analysis=analysis,
            n_frames=n_frames,
            winner_style=winner_style,
        )
        if animated:
            return animated
    foot_xy = resolve_player_anchor_xy(shot, analysis.player_tracks, handedness)
    hx, hy, hz = resolve_effective_hit_pos(shot, analysis.player_tracks)
    dir_y = 1.0 if foot_xy[1] <= 0.0 else -1.0

    if shot.bounce_pos_m is not None and (shot.bounce_pos_m[1] * dir_y > 0.3):
        bounce_xy = (float(shot.bounce_pos_m[0]), float(shot.bounce_pos_m[1]))
    else:
        bounce_xy = (float(np.clip(-hx * 0.65, -3.6, 3.6)), dir_y * 8.5)

    # Clean twilight stadium sky gradient
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        a = y / float(max(1, height - 1))
        bg[y, :] = (int(34 + 14 * a), int(20 + 10 * a), int(10 + 8 * a))

    callout_label = get_winner_callout_label(shot)
    shot_rgb = SHOT_COLORS_RGB.get(shot.shot_type, (56, 189, 248))

    f_title = get_font(max(26, int(min(width, height) * 0.058)), bold=True)
    f_speed = get_font(max(19, int(min(width, height) * 0.040)), bold=True)
    f_badge = get_font(max(12, int(min(width, height) * 0.022)), bold=True)

    out_frames: list[np.ndarray] = []

    for fidx in range(n_frames):
        phase = fidx / float(max(1, n_frames - 1))
        frame = bg.copy()

        pose = compute_mannequin_pose(
            shot,
            foot_xy,
            handedness,
            phase,
            player_tracks=analysis.player_tracks,
            calibration=analysis.calibration,
        )
        ball_pos, ball_trail = eval_winner_ball_pos(shot, phase, pose.sweetspot, analysis.player_tracks)
        bounce_u = min(1.0, max(0.0, (phase - 0.72) / 0.20)) if phase >= 0.72 else 0.0

        # Clean 3-Stage Broadcast Camera smoothly following live mannequin pelvis facing the net!
        pelv_x, pelv_y, _ = pose.joints["pelvis"]
        fx_c = pelv_x * 0.75 + hx * 0.25
        fy_c = pelv_y * 0.75 + hy * 0.25
        if phase < 0.34:
            u = phase / 0.34
            eye = np.array(
                [
                    fx_c + (2.4 - 0.6 * u),
                    fy_c - dir_y * (3.6 - 0.7 * u),
                    1.75 - 0.10 * u,
                ],
                dtype=np.float64,
            )
            target = np.array([fx_c * 0.85 + hx * 0.15, fy_c + dir_y * 1.8, max(0.85, hz * 0.8)], dtype=np.float64)
        elif phase < 0.64:
            u = (phase - 0.34) / 0.30
            base_ang = math.atan2(-dir_y * 2.9, 1.8)
            ang = base_ang + u * math.pi * 0.75
            rad = 3.1
            eye = np.array(
                [
                    fx_c + rad * math.cos(ang),
                    fy_c + rad * math.sin(ang),
                    1.65 + 0.25 * math.sin(u * math.pi),
                ],
                dtype=np.float64,
            )
            target = np.array([fx_c, fy_c + dir_y * 0.45, max(0.85, hz * 0.85)], dtype=np.float64)
        else:
            u = (phase - 0.64) / 0.36
            bx, by, bz = ball_pos
            eye = np.array(
                [
                    fx_c * (1.0 - 0.5 * u) + 1.8 * u,
                    fy_c - dir_y * (2.8 - 0.8 * u),
                    2.10 + 1.50 * u,
                ],
                dtype=np.float64,
            )
            target = np.array([bx * 0.75 + bounce_xy[0] * 0.25, by * 0.75 + bounce_xy[1] * 0.25, max(0.3, bz * 0.65)], dtype=np.float64)

        R, eye_v, pp, f_px = _build_cam(eye, target, width, height, fov_deg=48.0)

        # Draw clean 3D court + subtle bounce mark
        _draw_3d_court(frame, R, eye_v, pp, f_px, bounce_xy=bounce_xy, bounce_u=bounce_u, in_bounds=shot.in_bounds)

        # Soft natural dark contact shadow directly under mannequin pelvis
        pelv = pose.joints["pelvis"]
        sh_p = _proj_pt((pelv[0], pelv[1], 0.01), R, eye_v, pp, f_px)
        if sh_p is not None:
            rad_px = max(10, int(round(f_px * 0.48 / sh_p[2])))
            ov_s = frame.copy()
            cv2.ellipse(ov_s, (int(round(sh_p[0])), int(round(sh_p[1]))), (rad_px, max(4, int(rad_px * 0.45))), 0, 0, 360, (12, 16, 22), -1, cv2.LINE_AA)
            frame = cv2.addWeighted(ov_s, 0.38, frame, 0.62, 0)

        # Collect depth-sorted Body-kun mannequin & realistic Y-throat stringed racket primitives
        draw_items: list[tuple[float, str, tuple]] = []

        p_ls = _proj_pt(pose.joints["l_shoulder"], R, eye_v, pp, f_px)
        p_rs = _proj_pt(pose.joints["r_shoulder"], R, eye_v, pp, f_px)
        p_lh = _proj_pt(pose.joints["l_hip"], R, eye_v, pp, f_px)
        p_rh = _proj_pt(pose.joints["r_hip"], R, eye_v, pp, f_px)
        if p_ls and p_rs and p_lh and p_rh:
            torso_z = 0.25 * (p_ls[2] + p_rs[2] + p_lh[2] + p_rh[2]) + 0.03
            draw_items.append((torso_z, "torso_cuirass", (p_ls, p_rs, p_rh, p_lh)))

        for a_name, b_name in BONE_CONNECTIONS:
            pa = _proj_pt(pose.joints[a_name], R, eye_v, pp, f_px)
            pb = _proj_pt(pose.joints[b_name], R, eye_v, pp, f_px)
            if pa is None or pb is None:
                continue
            avg_z = 0.5 * (pa[2] + pb[2])
            r_m = _limb_radius_m(a_name, b_name)
            draw_items.append((avg_z, "bone", (pa, pb, r_m)))

        for j_name, j_pt in pose.joints.items():
            pj = _proj_pt(j_pt, R, eye_v, pp, f_px)
            if pj is None:
                continue
            draw_items.append((pj[2] - 0.02, "joint", (j_name, pj)))

        # Realistic Y-throat carbon racket + cross-hatched strings
        pb_r = _proj_pt(pose.racket_butt, R, eye_v, pp, f_px)
        pt_r = _proj_pt(pose.racket_throat, R, eye_v, pp, f_px)
        pt_l = _proj_pt(pose.racket_throat_left, R, eye_v, pp, f_px)
        pt_ri = _proj_pt(pose.racket_throat_right, R, eye_v, pp, f_px)
        hoop_proj = [_proj_pt(hp, R, eye_v, pp, f_px) for hp in pose.racket_hoop]

        if pb_r is not None and pt_r is not None:
            draw_items.append((0.5 * (pb_r[2] + pt_r[2]), "racket_grip", (pb_r, pt_r)))
        if pt_r is not None and pt_l is not None and pt_ri is not None:
            draw_items.append(((pt_r[2] + pt_l[2] + pt_ri[2]) / 3.0, "racket_throat", (pt_r, pt_l, pt_ri)))
        if all(hq is not None for hq in hoop_proj):
            avg_hz = float(np.mean([hq[2] for hq in hoop_proj if hq is not None]))
            # Compute projected string endpoints
            r_c = np.array(pose.sweetspot, dtype=np.float64)
            r_d = np.array(pose.racket_dir, dtype=np.float64)
            r_u = np.array(pose.racket_hoop_u, dtype=np.float64)
            string_lines: list[tuple[tuple[int, int], tuple[int, int]]] = []
            rx_s, ry_s = 0.156, 0.116
            for i in range(7):
                t = ((i + 1) / 8.0) * 2.0 - 1.0
                hl = rx_s * math.sqrt(max(0.05, 1.0 - t * t))
                base = r_c + r_u * (t * ry_s)
                qa = _proj_pt(base - r_d * hl, R, eye_v, pp, f_px)
                qb = _proj_pt(base + r_d * hl, R, eye_v, pp, f_px)
                if qa and qb:
                    string_lines.append(((int(round(qa[0])), int(round(qa[1]))), (int(round(qb[0])), int(round(qb[1])))))
            for i in range(9):
                t = ((i + 1) / 10.0) * 2.0 - 1.0
                hw = ry_s * math.sqrt(max(0.05, 1.0 - t * t))
                base = r_c + r_d * (t * rx_s)
                qa = _proj_pt(base - r_u * hw, R, eye_v, pp, f_px)
                qb = _proj_pt(base + r_u * hw, R, eye_v, pp, f_px)
                if qa and qb:
                    string_lines.append(((int(round(qa[0])), int(round(qa[1]))), (int(round(qb[0])), int(round(qb[1])))))
            draw_items.append((avg_hz, "racket_hoop", (hoop_proj, string_lines)))

        draw_items.sort(key=lambda item: -item[0])

        for _, kind, data in draw_items:
            if kind == "torso_cuirass":
                q_ls, q_rs, q_rh, q_lh = data
                poly = np.array(
                    [
                        [int(round(q_ls[0])), int(round(q_ls[1]))],
                        [int(round(q_rs[0])), int(round(q_rs[1]))],
                        [int(round(q_rh[0])), int(round(q_rh[1]))],
                        [int(round(q_lh[0])), int(round(q_lh[1]))],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(frame, poly, (208, 210, 214), lineType=cv2.LINE_AA)
                cv2.polylines(frame, [poly], True, (132, 136, 142), 2, cv2.LINE_AA)
            elif kind == "bone":
                pa, pb, r_m = data
                thick = max(3, int(round(2.0 * f_px * r_m / max(0.5, 0.5 * (pa[2] + pb[2])))))
                p0 = (int(round(pa[0])), int(round(pa[1])))
                p1 = (int(round(pb[0])), int(round(pb[1])))
                cv2.line(frame, p0, p1, (124, 128, 134), thick + 3, cv2.LINE_AA)
                cv2.line(frame, p0, p1, (214, 216, 220), thick, cv2.LINE_AA)
                cv2.line(frame, p0, p1, (240, 242, 246), max(1, thick // 3), cv2.LINE_AA)
            elif kind == "joint":
                j_name, pj = data
                cx_j, cy_j = int(round(pj[0])), int(round(pj[1]))
                if j_name == "head":
                    rx_h = max(7, int(round(f_px * 0.095 / pj[2])))
                    ry_h = max(9, int(round(f_px * 0.125 / pj[2])))
                    cv2.ellipse(frame, (cx_j, cy_j), (rx_h + 2, ry_h + 2), 0, 0, 360, (126, 130, 138), -1, cv2.LINE_AA)
                    cv2.ellipse(frame, (cx_j, cy_j), (rx_h, ry_h), 0, 0, 360, (218, 220, 224), -1, cv2.LINE_AA)
                    cv2.ellipse(
                        frame,
                        (cx_j - max(1, rx_h // 4), cy_j - max(1, ry_h // 4)),
                        (max(2, rx_h // 2), max(2, ry_h // 2)),
                        -15,
                        0,
                        360,
                        (242, 244, 248),
                        -1,
                        cv2.LINE_AA,
                    )
                elif j_name in ("l_ankle", "r_ankle"):
                    rad = max(3, int(round(f_px * 0.044 / pj[2])))
                    cv2.ellipse(frame, (cx_j + rad // 2, cy_j + rad // 2), (max(5, int(rad * 1.9)), max(3, int(rad * 0.85))), 0, 0, 360, (204, 206, 210), -1, cv2.LINE_AA)
                    cv2.circle(frame, (cx_j, cy_j), rad, (128, 132, 140), -1, cv2.LINE_AA)
                else:
                    # Subtle uniform matte light-gray Body-kun hinge joints (matches subject.jpg!)
                    rad = max(2, int(round(f_px * 0.036 / pj[2])))
                    cv2.circle(frame, (cx_j, cy_j), rad + 1, (152, 156, 162), -1, cv2.LINE_AA)
                    cv2.circle(frame, (cx_j, cy_j), rad, (186, 190, 196), -1, cv2.LINE_AA)
            elif kind == "racket_grip":
                pb_r, pt_r = data
                thick = max(3, int(round(f_px * 0.022 / max(0.5, pb_r[2]))))
                cv2.line(frame, (int(round(pb_r[0])), int(round(pb_r[1]))), (int(round(pt_r[0])), int(round(pt_r[1]))), (42, 34, 26), thick, cv2.LINE_AA)
            elif kind == "racket_throat":
                pt_r, pt_l, pt_ri = data
                thick = max(2, int(round(f_px * 0.015 / max(0.5, pt_r[2]))))
                p_t = (int(round(pt_r[0])), int(round(pt_r[1])))
                p_l = (int(round(pt_l[0])), int(round(pt_l[1])))
                p_ri = (int(round(pt_ri[0])), int(round(pt_ri[1])))
                cv2.line(frame, p_t, p_l, (34, 28, 22), thick, cv2.LINE_AA)
                cv2.line(frame, p_t, p_ri, (34, 28, 22), thick, cv2.LINE_AA)
                cv2.line(frame, p_l, p_ri, (34, 28, 22), max(1, thick - 1), cv2.LINE_AA)
            elif kind == "racket_hoop":
                hoop_proj, string_lines = data
                pts_2d = [(int(round(q[0])), int(round(q[1]))) for q in hoop_proj]
                arr = np.array(pts_2d, dtype=np.int32)
                # Cross-hatched white tennis strings
                ov_s = frame.copy()
                for sa, sb in string_lines:
                    cv2.line(ov_s, sa, sb, (238, 242, 248), 1, cv2.LINE_AA)
                frame = cv2.addWeighted(ov_s, 0.65, frame, 0.35, 0)
                # Matte carbon frame + subtle pro yellow side accents
                cv2.polylines(frame, [arr], True, (30, 26, 22), 4, cv2.LINE_AA)
                cv2.line(frame, pts_2d[3], pts_2d[5], (35, 215, 250), 2, cv2.LINE_AA)
                cv2.line(frame, pts_2d[11], pts_2d[13], (35, 215, 250), 2, cv2.LINE_AA)

        # Slim Optic-Yellow Tennis Ball Comet Trail (matches live Studio #d8f42e)
        trail_2d: list[tuple[int, int]] = []
        for tp in ball_trail:
            tq = _proj_pt(tp, R, eye_v, pp, f_px)
            if tq is not None:
                trail_2d.append((int(round(tq[0])), int(round(tq[1]))))
        if len(trail_2d) >= 2:
            for i in range(1, len(trail_2d)):
                a = i / float(len(trail_2d))
                cv2.line(frame, trail_2d[i - 1], trail_2d[i], (44, 242, 214), max(1, int(round(1.0 + 2.4 * a))), cv2.LINE_AA)

        bq = _proj_pt(ball_pos, R, eye_v, pp, f_px)
        if bq is not None:
            brad = max(4, min(14, int(round(f_px * 0.044 / bq[2]))))
            bc = (int(round(bq[0])), int(round(bq[1])))
            cv2.circle(frame, bc, brad + 1, (44, 242, 214), 1, cv2.LINE_AA)
            cv2.circle(frame, bc, brad, (52, 244, 218), -1, cv2.LINE_AA)

        # Simple, Colorful Shot Winner + Speed km/h Broadcast Callout (shared pixel-exact Pillow helper)
        out_frames.append(
            _draw_winner_callout_pillow(
                frame, width, height, shot, callout_label, shot_rgb, f_title, f_speed, f_badge
            )
        )

    return out_frames
