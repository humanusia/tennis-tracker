from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from app.cv.court_geometry import image_point_to_ground
from app.schemas.models import CourtCalibration, ManualBallPin, PlayerTrackFrame


@dataclass
class BallCandidate2D:
    u: float
    v: float
    area: float
    score: float
    yellow_score: float


@dataclass
class RawBallObservation:
    frame_idx: int
    timestamp_s: float
    u: float
    v: float
    confidence: float
    is_interpolated: bool = False
    is_manual_pin: bool = False


@dataclass
class _Tracklet:
    obs: list[RawBallObservation] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    closed: bool = False

    @property
    def last(self) -> RawBallObservation:
        return self.obs[-1]

    @property
    def first(self) -> RawBallObservation:
        return self.obs[0]

    def predict(self, target_frame: int) -> tuple[float, float, float]:
        """Predict (u, v, speed_px_per_frame) at target_frame using local quadratic/linear fit."""
        n = len(self.obs)
        last = self.obs[-1]
        dt = float(target_frame - last.frame_idx)
        if n == 1:
            return last.u, last.v, 14.0

        k = min(n, 5)
        recent = self.obs[-k:]
        ts = np.array([float(p.frame_idx - last.frame_idx) for p in recent], dtype=np.float64)
        us = np.array([p.u for p in recent], dtype=np.float64)
        vs = np.array([p.v for p in recent], dtype=np.float64)

        if k >= 3 and (ts[-1] - ts[0]) >= 2.0:
            cu = np.polyfit(ts, us, 1)
            cv = np.polyfit(ts, vs, min(2, k - 1))
            if len(cv) == 3 and (cv[0] < -1.5 or cv[0] > 4.5):
                cv = np.polyfit(ts, vs, 1)
            pred_u = float(np.polyval(cu, dt))
            pred_v = float(np.polyval(cv, dt))
            du = float(cu[0])
            dv = float(np.polyval(np.polyder(cv), 0.0))
            return pred_u, pred_v, math.hypot(du, dv)

        p0, p1 = self.obs[-2], self.obs[-1]
        step = max(1.0, float(p1.frame_idx - p0.frame_idx))
        du = (p1.u - p0.u) / step
        dv = (p1.v - p0.v) / step
        return last.u + du * dt, last.v + dv * dt, math.hypot(du, dv)


def _eval_optic_yellow_stats(
    pix_bgr: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """
    Evaluate peak optic-yellow tennis ball signature from top-25% brightest pixels
    inside an un-dilated motion contour (avoids dark fence/court border dilution).
    Returns (g_top, r_top, b_top, g_max, yellow_excess, g_minus_r).
    """
    b_vals = pix_bgr[:, 0].astype(np.float32)
    g_vals = pix_bgr[:, 1].astype(np.float32)
    r_vals = pix_bgr[:, 2].astype(np.float32)
    lum = 0.50 * g_vals + 0.35 * r_vals + 0.15 * b_vals
    k_top = max(1, len(lum) // 4)
    if k_top >= len(lum):
        top_idx = np.arange(len(lum))
    else:
        top_idx = np.argpartition(lum, -k_top)[-k_top:]

    g_top = float(np.mean(g_vals[top_idx]))
    r_top = float(np.mean(r_vals[top_idx]))
    b_top = float(np.mean(b_vals[top_idx]))
    g_max = float(np.max(g_vals))
    yellow_excess = 0.5 * (g_top + r_top) - b_top
    g_minus_r = g_top - r_top
    return g_top, r_top, b_top, g_max, yellow_excess, g_minus_r


def _fast_bgr_max_diff(curr_bgr: np.ndarray, bg_bgr: np.ndarray) -> np.ndarray:
    """SIMD-accelerated channel-wise max(|curr - bg|) — ~8x faster than np.max(absdiff, axis=2)."""
    diff = cv2.absdiff(curr_bgr, bg_bgr)
    b, g, r = cv2.split(diff)
    return cv2.max(cv2.max(b, g), r)


def _build_player_masks_fast(
    small_bgr: np.ndarray,
    bg_small_bgr: np.ndarray,
    full_w: int,
    full_h: int,
    scale_to_orig_x: float,
    scale_to_orig_y: float,
    k_open_s: np.ndarray,
    k_player_s: np.ndarray,
    k_zone_s: np.ndarray,
    calibration: Optional[CourtCalibration] = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[tuple[tuple[float, float, float, float], float, float]],
    Optional[tuple[tuple[float, float, float, float], float, float]],
]:
    """
    Build perspective-aware human player masks AND extract near/far player detections
    at half resolution (~4x-9x faster than full-HD connectedComponents + MOG2!).
    Returns (player_mask_full, player_zone_full, fg_max_full, best_near, best_far).
    """
    sh, sw = small_bgr.shape[:2]
    area_scale = (sw / float(max(1, full_w))) * (sh / float(max(1, full_h)))
    len_scale = sw / float(max(1, full_w))

    fg_max_s = _fast_bgr_max_diff(small_bgr, bg_small_bgr)
    _, fg_mask_s = cv2.threshold(fg_max_s, 22, 255, cv2.THRESH_BINARY)
    fg_mask_s = cv2.morphologyEx(fg_mask_s, cv2.MORPH_OPEN, k_open_s)

    # Guard against handheld panning camera where background diff covers > 25% of frame
    if float(cv2.countNonZero(fg_mask_s)) / float(max(1, sw * sh)) > 0.25:
        empty = np.zeros((full_h, full_w), dtype=np.uint8)
        fg_max_full = cv2.resize(fg_max_s, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        return empty, empty, empty, fg_max_full, None, None

    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_mask_s, connectivity=8)
    player_mask_s = np.zeros((sh, sw), dtype=np.uint8)
    far_y_cut = sh * 0.68

    near_area_min = max(30, int(round(220 * area_scale)))
    far_area_min = max(14, int(round(85 * area_scale)))
    near_len_min = max(12, int(round(38 * len_scale)))
    far_bh_min = max(8, int(round(24 * len_scale)))
    ball_guard_area = max(45, int(round(340 * area_scale)))
    ball_guard_len = max(12, int(round(36 * len_scale)))

    best_near_area = 0.0
    best_near: Optional[tuple[tuple[float, float, float, float], float, float]] = None
    best_far_area = 0.0
    best_far: Optional[tuple[tuple[float, float, float, float], float, float]] = None

    inv_x = full_w / float(sw)
    inv_y = full_h / float(sh)

    # Guard against neon-yellow shoes inside the lower 38% of any player silhouette!
    shoe_mask_s = np.zeros((sh, sw), dtype=np.uint8)
    for lid in range(1, num_l):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        x = int(stats[lid, cv2.CC_STAT_LEFT])
        y = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        cy = float(centroids[lid][1])

        is_near_human = area >= near_area_min or max(bw, bh) >= near_len_min
        is_far_human = (cy < far_y_cut) and (area >= far_area_min or bh >= far_bh_min)
        if not (is_near_human or is_far_human):
            continue

        # Protect a large close-up pure optic-yellow ball from entering player_mask
        if area < ball_guard_area and max(bw, bh) < ball_guard_len:
            roi_m = labels[y : y + bh, x : x + bw] == lid
            pix = small_bgr[y : y + bh, x : x + bw][roi_m]
            if len(pix) > 0:
                g_top, _, _, _, y_exc, g_m_r = _eval_optic_yellow_stats(pix)
                if g_top >= 205.0 and y_exc >= 42.0 and g_m_r >= -12.0:
                    continue

        player_mask_s[labels == lid] = 255
        # Mark bottom 38% (legs & shoes) as strict no-ball zone
        y_leg = int(y + bh * 0.62)
        shoe_mask_s[max(0, y_leg) : min(sh, y + bh + 4), max(0, x - 3) : min(sw, x + bw + 3)] = 255

        # Single-pass player extraction (replaces separate MOG2 video decode!)
        if calibration is not None and bh >= max(8, int(round(22 * len_scale))) and bh >= bw * 0.75:
            orig_x1 = x * inv_x * scale_to_orig_x
            orig_y1 = y * inv_y * scale_to_orig_y
            orig_x2 = (x + bw) * inv_x * scale_to_orig_x
            orig_y2 = (y + bh) * inv_y * scale_to_orig_y
            foot_u = 0.5 * (orig_x1 + orig_x2)
            foot_v = orig_y2
            gx, gy = image_point_to_ground(foot_u, foot_v, calibration)
            if abs(gx) <= 8.5 and abs(gy) <= 16.5:
                bb = (float(orig_x1), float(orig_y1), float(orig_x2), float(orig_y2))
                if gy < 0.0:
                    if area > best_near_area:
                        best_near_area = float(area)
                        best_near = (bb, float(gx), float(gy))
                else:
                    if area > best_far_area:
                        best_far_area = float(area)
                        best_far = (bb, float(gx), float(gy))

    player_mask_s = cv2.dilate(player_mask_s, k_player_s, iterations=1)
    player_zone_s = cv2.dilate(player_mask_s, k_zone_s, iterations=1)
    shoe_mask_s = cv2.dilate(shoe_mask_s, k_player_s, iterations=1)

    player_mask_full = cv2.resize(player_mask_s, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
    player_zone_full = cv2.resize(player_zone_s, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
    shoe_mask_full = cv2.resize(shoe_mask_s, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
    fg_max_full = cv2.resize(fg_max_s, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
    return player_mask_full, player_zone_full, shoe_mask_full, fg_max_full, best_near, best_far


def detect_ball_candidates(
    prev_bgr: Optional[np.ndarray],
    curr_bgr: np.ndarray,
    next_bgr: Optional[np.ndarray],
    calibration: Optional[CourtCalibration] = None,
    bg_bgr: Optional[np.ndarray] = None,
    bg_gray: Optional[np.ndarray] = None,
    player_mask: Optional[np.ndarray] = None,
    player_zone: Optional[np.ndarray] = None,
    shoe_mask: Optional[np.ndarray] = None,
    fg_max: Optional[np.ndarray] = None,
    prev_gray: Optional[np.ndarray] = None,
    curr_gray: Optional[np.ndarray] = None,
    next_gray: Optional[np.ndarray] = None,
    k_dil5: Optional[np.ndarray] = None,
) -> list[BallCandidate2D]:
    """
    Detect moving optic-yellow tennis ball candidates while strictly rejecting
    human players (limbs, skin tones, white shirts/shoes, shadows, and court lines).
    Uses cached grayscale frames and SIMD uint8 OpenCV ops for high throughput.
    """
    h, w = curr_bgr.shape[:2]
    cg = curr_gray if curr_gray is not None else cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    pg = prev_gray if prev_gray is not None else (cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY) if prev_bgr is not None else None)
    ng = next_gray if next_gray is not None else (cv2.cvtColor(next_bgr, cv2.COLOR_BGR2GRAY) if next_bgr is not None else None)

    if pg is not None and ng is not None:
        d1 = cv2.absdiff(cg, pg)
        d2 = cv2.absdiff(cg, ng)
        motion_and = cv2.min(d1, d2)
        motion_or = cv2.max(d1, d2)
    elif ng is not None:
        motion_and = cv2.absdiff(cg, ng)
        motion_or = motion_and
    elif pg is not None:
        motion_and = cv2.absdiff(cg, pg)
        motion_or = motion_and
    else:
        return []

    if bg_gray is not None and fg_max is not None:
        bright_delta = cv2.subtract(cg, bg_gray)
        _, m_and_bin = cv2.threshold(motion_and, 10, 255, cv2.THRESH_BINARY)
        _, m_or_bin = cv2.threshold(motion_or, 10, 255, cv2.THRESH_BINARY)
        _, b_bin = cv2.threshold(bright_delta, 8, 255, cv2.THRESH_BINARY)
        _, fg_bin = cv2.threshold(fg_max, 22, 255, cv2.THRESH_BINARY)

        fg_solid = cv2.bitwise_and(fg_bin, b_bin)
        dil_k = k_dil5 if k_dil5 is not None else np.ones((5, 5), np.uint8)
        m_or_dil = cv2.dilate(m_or_bin, dil_k, iterations=1)

        ball_m = cv2.bitwise_or(
            cv2.bitwise_and(m_and_bin, cv2.bitwise_or(b_bin, fg_bin)),
            cv2.bitwise_and(fg_solid, m_or_dil),
        )
        motion = motion_or
    else:
        _, ball_m = cv2.threshold(motion_or, 12, 255, cv2.THRESH_BINARY)
        motion = motion_or

    # Strictly subtract human player silhouettes while allowing ONLY unmistakable
    # saturated optic-yellow ball cores at UPPER-BODY/RACKET height (NEVER in lower-leg/shoe zones!)
    if player_mask is not None:
        outside_player = cv2.bitwise_and(ball_m, cv2.bitwise_not(player_mask))
        upper_player_mask = (
            cv2.bitwise_and(player_mask, cv2.bitwise_not(shoe_mask))
            if shoe_mask is not None
            else player_mask
        )
        inside_motion = cv2.bitwise_and(ball_m, upper_player_mask)
        rx, ry, rw, rh = cv2.boundingRect(inside_motion)
        if rw > 0 and rh > 0:
            roi_bgr = curr_bgr[ry : ry + rh, rx : rx + rw]
            roi_in = inside_motion[ry : ry + rh, rx : rx + rw]
            b_ch, g_ch, r_ch = cv2.split(roi_bgr)
            _, g_hi = cv2.threshold(g_ch, 204, 255, cv2.THRESH_BINARY)
            _, r_hi = cv2.threshold(r_ch, 179, 255, cv2.THRESH_BINARY)
            _, gb_hi = cv2.threshold(cv2.subtract(g_ch, b_ch), 77, 255, cv2.THRESH_BINARY)
            _, rb_hi = cv2.threshold(cv2.subtract(r_ch, b_ch), 61, 255, cv2.THRESH_BINARY)
            _, rg_ok = cv2.threshold(cv2.subtract(r_ch, g_ch), 12, 255, cv2.THRESH_BINARY_INV)
            pure_yellow = cv2.bitwise_and(
                cv2.bitwise_and(g_hi, r_hi),
                cv2.bitwise_and(cv2.bitwise_and(gb_hi, rb_hi), rg_ok),
            )
            roi_core = cv2.bitwise_and(roi_in, pure_yellow)
            outside_player[ry : ry + rh, rx : rx + rw] = cv2.bitwise_or(
                outside_player[ry : ry + rh, rx : rx + rw], roi_core
            )
        if shoe_mask is not None:
            outside_player = cv2.bitwise_and(outside_player, cv2.bitwise_not(shoe_mask))
        ball_m = outside_player

    y_min_roi = int(h * 0.02)
    y_max_roi = int(h * 0.99)
    if calibration is not None:
        c = calibration.corners
        top_y = min(c.far_left.y, c.far_right.y)
        y_min_roi = max(0, int(top_y - h * 0.35))

    contours, _ = cv2.findContours(ball_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[BallCandidate2D] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 3.0 or area > 380.0:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw <= 0 or bh <= 0 or max(bw, bh) > 48:
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect > 5.2:
            continue

        M = cv2.moments(cnt)
        cx = float(M["m10"] / M["m00"]) if M["m00"] > 0 else float(x + bw * 0.5)
        cy = float(M["m01"] / M["m00"]) if M["m00"] > 0 else float(y + bh * 0.5)
        if cy < y_min_roi or cy > y_max_roi:
            continue

        roi_m = ball_m[y : y + bh, x : x + bw] > 0
        roi_bgr = curr_bgr[y : y + bh, x : x + bw]
        pix = roi_bgr[roi_m]
        if len(pix) == 0:
            continue

        g_top, r_top, b_top, g_max, yellow_excess, g_minus_r = _eval_optic_yellow_stats(pix)
        g_minus_b = g_top - b_top

        near_player = False
        if player_zone is not None:
            icx = max(0, min(w - 1, int(round(cx))))
            icy = max(0, min(h - 1, int(round(cy))))
            near_player = bool(player_zone[icy, icx] > 0)

        if near_player:
            if g_top < 195.0 or yellow_excess < 34.0 or g_minus_b < 32.0 or g_minus_r < -12.0:
                continue
        else:
            if (g_top < 145.0 and g_max < 175.0) or r_top < 120.0:
                continue
            if g_minus_r < -20.0:
                continue
            if yellow_excess < 18.0 or g_minus_b < 18.0:
                continue

        bright_score = min(1.0, max(0.0, (g_top - 115.0) / 125.0))
        yellow_score = min(1.0, max(0.0, (yellow_excess - 10.0) / 68.0))
        tint_score = 1.0 if g_minus_r >= -5.0 else max(0.25, 1.0 + (g_minus_r + 5.0) / 22.0)

        perim = cv2.arcLength(cnt, True)
        compactness = min(1.0, (4.0 * math.pi * area) / (perim * perim + 1e-6))
        patch_motion = motion[y : y + bh, x : x + bw][roi_m]
        motion_score = min(1.0, float(np.mean(patch_motion)) / 50.0) if len(patch_motion) > 0 else 0.5
        size_prior = 1.0 if 6.0 <= area <= 150.0 else 0.78

        total_score = (
            (0.40 * bright_score + 0.34 * yellow_score + 0.14 * motion_score + 0.12 * compactness)
            * tint_score
            * size_prior
        )
        if total_score < 0.36:
            continue

        candidates.append(
            BallCandidate2D(
                u=cx,
                v=cy,
                area=area,
                score=float(total_score),
                yellow_score=float(yellow_score),
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:8]


def _suppress_static_hotspots(
    cands_per_frame: list[list[BallCandidate2D]],
    n_frames: int,
    cell_px: int = 28,
) -> list[list[BallCandidate2D]]:
    """Suppress image cells that fire repeatedly (e.g. swaying banner, flickering light, static player)."""
    counts: dict[tuple[int, int], int] = {}
    for cands in cands_per_frame:
        seen_cells: set[tuple[int, int]] = set()
        for c in cands:
            seen_cells.add((int(c.u // cell_px), int(c.v // cell_px)))
        for cell in seen_cells:
            counts[cell] = counts.get(cell, 0) + 1

    hotspot_thresh = max(40, int(n_frames * 0.14))
    hotspots = {cell for cell, cnt in counts.items() if cnt > hotspot_thresh}
    if not hotspots:
        return cands_per_frame

    cleaned: list[list[BallCandidate2D]] = []
    for cands in cands_per_frame:
        filtered = [
            c for c in cands
            if (int(c.u // cell_px), int(c.v // cell_px)) not in hotspots
        ]
        cleaned.append(filtered)
    return cleaned


def _build_verified_tracklets(
    cands_per_frame: list[list[BallCandidate2D]],
    pin_map: dict[int, ManualBallPin],
    fps: float,
    n_frames: int,
    max_gap: int = 6,
) -> list[_Tracklet]:
    """Multi-hypothesis constant-acceleration tracklet builder."""
    active: list[_Tracklet] = []
    finished: list[_Tracklet] = []

    for fidx in range(n_frames):
        ts = fidx / fps

        still_active: list[_Tracklet] = []
        for tr in active:
            if fidx - tr.last.frame_idx > max_gap:
                tr.closed = True
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        if fidx in pin_map:
            pin = pin_map[fidx]
            pin_obs = RawBallObservation(
                frame_idx=fidx,
                timestamp_s=ts,
                u=float(pin.u),
                v=float(pin.v),
                confidence=1.0,
                is_interpolated=False,
                is_manual_pin=True,
            )
            best_tr: Optional[_Tracklet] = None
            best_d = 180.0
            for tr in active:
                pu, pv, _ = tr.predict(fidx)
                d = min(
                    math.hypot(pin_obs.u - pu, pin_obs.v - pv),
                    math.hypot(pin_obs.u - tr.last.u, pin_obs.v - tr.last.v),
                )
                if d < best_d:
                    best_d = d
                    best_tr = tr
            if best_tr is not None:
                best_tr.obs.append(pin_obs)
                best_tr.scores.append(1.0)
            else:
                active.append(_Tracklet(obs=[pin_obs], scores=[1.0]))
            continue

        cands = cands_per_frame[fidx]
        if not cands:
            continue

        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(active):
            dt = fidx - tr.last.frame_idx
            if dt <= 0 or dt > max_gap:
                continue
            pu, pv, speed = tr.predict(fidx)
            if len(tr.obs) == 1:
                # Allow fast 200+ km/h serves (~40px/frame) to link from frame 0 seed
                pred_gate = max(48.0, 44.0 * dt)
            else:
                pred_gate = max(36.0, 0.48 * speed * dt + 22.0 * dt)
            rebound_gate = max(105.0, 1.45 * speed * dt + 32.0)

            for ci, c in enumerate(cands):
                d_pred = math.hypot(c.u - pu, c.v - pv)
                d_prev = math.hypot(c.u - tr.last.u, c.v - tr.last.v)
                if d_pred <= pred_gate:
                    cost = d_pred - 28.0 * c.score
                    pairs.append((cost, ti, ci))
                elif len(tr.obs) >= 3 and dt <= 3 and d_prev <= rebound_gate and c.score >= 0.56:
                    cost = d_prev * 1.15 + 24.0 - 30.0 * c.score
                    pairs.append((cost, ti, ci))

        pairs.sort(key=lambda x: x[0])
        matched_tr: set[int] = set()
        matched_c: set[int] = set()

        for _, ti, ci in pairs:
            if ti in matched_tr or ci in matched_c:
                continue
            matched_tr.add(ti)
            matched_c.add(ci)
            c = cands[ci]
            active[ti].obs.append(
                RawBallObservation(
                    frame_idx=fidx,
                    timestamp_s=ts,
                    u=c.u,
                    v=c.v,
                    confidence=min(0.99, max(0.38, c.score)),
                    is_interpolated=False,
                    is_manual_pin=False,
                )
            )
            active[ti].scores.append(c.score)

        for ci, c in enumerate(cands):
            if ci in matched_c:
                continue
            if c.score >= 0.48:
                active.append(
                    _Tracklet(
                        obs=[
                            RawBallObservation(
                                frame_idx=fidx,
                                timestamp_s=ts,
                                u=c.u,
                                v=c.v,
                                confidence=min(0.98, max(0.42, c.score)),
                                is_interpolated=False,
                                is_manual_pin=False,
                            )
                        ],
                        scores=[c.score],
                    )
                )

    finished.extend(active)
    return finished


def _tracklet_quality(tr: _Tracklet) -> float:
    has_pin = any(p.is_manual_pin for p in tr.obs)
    n = len(tr.obs)
    if has_pin:
        return 1000.0 + n

    if n < 4:
        return 0.0

    us = np.array([p.u for p in tr.obs], dtype=np.float64)
    vs = np.array([p.v for p in tr.obs], dtype=np.float64)
    fs = np.array([float(p.frame_idx) for p in tr.obs], dtype=np.float64)

    span_u = float(np.max(us) - np.min(us))
    span_v = float(np.max(vs) - np.min(vs))
    max_span = max(span_u, span_v)
    path_len = float(np.sum(np.hypot(np.diff(us), np.diff(vs))))
    net_d = float(math.hypot(us[-1] - us[0], vs[-1] - vs[0]))
    mean_score = float(np.mean(tr.scores)) if tr.scores else 0.5
    high_score_frac = float(np.mean([s >= 0.72 for s in tr.scores])) if tr.scores else 0.0

    if max_span < 22.0 or path_len < 36.0:
        return 0.0
    if n >= 6 and net_d < 18.0 and max_span < 34.0:
        return 0.0
    if n < 7 and (net_d < 28.0 or (net_d / (path_len + 1e-6)) < 0.45):
        return 0.0

    rmses: list[float] = []
    if n >= 5:
        win = min(7, n)
        for i0 in range(0, n - win + 1, max(1, win // 2)):
            sl_t = fs[i0 : i0 + win] - fs[i0]
            sl_u = us[i0 : i0 + win]
            sl_v = vs[i0 : i0 + win]
            cu = np.polyfit(sl_t, sl_u, 2)
            cv = np.polyfit(sl_t, sl_v, 2)
            eu = np.polyval(cu, sl_t) - sl_u
            ev = np.polyval(cv, sl_t) - sl_v
            rmses.append(float(np.sqrt(np.mean(eu * eu + ev * ev))))
    med_rmse = float(np.median(rmses)) if rmses else 2.0

    if med_rmse > 14.0 and high_score_frac < 0.65:
        return 0.0
    if mean_score < 0.54 and not (n >= 7 and med_rmse < 5.5 and mean_score >= 0.46):
        return 0.0

    smooth_bonus = max(0.5, 1.35 - med_rmse / 12.0)
    return float(n * (0.35 + mean_score) * (1.0 + min(2.0, path_len / 180.0)) * smooth_bonus)


def _select_single_ball_track(tracklets: list[_Tracklet]) -> list[RawBallObservation]:
    scored: list[tuple[float, _Tracklet]] = []
    for tr in tracklets:
        q = _tracklet_quality(tr)
        if q > 0.0:
            scored.append((q, tr))

    scored.sort(key=lambda x: -x[0])

    obs_by_frame: dict[int, RawBallObservation] = {}
    for _, tr in scored:
        free_obs = [p for p in tr.obs if p.frame_idx not in obs_by_frame]
        has_pin = any(p.is_manual_pin for p in free_obs)
        if not has_pin and len(free_obs) < 3:
            continue
        for p in free_obs:
            if not p.is_manual_pin and obs_by_frame:
                # Continuity gate: a lower-ranked tracklet filling a gap must agree with
                # the already-accepted track around it. Without this, a false tracklet
                # (shoe/banner blob) injects a teleport into top/side view ("halu").
                frames_sorted = sorted(obs_by_frame.keys())
                prev_f = max((f for f in frames_sorted if f < p.frame_idx), default=None)
                next_f = min((f for f in frames_sorted if f > p.frame_idx), default=None)
                rejected = False
                if prev_f is not None and next_f is not None and (next_f - prev_f) <= 8:
                    a = obs_by_frame[prev_f]
                    b = obs_by_frame[next_f]
                    alpha = (p.frame_idx - prev_f) / float(next_f - prev_f)
                    exp_u = a.u + alpha * (b.u - a.u)
                    exp_v = a.v + alpha * (b.v - a.v)
                    if math.hypot(p.u - exp_u, p.v - exp_v) > 48.0:
                        rejected = True
                elif prev_f is not None and (p.frame_idx - prev_f) <= 3:
                    a = obs_by_frame[prev_f]
                    if math.hypot(p.u - a.u, p.v - a.v) > 120.0 * (p.frame_idx - prev_f):
                        rejected = True
                elif next_f is not None and (next_f - p.frame_idx) <= 3:
                    b = obs_by_frame[next_f]
                    if math.hypot(p.u - b.u, p.v - b.v) > 120.0 * (next_f - p.frame_idx):
                        rejected = True
                if rejected:
                    continue
            obs_by_frame[p.frame_idx] = p

    return [obs_by_frame[k] for k in sorted(obs_by_frame.keys())]


def _remove_spike_outliers(
    obs: list[RawBallObservation],
    passes: int = 2,
) -> list[RawBallObservation]:
    """
    Remove isolated 1-frame (or 2-frame) false-blob spikes that jump far off the chord
    connecting immediate neighbors and immediately snap back on the next frame.
    """
    pts = list(obs)
    for _ in range(passes):
        if len(pts) < 3:
            break
        keep: list[RawBallObservation] = [pts[0]]
        for i in range(1, len(pts) - 1):
            p_prev = keep[-1]
            p_cur = pts[i]
            p_next = pts[i + 1]
            if p_cur.is_manual_pin:
                keep.append(p_cur)
                continue
            dt_tot = p_next.frame_idx - p_prev.frame_idx
            if 2 <= dt_tot <= 6:
                alpha = (p_cur.frame_idx - p_prev.frame_idx) / float(dt_tot)
                exp_u = p_prev.u + alpha * (p_next.u - p_prev.u)
                exp_v = p_prev.v + alpha * (p_next.v - p_prev.v)
                dev = math.hypot(p_cur.u - exp_u, p_cur.v - exp_v)
                d_chord = math.hypot(p_next.u - p_prev.u, p_next.v - p_prev.v)
                d_path = math.hypot(p_cur.u - p_prev.u, p_cur.v - p_prev.v) + math.hypot(
                    p_next.u - p_cur.u, p_next.v - p_cur.v
                )
                # Spike shoots off the chord and snaps right back. A real hit/bounce
                # kink also deviates from the chord, so for smaller deviations we
                # require confirmation: the following point returns to the pre-spike
                # trajectory line (snap-back), instead of continuing in a new
                # direction the way a struck/bounced ball does.
                snap_back = False
                if i + 2 < len(pts):
                    p_after = pts[i + 2]
                    dt_after = p_after.frame_idx - p_prev.frame_idx
                    if 3 <= dt_after <= 8:
                        a2 = (p_next.frame_idx - p_prev.frame_idx) / float(dt_after)
                        # Where the pre->after chord predicts p_next to be:
                        pred_u = p_prev.u + a2 * (p_after.u - p_prev.u)
                        pred_v = p_prev.v + a2 * (p_after.v - p_prev.v)
                        snap_back = math.hypot(p_next.u - pred_u, p_next.v - pred_v) <= 20.0
                if dev > 42.0 and d_chord < 0.72 * d_path:
                    continue
                if snap_back and dev > 17.0 and d_chord < 0.88 * d_path:
                    continue
            keep.append(p_cur)
        keep.append(pts[-1])
        pts = keep
    return pts


def _parabolic_gap_fill_and_smooth(
    obs: list[RawBallObservation],
    fps: float,
    max_fill_gap: int = 6,
) -> list[RawBallObservation]:
    # Only interpolate short occlusions (<=0.15s). Longer gaps stay empty so
    # top/side view shows "not detected" instead of an invented position.
    max_fill_gap = max(2, min(int(max_fill_gap), int(round(0.15 * max(10.0, float(fps))))))
    if len(obs) < 2:
        return obs

    filled: list[RawBallObservation] = [obs[0]]
    n = len(obs)
    for i in range(n - 1):
        p0 = obs[i]
        p1 = obs[i + 1]
        gap = p1.frame_idx - p0.frame_idx
        dist = math.hypot(p1.u - p0.u, p1.v - p0.v)

        if 1 < gap <= max_fill_gap and dist <= 72.0 * gap:
            ctx_pts: list[RawBallObservation] = []
            for j in range(max(0, i - 2), i + 1):
                if p0.frame_idx - obs[j].frame_idx <= 8:
                    ctx_pts.append(obs[j])
            for j in range(i + 1, min(n, i + 4)):
                if obs[j].frame_idx - p1.frame_idx <= 8:
                    ctx_pts.append(obs[j])

            use_quad = False
            cu = np.zeros(3)
            cv = np.zeros(3)
            t_ref = float(p0.frame_idx)
            if len(ctx_pts) >= 4:
                ts = np.array([float(p.frame_idx) - t_ref for p in ctx_pts], dtype=np.float64)
                us = np.array([p.u for p in ctx_pts], dtype=np.float64)
                vs = np.array([p.v for p in ctx_pts], dtype=np.float64)
                cu = np.polyfit(ts, us, 2)
                cv = np.polyfit(ts, vs, 2)
                mid_tau = 0.5 * gap
                mid_u = float(np.polyval(cu, mid_tau))
                mid_v = float(np.polyval(cv, mid_tau))
                lin_u = 0.5 * (p0.u + p1.u)
                lin_v = 0.5 * (p0.v + p1.v)
                fit_err = float(
                    np.sqrt(
                        np.mean((np.polyval(cu, ts) - us) ** 2 + (np.polyval(cv, ts) - vs) ** 2)
                    )
                )
                if math.hypot(mid_u - lin_u, mid_v - lin_v) <= max(28.0, dist * 0.35) and fit_err <= 9.0:
                    use_quad = True

            for step in range(1, gap):
                fidx = p0.frame_idx + step
                alpha = step / float(gap)
                if use_quad:
                    qu = float(np.polyval(cu, float(step)))
                    qv = float(np.polyval(cv, float(step)))
                    q0u, q0v = float(np.polyval(cu, 0.0)), float(np.polyval(cv, 0.0))
                    q1u, q1v = float(np.polyval(cu, float(gap))), float(np.polyval(cv, float(gap)))
                    iu = qu + (1.0 - alpha) * (p0.u - q0u) + alpha * (p1.u - q1u)
                    iv = qv + (1.0 - alpha) * (p0.v - q0v) + alpha * (p1.v - q1v)
                else:
                    iu = p0.u + alpha * (p1.u - p0.u)
                    iv = p0.v + alpha * (p1.v - p0.v)

                filled.append(
                    RawBallObservation(
                        frame_idx=fidx,
                        timestamp_s=fidx / fps,
                        u=iu,
                        v=iv,
                        confidence=round(min(p0.confidence, p1.confidence) * 0.72, 3),
                        is_interpolated=True,
                        is_manual_pin=False,
                    )
                )
        filled.append(p1)

    m = len(filled)
    if m < 3:
        return filled

    smoothed: list[RawBallObservation] = [filled[0]]
    for i in range(1, m - 1):
        prev_p = filled[i - 1]
        cur_p = filled[i]
        next_p = filled[i + 1]

        if (
            cur_p.is_manual_pin
            or (cur_p.frame_idx - prev_p.frame_idx) != 1
            or (next_p.frame_idx - cur_p.frame_idx) != 1
        ):
            smoothed.append(cur_p)
            continue

        v1x, v1y = cur_p.u - prev_p.u, cur_p.v - prev_p.v
        v2x, v2y = next_p.u - cur_p.u, next_p.v - cur_p.v
        s1, s2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        is_kink = False
        if s1 > 1.5 and s2 > 1.5:
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (s1 * s2)))
            if math.degrees(math.acos(cos_a)) > 26.0:
                is_kink = True

        if is_kink:
            smoothed.append(cur_p)
        else:
            su = 0.20 * prev_p.u + 0.60 * cur_p.u + 0.20 * next_p.u
            sv = 0.20 * prev_p.v + 0.60 * cur_p.v + 0.20 * next_p.v
            smoothed.append(
                RawBallObservation(
                    frame_idx=cur_p.frame_idx,
                    timestamp_s=cur_p.timestamp_s,
                    u=su,
                    v=sv,
                    confidence=cur_p.confidence,
                    is_interpolated=cur_p.is_interpolated,
                    is_manual_pin=cur_p.is_manual_pin,
                )
            )
    smoothed.append(filled[-1])
    return smoothed


def track_ball_and_players_sequence(
    video_path: str | Path,
    calibration: Optional[CourtCalibration] = None,
    manual_pins: Optional[list[ManualBallPin]] = None,
    on_progress: Optional[Callable[[int, str], None]] = None,
) -> tuple[list[RawBallObservation], list[PlayerTrackFrame], float, int, int, int]:
    """
    High-speed SINGLE-PASS streaming CV tracker (~4-5x faster than legacy 2-pass):
      - Pass 1: Sample 35 frames for static median background (<1s)
      - Pass 2: Single sequential decode pass with cached grayscale rolling window,
        half-resolution player masking & near/far player extraction, and SIMD uint8 ball ops!
    Returns (ball_observations, player_tracks, fps, orig_width, orig_height, frame_count).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    est_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Cap working ball-detection resolution at 1280px wide (saves 4x-9x on 1080p/4K videos!)
    work_scale = min(1.0, 1280.0 / float(max(1, orig_w)))
    work_w = max(320, int(round(orig_w * work_scale)))
    work_h = max(180, int(round(orig_h * work_scale)))
    scale_to_orig_x = orig_w / float(work_w)
    scale_to_orig_y = orig_h / float(work_h)

    # Half-res for human player masking & tracking (~640x360 = 4x fewer pixels)
    small_w = max(320, min(640, work_w // 2))
    small_h = max(180, int(round(work_h * (small_w / float(work_w)))))

    if on_progress:
        on_progress(2, "Sampling court background...")

    samples: list[np.ndarray] = []
    if est_frames > 0:
        n_samples = min(35, est_frames)
        sample_idxs = np.linspace(0, max(0, est_frames - 1), n_samples, dtype=int)
        for sidx in sample_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sidx))
            ok, sf = cap.read()
            if ok and sf is not None:
                if work_scale < 0.999:
                    sf = cv2.resize(sf, (work_w, work_h), interpolation=cv2.INTER_AREA)
                samples.append(sf)

    if not samples:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while len(samples) < 35:
            ok, sf = cap.read()
            if not ok:
                break
            if work_scale < 0.999:
                sf = cv2.resize(sf, (work_w, work_h), interpolation=cv2.INTER_AREA)
            samples.append(sf)

    if not samples:
        cap.release()
        return [], [], fps, orig_w, orig_h, 0

    bg_bgr = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)
    bg_gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
    bg_small_bgr = cv2.resize(bg_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    del samples

    if on_progress:
        on_progress(8, "Tracking ball & players...")

    pin_map: dict[int, ManualBallPin] = {}
    if manual_pins:
        for p in manual_pins:
            pin_map[int(p.frame_idx)] = p

    # Scaled calibration copy only for ROI check if working frame was resized
    work_cal = calibration
    if calibration is not None and work_scale < 0.999:
        c = calibration.corners
        work_cal = calibration.model_copy(
            update={
                "corners": c.model_copy(
                    update={
                        "far_left": c.far_left.model_copy(update={"x": c.far_left.x * work_scale, "y": c.far_left.y * work_scale}),
                        "far_right": c.far_right.model_copy(update={"x": c.far_right.x * work_scale, "y": c.far_right.y * work_scale}),
                    }
                )
            }
        )

    k_open_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_player_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_zone_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_dil5 = np.ones((5, 5), np.uint8)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    raw_cands_per_frame: list[list[BallCandidate2D]] = []
    player_tracks: list[PlayerTrackFrame] = []
    last_near: Optional[tuple[float, float, float, float, float, float]] = None
    last_far: Optional[tuple[float, float, float, float, float, float]] = None

    def _read_work_frame() -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        ok, fr = cap.read()
        if not ok or fr is None:
            return None, None
        if work_scale < 0.999:
            fr = cv2.resize(fr, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        return fr, cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)

    prev_f: Optional[np.ndarray] = None
    prev_g: Optional[np.ndarray] = None
    curr_f, curr_g = _read_work_frame()
    if curr_f is None or curr_g is None:
        cap.release()
        return [], [], fps, orig_w, orig_h, 0

    n_frames = 0
    last_reported_pct = 8
    denom_est = max(1, est_frames)

    while curr_f is not None and curr_g is not None:
        next_f, next_g = _read_work_frame()

        small_bgr = cv2.resize(curr_f, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        player_mask, player_zone, shoe_mask, fg_max, best_near, best_far = _build_player_masks_fast(
            small_bgr,
            bg_small_bgr,
            full_w=work_w,
            full_h=work_h,
            scale_to_orig_x=scale_to_orig_x,
            scale_to_orig_y=scale_to_orig_y,
            k_open_s=k_open_s,
            k_player_s=k_player_s,
            k_zone_s=k_zone_s,
            calibration=calibration,
        )

        # Record smoothed near/far players in the SAME pass (zero 2nd decode!)
        ts = n_frames / fps
        if best_near is not None:
            bb, gx, gy = best_near
            if last_near is not None:
                gx = 0.65 * gx + 0.35 * last_near[4]
                gy = 0.65 * gy + 0.35 * last_near[5]
            last_near = (*bb, gx, gy)
            player_tracks.append(
                PlayerTrackFrame(
                    frame_idx=n_frames,
                    timestamp_s=round(ts, 3),
                    side="near",
                    bbox=bb,
                    foot_x_m=round(gx, 3),
                    foot_y_m=round(gy, 3),
                )
            )
        elif last_near is not None:
            player_tracks.append(
                PlayerTrackFrame(
                    frame_idx=n_frames,
                    timestamp_s=round(ts, 3),
                    side="near",
                    bbox=last_near[:4],
                    foot_x_m=round(last_near[4], 3),
                    foot_y_m=round(last_near[5], 3),
                )
            )

        if best_far is not None:
            bb, gx, gy = best_far
            if last_far is not None:
                gx = 0.65 * gx + 0.35 * last_far[4]
                gy = 0.65 * gy + 0.35 * last_far[5]
            last_far = (*bb, gx, gy)
            player_tracks.append(
                PlayerTrackFrame(
                    frame_idx=n_frames,
                    timestamp_s=round(ts, 3),
                    side="far",
                    bbox=bb,
                    foot_x_m=round(gx, 3),
                    foot_y_m=round(gy, 3),
                )
            )
        elif last_far is not None:
            player_tracks.append(
                PlayerTrackFrame(
                    frame_idx=n_frames,
                    timestamp_s=round(ts, 3),
                    side="far",
                    bbox=last_far[:4],
                    foot_x_m=round(last_far[4], 3),
                    foot_y_m=round(last_far[5], 3),
                )
            )

        cands = detect_ball_candidates(
            prev_f,
            curr_f,
            next_f,
            calibration=work_cal,
            bg_bgr=bg_bgr,
            bg_gray=bg_gray,
            player_mask=player_mask,
            player_zone=player_zone,
            shoe_mask=shoe_mask,
            fg_max=fg_max,
            prev_gray=prev_g,
            curr_gray=curr_g,
            next_gray=next_g,
            k_dil5=k_dil5,
        )
        # Map candidate pixel coords back to original video resolution if downscaled
        if work_scale < 0.999 and cands:
            cands = [
                BallCandidate2D(
                    u=c.u * scale_to_orig_x,
                    v=c.v * scale_to_orig_y,
                    area=c.area * scale_to_orig_x * scale_to_orig_y,
                    score=c.score,
                    yellow_score=c.yellow_score,
                )
                for c in cands
            ]
        raw_cands_per_frame.append(cands)
        n_frames += 1

        if on_progress is not None and (n_frames % 25 == 0):
            pct = 8 + int(min(1.0, n_frames / float(denom_est)) * 74)
            if pct >= last_reported_pct + 2:
                last_reported_pct = pct
                on_progress(pct, f"Tracking ball & players ({n_frames:,} / {denom_est:,} frames)")

        prev_f, prev_g = curr_f, curr_g
        curr_f, curr_g = next_f, next_g

    cap.release()

    if on_progress:
        on_progress(84, "Linking ball arcs & smoothing trajectory...")

    cands_per_frame = _suppress_static_hotspots(raw_cands_per_frame, n_frames)
    tracklets = _build_verified_tracklets(cands_per_frame, pin_map, fps, n_frames)
    selected = _select_single_ball_track(tracklets)
    cleaned = _remove_spike_outliers(selected)
    smoothed = _parabolic_gap_fill_and_smooth(cleaned, fps, max_fill_gap=6)
    try:
        from app.cv.neural_tracker import smooth_player_tracks

        player_tracks = smooth_player_tracks(player_tracks, fps=fps)
    except Exception:
        pass
    return smoothed, player_tracks, fps, orig_w, orig_h, n_frames


def track_ball_and_players_auto(
    video_path: str | Path,
    calibration: Optional[CourtCalibration] = None,
    manual_pins: Optional[list[ManualBallPin]] = None,
    on_progress: Optional[Callable[[int, str], None]] = None,
    prefer_neural: bool = True,
) -> tuple[list[RawBallObservation], list[PlayerTrackFrame], float, int, int, int, str]:
    """
    Auto-selecting tracker:
      - Real tennis footage (humans detected by YOLOv8n-Pose probe) -> SwingVision-grade
        TrackNet 3-frame spatiotemporal ball CNN + YOLOv8n-Pose 17-keypoint skeleton engine.
      - Synthetic / offline environments without neural weights -> fast 1-pass shoe-shielded CV.
    Returns (ball_observations, player_tracks, fps, width, height, n_frames, engine_label).
    """
    if prefer_neural:
        try:
            from app.cv.neural_tracker import (
                should_use_neural_tracker,
                track_ball_and_players_neural,
            )

            if should_use_neural_tracker(video_path):
                obs, ptracks, fps, w, h, n_frames, engine = track_ball_and_players_neural(
                    video_path,
                    calibration=calibration,
                    manual_pins=manual_pins,
                    on_progress=on_progress,
                )
                # Accept neural output whenever it captured meaningful ball motion
                min_valid = min(10, max(4, int(n_frames * 0.04)))
                if len(obs) >= min_valid:
                    return obs, ptracks, fps, w, h, n_frames, engine
        except Exception:
            # Graceful fallback to deterministic shoe-shielded CV tracker
            pass

    obs, ptracks, fps, w, h, n_frames = track_ball_and_players_sequence(
        video_path,
        calibration=calibration,
        manual_pins=manual_pins,
        on_progress=on_progress,
    )
    return obs, ptracks, fps, w, h, n_frames, "cv_fast"


def track_ball_sequence(
    video_path: str | Path,
    calibration: Optional[CourtCalibration] = None,
    manual_pins: Optional[list[ManualBallPin]] = None,
) -> tuple[list[RawBallObservation], float, int, int, int]:
    """Backward-compatible wrapper returning (observations, fps, width, height, frame_count)."""
    obs, _, fps, w, h, n_frames = track_ball_and_players_sequence(
        video_path, calibration=calibration, manual_pins=manual_pins
    )
    return obs, fps, w, h, n_frames
