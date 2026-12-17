from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.config import (
    HALF_LENGTH_M,
    NET_HEIGHT_CENTER_M,
    SERVICE_LINE_DIST_M,
)
from app.renderer.hud_overlay import (
    SHOT_COLORS_BGR,
    _catmull_rom_subdivide,
    extract_active_rally_ribbon,
    get_font,
)
from app.schemas.models import OverlayOptions, ProjectAnalysis, ShotEvent


def render_side_view_panel(
    width: int,
    height: int,
    analysis: ProjectAnalysis,
    frame_idx: int,
    active_shot: Optional[ShotEvent],
    overlays: OverlayOptions,
) -> np.ndarray:
    """
    Render longitudinal Side-View Elevation POV (Y in [-15, +15] m, Z in [0, 5.2] m)
    showing net height, parabolic arc Z(t), peak height, net clearance, and speed km/h.
    """
    panel = np.full((height, width, 3), (22, 14, 10), dtype=np.uint8)
    header_h = max(30, min(int(height * 0.09), int(width * 0.115), 48))

    pad_l = 36
    pad_r = 18
    pad_b = 28
    pad_t = header_h + 14

    plot_w = max(50, width - pad_l - pad_r)
    plot_h = max(50, height - pad_t - pad_b)

    y_min, y_max = -15.0, 15.0
    z_min, z_max = 0.0, 5.2

    def wz2p(wy: float, wz: float) -> tuple[int, int]:
        cwy = max(y_min, min(y_max, wy))
        cwz = max(z_min, min(z_max, wz))
        px = int(round(pad_l + ((cwy - y_min) / (y_max - y_min)) * plot_w))
        py = int(round(pad_t + plot_h - ((cwz - z_min) / (z_max - z_min)) * plot_h))
        return px, py

    # Height reference gridlines (1m, 2m, 3m, 4m)
    for zm in (1, 2, 3, 4):
        p0 = wz2p(y_min, float(zm))
        p1 = wz2p(y_max, float(zm))
        cv2.line(panel, p0, p1, (42, 34, 28), 1)

    # Ground surface & court zone highlight
    g0 = wz2p(-HALF_LENGTH_M, 0.0)
    g1 = wz2p(HALF_LENGTH_M, 0.0)
    cv2.line(panel, wz2p(y_min, 0.0), wz2p(y_max, 0.0), (80, 95, 70), 2)
    cv2.line(panel, g0, g1, (220, 130, 55), 5)

    # Ticks for baselines and service lines
    for mark_y in (-HALF_LENGTH_M, -SERVICE_LINE_DIST_M, 0.0, SERVICE_LINE_DIST_M, HALF_LENGTH_M):
        mp = wz2p(mark_y, 0.0)
        cv2.line(panel, (mp[0], mp[1] - 5), (mp[0], mp[1] + 5), (230, 230, 230), 2)

    # Center Net (0.914m)
    net_b = wz2p(0.0, 0.0)
    net_t = wz2p(0.0, NET_HEIGHT_CENTER_M)
    cv2.line(panel, net_b, net_t, (240, 240, 240), 3)
    cv2.circle(panel, net_t, 4, (255, 255, 255), -1)

    # Historical & active bounce markers on ground: clean solid filled dots only ("titik saja", zero rings/halos)
    if overlays.show_bounce_markers:
        for s in analysis.shots:
            if s.bounce_frame is not None and s.bounce_pos_m is not None and s.bounce_frame <= frame_idx:
                if active_shot is not None and s.id == active_shot.id:
                    continue
                bp_px = wz2p(s.bounce_pos_m[1], 0.0)
                bcol = (80, 225, 115) if s.in_bounds is not False else (75, 75, 240)
                cv2.circle(panel, bp_px, 2, bcol, -1, cv2.LINE_AA)
        if (
            active_shot is not None
            and active_shot.bounce_frame is not None
            and active_shot.bounce_pos_m is not None
            and active_shot.bounce_frame <= frame_idx
        ):
            bp_px = wz2p(active_shot.bounce_pos_m[1], 0.0)
            bcol = (80, 225, 115) if active_shot.in_bounds is not False else (75, 75, 240)
            cv2.circle(panel, bp_px, 3, bcol, -1, cv2.LINE_AA)

    # Rally-bounded flowing multi-shot elevation ribbon (breaks cleanly across rally boundaries & >10f gaps)
    peak_pt: Optional[tuple[float, float]] = None
    use_yellow = getattr(overlays, "trail_color_mode", "yellow") == "yellow"
    col = (44, 242, 214) if use_yellow else SHOT_COLORS_BGR.get(
        active_shot.shot_type if active_shot else "unknown", (100, 242, 190)
    )
    if active_shot is not None and active_shot.trajectory_3d:
        traj = [p for p in active_shot.trajectory_3d if p.frame_idx <= frame_idx]
        if len(traj) >= 2:
            prev_layer = panel.copy()
            for i in range(1, len(traj)):
                p0 = wz2p(traj[i - 1].y_m, traj[i - 1].z_m)
                p1 = wz2p(traj[i].y_m, traj[i].z_m)
                cv2.line(prev_layer, p0, p1, col, 1, cv2.LINE_AA)
            panel = cv2.addWeighted(prev_layer, 0.10, panel, 0.90, 0)

        traveled = [p for p in traj if p.frame_idx <= frame_idx]
        if traveled:
            peak_bp = max(traveled, key=lambda p: p.z_m)
            peak_pt = (peak_bp.y_m, peak_bp.z_m)

    active_ribbon = extract_active_rally_ribbon(analysis, frame_idx, window_frames=10, max_gap_frames=5)
    if len(active_ribbon) >= 2:
        kink_frames = {s.hit_frame for s in analysis.shots} | {
            s.bounce_frame for s in analysis.shots if s.bounce_frame is not None
        }
        kink_mask = [p.frame_idx in kink_frames for p in active_ribbon]
        raw_2d = [(float(wz2p(p.y_m, p.z_m)[0]), float(wz2p(p.y_m, p.z_m)[1])) for p in active_ribbon]
        smooth_2d = _catmull_rom_subdivide(raw_2d, steps=5, kink_mask=kink_mask)
        if len(smooth_2d) >= 2:
            rib_mask = np.zeros((height, width), dtype=np.uint8)
            n_sm = len(smooth_2d)
            for i in range(1, n_sm):
                p0 = (int(round(smooth_2d[i - 1][0])), int(round(smooth_2d[i - 1][1])))
                p1 = (int(round(smooth_2d[i][0])), int(round(smooth_2d[i][1])))
                u_prog = i / float(n_sm - 1)
                rib_a = int(round(255.0 * (0.04 + 0.92 * (u_prog ** 1.6))))
                rib_w = 1
                cv2.line(rib_mask, p0, p1, rib_a, rib_w, cv2.LINE_AA)
            a_f = (rib_mask.astype(np.float32) / 255.0)[..., None]
            col_f = np.array([float(col[0]), float(col[1]), float(col[2])], dtype=np.float32)
            panel = np.clip(panel.astype(np.float32) * (1.0 - a_f) + col_f * a_f, 0.0, 255.0).astype(np.uint8)

    curr_ball = active_ribbon[-1] if (active_ribbon and active_ribbon[-1].frame_idx == frame_idx) else None
    if curr_ball is not None:
        bpx = wz2p(curr_ball.y_m, curr_ball.z_m)
        gpx = wz2p(curr_ball.y_m, 0.0)
        cv2.line(panel, bpx, gpx, (120, 130, 140), 1, cv2.LINE_AA)
        cv2.circle(panel, bpx, 3, (72, 255, 228) if use_yellow else (255, 255, 255), -1, cv2.LINE_AA)

    # Responsive Pillow typography overlays (aligned height with Top View + zero overlap/clip!)
    pil_img = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([(0, 0), (width, header_h)], fill=(11, 18, 32))
    draw.line([(0, header_h), (width, header_h)], fill=(30, 41, 59), width=1)

    hdr_font_px = max(10, min(int(header_h * 0.36), int(width * 0.036), 16))
    sub_font_px = max(9, min(int(header_h * 0.31), int(width * 0.030), 14))
    f_hdr = get_font(hdr_font_px, bold=True)
    f_sub = get_font(sub_font_px, bold=False)
    f_tiny = get_font(max(9, min(12, int(width * 0.025))), bold=False)

    title_txt = "SIDE VIEW"
    tb = draw.textbbox((0, 0), title_txt, font=f_hdr)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_hdr = max(10, int(width * 0.025))
    draw.text((pad_hdr, (header_h - th) // 2 - tb[1]), title_txt, font=f_hdr, fill=(56, 189, 248))

    if curr_ball is not None:
        info = f"Z:{curr_ball.z_m:.1f}m • {curr_ball.speed_kmh:.0f}km/h"
        ib = draw.textbbox((0, 0), info, font=f_sub)
        iw, ih = ib[2] - ib[0], ib[3] - ib[1]
        ix_txt = width - pad_hdr - iw
        if ix_txt < pad_hdr + tw + 10:
            info = f"Z:{curr_ball.z_m:.1f}m"
            ib = draw.textbbox((0, 0), info, font=f_sub)
            iw, ih = ib[2] - ib[0], ib[3] - ib[1]
            ix_txt = width - pad_hdr - iw
        if ix_txt >= pad_hdr + tw + 8:
            draw.text((ix_txt, (header_h - ih) // 2 - ib[1]), info, font=f_sub, fill=(190, 242, 100))

    # Height axis labels
    for zm in (1, 2, 3, 4):
        _, py = wz2p(y_min, float(zm))
        draw.text((6, py - 6), f"{zm}m", font=f_tiny, fill=(148, 163, 184))

    # Ground axis labels
    g_near = wz2p(-HALF_LENGTH_M, 0.0)
    g_far = wz2p(HALF_LENGTH_M, 0.0)
    g_net = wz2p(0.0, 0.0)
    draw.text((max(pad_l, g_near[0] - 14), g_near[1] + 8), "NEAR", font=f_tiny, fill=(148, 163, 184))
    draw.text((g_net[0] - 9, g_net[1] + 8), "NET", font=f_tiny, fill=(226, 232, 240))
    draw.text((min(width - 28, g_far[0] - 10), g_far[1] + 8), "FAR", font=f_tiny, fill=(148, 163, 184))

    peak_rect: Optional[tuple[int, int, int, int]] = None
    if peak_pt is not None and active_shot is not None:
        pk_txt = f"Peak {active_shot.peak_height_m:.2f}m"
        pb = draw.textbbox((0, 0), pk_txt, font=f_tiny)
        pw, ph = int(pb[2] - pb[0]), int(pb[3] - pb[1])
        pkx, pky = wz2p(peak_pt[0], peak_pt[1])
        px_l = max(pad_l + 2, min(width - pw - 6, pkx - pw // 2))
        py_t = max(header_h + 6, pky - ph - 8)
        draw.text((px_l - int(pb[0]), py_t - int(pb[1])), pk_txt, font=f_tiny, fill=(248, 250, 252))
        peak_rect = (px_l, py_t, px_l + pw, py_t + ph)

    if active_shot is not None and active_shot.net_clearance_m is not None and overlays.show_net_clearance:
        nc_txt = f"Net {active_shot.net_clearance_m:+.2f}m"
        nb = draw.textbbox((0, 0), nc_txt, font=f_tiny)
        nw, nh = int(nb[2] - nb[0]), int(nb[3] - nb[1])
        nx, ny = wz2p(0.0, NET_HEIGHT_CENTER_M + max(0.0, active_shot.net_clearance_m))
        nc_x = min(width - nw - 6, nx + 8)
        nc_y = max(header_h + 6, ny - nh // 2)
        # Avoid overlapping with Peak label when peak sits directly above the net
        if peak_rect is not None:
            px0, py0, px1, py1 = peak_rect
            if not (nc_x + nw + 4 < px0 or nc_x > px1 + 4 or nc_y + nh + 4 < py0 or nc_y > py1 + 4):
                nc_y = min(g_net[1] - nh - 8, py1 + 6)
        draw.text((nc_x - int(nb[0]), nc_y - int(nb[1])), nc_txt, font=f_tiny, fill=(190, 242, 100))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
