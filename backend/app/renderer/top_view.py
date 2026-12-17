from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.config import (
    HALF_DOUBLES_WIDTH_M,
    HALF_LENGTH_M,
    HALF_SINGLES_WIDTH_M,
    SERVICE_LINE_DIST_M,
)
from app.renderer.hud_overlay import (
    SHOT_COLORS_BGR,
    _catmull_rom_subdivide,
    extract_active_rally_ribbon,
    get_font,
)
from app.schemas.models import OverlayOptions, ProjectAnalysis, ShotEvent


def render_top_view_panel(
    width: int,
    height: int,
    analysis: ProjectAnalysis,
    frame_idx: int,
    active_shot: Optional[ShotEvent],
    overlays: OverlayOptions,
    landscape: bool = False,
) -> np.ndarray:
    """
    Render overhead 2D Top-View Court POV tracking ball trajectory,
    historical & active bounces, and player positions.
    When `landscape=True` (used in 9:16 Social Reel), rotates the court 90° horizontally
    (NEAR left -> NET center -> FAR right) so it fills the full width smoothly aligned
    with the Landscape Side View directly beneath it.
    """
    panel = np.full((height, width, 3), (20, 12, 8), dtype=np.uint8)
    header_h = max(28, min(int(height * 0.11 if landscape else height * 0.09), int(width * 0.115), 44))

    avail_w = width - 28
    avail_h = height - header_h - 18
    if landscape:
        # Landscape court: Y runs horizontally (-15m NEAR left -> +15m FAR right), X vertically
        world_w = 30.2
        world_h = 15.2
    else:
        world_w = 15.4
        world_h = 30.6
    scale = min(avail_w / world_w, avail_h / world_h)
    cx = width * 0.5
    cy = header_h + avail_h * 0.5 + 4

    def w2p(wx: float, wy: float) -> tuple[int, int]:
        cwx = max(-7.4, min(7.4, wx))
        cwy = max(-14.8, min(14.8, wy))
        if landscape:
            px = int(round(cx + cwy * scale))
            py = int(round(cy + cwx * scale))
        else:
            px = int(round(cx + cwx * scale))
            py = int(round(cy - cwy * scale))
        return px, py

    def rect_pts(p1: tuple[int, int], p2: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (min(p1[0], p2[0]), min(p1[1], p2[1])), (max(p1[0], p2[0]), max(p1[1], p2[1]))

    # Court outer green apron
    ap_tl, ap_br = rect_pts(w2p(-7.2, 14.5), w2p(7.2, -14.5))
    cv2.rectangle(panel, ap_tl, ap_br, (52, 84, 38), -1)

    # Inner US Open Blue court
    c_tl, c_br = rect_pts(w2p(-HALF_DOUBLES_WIDTH_M, HALF_LENGTH_M), w2p(HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M))
    cv2.rectangle(panel, c_tl, c_br, (168, 86, 32), -1)

    # White ITF lines
    lw = 2
    white = (242, 244, 248)
    cv2.rectangle(panel, c_tl, c_br, white, lw)
    # Singles sidelines
    cv2.line(panel, w2p(-HALF_SINGLES_WIDTH_M, HALF_LENGTH_M), w2p(-HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M), white, lw)
    cv2.line(panel, w2p(HALF_SINGLES_WIDTH_M, HALF_LENGTH_M), w2p(HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M), white, lw)
    # Service lines
    cv2.line(panel, w2p(-HALF_SINGLES_WIDTH_M, SERVICE_LINE_DIST_M), w2p(HALF_SINGLES_WIDTH_M, SERVICE_LINE_DIST_M), white, lw)
    cv2.line(panel, w2p(-HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M), w2p(HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M), white, lw)
    # Center service line
    cv2.line(panel, w2p(0.0, SERVICE_LINE_DIST_M), w2p(0.0, -SERVICE_LINE_DIST_M), white, lw)
    # Center marks
    cv2.line(panel, w2p(0.0, HALF_LENGTH_M), w2p(0.0, HALF_LENGTH_M - 0.3), white, lw)
    cv2.line(panel, w2p(0.0, -HALF_LENGTH_M), w2p(0.0, -HALF_LENGTH_M + 0.3), white, lw)

    # Net line
    cv2.line(panel, w2p(-HALF_DOUBLES_WIDTH_M - 0.7, 0.0), w2p(HALF_DOUBLES_WIDTH_M + 0.7, 0.0), (220, 235, 245), 3)

    # Smooth player markers + subtle recent movement wake
    for side in ("near", "far"):
        col = (248, 189, 56) if side == "near" else (133, 113, 251)
        side_recent = [
            pt for pt in analysis.player_tracks
            if pt.side == side and (frame_idx - 16) <= pt.frame_idx <= frame_idx
        ]
        if len(side_recent) >= 2:
            wake = panel.copy()
            for i in range(1, len(side_recent)):
                cv2.line(
                    wake,
                    w2p(side_recent[i - 1].foot_x_m, side_recent[i - 1].foot_y_m),
                    w2p(side_recent[i].foot_x_m, side_recent[i].foot_y_m),
                    col,
                    max(1, int(round(1.0 + 2.2 * (i / float(len(side_recent)))))),
                    cv2.LINE_AA,
                )
            panel = cv2.addWeighted(wake, 0.38, panel, 0.62, 0)
        if side_recent:
            cur_pt = side_recent[-1]
            ppx, ppy = w2p(cur_pt.foot_x_m, cur_pt.foot_y_m)
            cv2.circle(panel, (ppx, ppy), 7, col, -1, cv2.LINE_AA)
            cv2.circle(panel, (ppx, ppy), 7, (255, 255, 255), 1, cv2.LINE_AA)

    # Historical & active bounce markers: clean solid filled dots only ("titik saja", zero outer rings/halos)
    if overlays.show_bounce_markers:
        for s in analysis.shots:
            if s.bounce_frame is not None and s.bounce_pos_m is not None and s.bounce_frame <= frame_idx:
                if active_shot is not None and s.id == active_shot.id:
                    continue
                bx, by = w2p(s.bounce_pos_m[0], s.bounce_pos_m[1])
                col = (80, 225, 115) if s.in_bounds is not False else (75, 75, 240)
                cv2.circle(panel, (bx, by), 3, col, -1, cv2.LINE_AA)
        if (
            active_shot is not None
            and active_shot.bounce_frame is not None
            and active_shot.bounce_pos_m is not None
            and active_shot.bounce_frame <= frame_idx
        ):
            bx, by = w2p(active_shot.bounce_pos_m[0], active_shot.bounce_pos_m[1])
            col = (80, 225, 115) if active_shot.in_bounds is not False else (75, 75, 240)
            cv2.circle(panel, (bx, by), 4, col, -1, cv2.LINE_AA)

    # Rally-bounded flowing multi-shot ribbon (breaks cleanly across rally boundaries & >10f gaps)
    use_yellow = getattr(overlays, "trail_color_mode", "yellow") == "yellow"
    col = (44, 242, 214) if use_yellow else SHOT_COLORS_BGR.get(
        active_shot.shot_type if active_shot else "unknown", (100, 242, 190)
    )
    if active_shot is not None and len(active_shot.trajectory_3d) >= 2:
        prev_layer = panel.copy()
        for i in range(1, len(active_shot.trajectory_3d)):
            cv2.line(
                prev_layer,
                w2p(active_shot.trajectory_3d[i - 1].x_m, active_shot.trajectory_3d[i - 1].y_m),
                w2p(active_shot.trajectory_3d[i].x_m, active_shot.trajectory_3d[i].y_m),
                col,
                1,
                cv2.LINE_AA,
            )
        panel = cv2.addWeighted(prev_layer, 0.22, panel, 0.78, 0)

    active_ribbon = extract_active_rally_ribbon(analysis, frame_idx, window_frames=32, max_gap_frames=10)
    if len(active_ribbon) >= 2:
        kink_frames = {s.hit_frame for s in analysis.shots} | {
            s.bounce_frame for s in analysis.shots if s.bounce_frame is not None
        }
        kink_mask = [p.frame_idx in kink_frames for p in active_ribbon]
        raw_2d = [(float(w2p(p.x_m, p.y_m)[0]), float(w2p(p.x_m, p.y_m)[1])) for p in active_ribbon]
        smooth_2d = _catmull_rom_subdivide(raw_2d, steps=5, kink_mask=kink_mask)
        if len(smooth_2d) >= 2:
            rib_mask = np.zeros((height, width), dtype=np.uint8)
            n_sm = len(smooth_2d)
            for i in range(1, n_sm):
                p0 = (int(round(smooth_2d[i - 1][0])), int(round(smooth_2d[i - 1][1])))
                p1 = (int(round(smooth_2d[i][0])), int(round(smooth_2d[i][1])))
                u_prog = i / float(n_sm - 1)
                rib_a = int(round(255.0 * (0.10 + 0.88 * (u_prog ** 1.3))))
                rib_w = 1 if u_prog < 0.55 else 2
                cv2.line(rib_mask, p0, p1, rib_a, rib_w, cv2.LINE_AA)
            a_f = (rib_mask.astype(np.float32) / 255.0)[..., None]
            col_f = np.array([float(col[0]), float(col[1]), float(col[2])], dtype=np.float32)
            panel = np.clip(panel.astype(np.float32) * (1.0 - a_f) + col_f * a_f, 0.0, 255.0).astype(np.uint8)

    curr_ball = active_ribbon[-1] if (active_ribbon and active_ribbon[-1].frame_idx == frame_idx) else None
    if curr_ball is not None:
        bx, by = w2p(curr_ball.x_m, curr_ball.y_m)
        cv2.circle(panel, (bx, by), 3, (72, 255, 228) if use_yellow else (255, 255, 255), -1, cv2.LINE_AA)

    # Responsive header overlay using Pillow (measured right-aligned coords -> zero overlap/clip!)
    pil_img = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([(0, 0), (width, header_h)], fill=(11, 18, 32))
    draw.line([(0, header_h), (width, header_h)], fill=(30, 41, 59), width=1)
    hdr_font_px = max(10, min(int(header_h * 0.36), int(width * 0.036), 16))
    sub_font_px = max(9, min(int(header_h * 0.31), int(width * 0.030), 14))
    f_hdr = get_font(hdr_font_px, bold=True)
    f_sub = get_font(sub_font_px, bold=False)

    title_txt = "TOP VIEW"
    tb = draw.textbbox((0, 0), title_txt, font=f_hdr)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_l = max(10, int(width * 0.025))
    draw.text((pad_l, (header_h - th) // 2 - tb[1]), title_txt, font=f_hdr, fill=(190, 242, 100))

    if curr_ball is not None:
        coord_txt = f"X:{curr_ball.x_m:+.1f}m Y:{curr_ball.y_m:+.1f}m"
        cb = draw.textbbox((0, 0), coord_txt, font=f_sub)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        cx_txt = width - pad_l - cw
        if cx_txt >= pad_l + tw + 10:
            draw.text((cx_txt, (header_h - ch) // 2 - cb[1]), coord_txt, font=f_sub, fill=(148, 163, 184))

    if landscape:
        f_lbl = get_font(max(9, min(12, int(width * 0.016))), bold=True)
        lbl_y = max(header_h + 6, ap_tl[1] + 4)
        for lbl_txt, lx_raw in [("NEAR", ap_tl[0] + 6), ("FAR", ap_br[0] - 28)]:
            lb = draw.textbbox((0, 0), lbl_txt, font=f_lbl)
            lw_t = int(lb[2] - lb[0])
            lx = ap_tl[0] + 6 if lbl_txt == "NEAR" else (ap_br[0] - lw_t - 6)
            draw.text((lx - int(lb[0]), lbl_y - int(lb[1])), lbl_txt, font=f_lbl, fill=(195, 220, 195))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
