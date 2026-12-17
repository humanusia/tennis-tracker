from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from app.config import get_ffmpeg_path
from app.renderer.hud_overlay import (
    draw_ar_court_and_ball,
    find_active_shot,
    find_ball_at_frame,
    render_telemetry_banner,
)
from app.renderer.side_view import render_side_view_panel
from app.renderer.top_view import render_top_view_panel
from app.renderer.winner_3d import (
    _build_halftone_pattern,
    _smoothstep,
    draw_seamless_winner_callout,
    render_seamless_winner_frame,
    render_winner_replay_frames,
)
from app.schemas.models import ExportConfig, Handedness, ProjectAnalysis, ShotEvent


def _resize_contain(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), (12, 16, 26), dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _resize_cover(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max(target_w / float(w), target_h / float(h))
    nw = max(target_w, int(round(w * scale)))
    nh = max(target_h, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ox = (nw - target_w) // 2
    oy = (nh - target_h) // 2
    return resized[oy : oy + target_h, ox : ox + target_w].copy()


def _resolve_output_dimensions(config: ExportConfig) -> tuple[int, int]:
    if config.layout == "vertical_reel":
        return (1080, 1920) if config.resolution == "1080p" else (720, 1280)
    return (1920, 1080) if config.resolution == "1080p" else (1280, 720)


def compose_multipov_frame(
    src_frame_bgr: np.ndarray,
    frame_idx: int,
    timestamp_s: float,
    analysis: ProjectAnalysis,
    config: ExportConfig,
    main_ar_override: Optional[np.ndarray] = None,
    seamless_callout_ctx: Optional[dict] = None,
) -> np.ndarray:
    """Compose a single Multi-POV frame according to the selected layout and overlay settings."""
    W, H = _resolve_output_dimensions(config)
    ov = config.overlays
    active_shot = find_active_shot(analysis.shots, frame_idx)
    curr_ball = find_ball_at_frame(analysis.ball_track, frame_idx)
    total_shots_so_far = sum(1 for s in analysis.shots if s.hit_frame <= frame_idx)

    main_ar = (
        main_ar_override
        if main_ar_override is not None
        else draw_ar_court_and_ball(src_frame_bgr, analysis, frame_idx, active_shot, ov)
    )
    canvas = np.full((H, W, 3), (10, 15, 26), dtype=np.uint8)

    hud_h = max(72, int(H * 0.115)) if ov.show_scoreboard else 0

    if config.layout == "broadcast_3panel":
        content_h = H - hud_h
        left_w = int(W * 0.64)
        right_w = W - left_w
        panel = _resize_contain(main_ar, left_w, content_h)
        if seamless_callout_ctx is not None:
            sc = min(left_w / float(max(1, main_ar.shape[1])), content_h / float(max(1, main_ar.shape[0])))
            nh = int(round(main_ar.shape[0] * sc))
            oy = (content_h - nh) // 2
            panel = draw_seamless_winner_callout(
                panel,
                top_y_px=oy + max(12, int(nh * 0.048)),
                ref_height=nh,
                **seamless_callout_ctx,
            )
        canvas[0:content_h, 0:left_w] = panel

        top_h = int(content_h * 0.56) if ov.show_side_view else content_h
        if ov.show_top_view:
            canvas[0:top_h, left_w:W] = render_top_view_panel(
                right_w, top_h, analysis, frame_idx, active_shot, ov
            )
        if ov.show_side_view:
            sv_y0 = top_h if ov.show_top_view else 0
            sv_h = content_h - sv_y0
            canvas[sv_y0:content_h, left_w:W] = render_side_view_panel(
                right_w, sv_h, analysis, frame_idx, active_shot, ov
            )
        if ov.show_scoreboard:
            canvas[content_h:H, 0:W] = render_telemetry_banner(
                W, hud_h, active_shot, curr_ball, ov, timestamp_s, total_shots_so_far
            )

    elif config.layout == "split_analytical":
        content_h = H - hud_h
        left_w = int(W * 0.56)
        right_w = W - left_w
        panel = _resize_contain(main_ar, left_w, content_h)
        if seamless_callout_ctx is not None:
            sc = min(left_w / float(max(1, main_ar.shape[1])), content_h / float(max(1, main_ar.shape[0])))
            nh = int(round(main_ar.shape[0] * sc))
            oy = (content_h - nh) // 2
            panel = draw_seamless_winner_callout(
                panel,
                top_y_px=oy + max(12, int(nh * 0.048)),
                ref_height=nh,
                **seamless_callout_ctx,
            )
        canvas[0:content_h, 0:left_w] = panel
        half_h = content_h // 2
        if ov.show_top_view:
            canvas[0:half_h, left_w:W] = render_top_view_panel(
                right_w, half_h, analysis, frame_idx, active_shot, ov
            )
        if ov.show_side_view:
            canvas[half_h:content_h, left_w:W] = render_side_view_panel(
                right_w, content_h - half_h, analysis, frame_idx, active_shot, ov
            )
        if ov.show_scoreboard:
            canvas[content_h:H, 0:W] = render_telemetry_banner(
                W, hud_h, active_shot, curr_ball, ov, timestamp_s, total_shots_so_far
            )

    elif config.layout == "pip_overlay":
        canvas[0:H, 0:W] = _resize_contain(main_ar, W, H)
        margin = 16
        tw = int(W * 0.24) if ov.show_top_view else 0
        bh = max(68, int(H * 0.10)) if ov.show_scoreboard else 0
        if ov.show_top_view:
            th = int(H * 0.44)
            tv = render_top_view_panel(tw, th, analysis, frame_idx, active_shot, ov)
            x0, y0 = W - tw - margin, margin
            canvas[y0 : y0 + th, x0 : x0 + tw] = cv2.addWeighted(
                tv, 0.90, canvas[y0 : y0 + th, x0 : x0 + tw], 0.10, 0
            )
            cv2.rectangle(canvas, (x0, y0), (x0 + tw, y0 + th), (95, 70, 56), 2)
        if ov.show_side_view:
            sw, sh = int(W * 0.36), int(H * 0.28)
            sv = render_side_view_panel(sw, sh, analysis, frame_idx, active_shot, ov)
            x0, y0 = margin, H - sh - margin
            canvas[y0 : y0 + sh, x0 : x0 + sw] = cv2.addWeighted(
                sv, 0.90, canvas[y0 : y0 + sh, x0 : x0 + sw], 0.10, 0
            )
            cv2.rectangle(canvas, (x0, y0), (x0 + sw, y0 + sh), (95, 70, 56), 2)
        if ov.show_scoreboard:
            bw = int(W * 0.52)
            banner = render_telemetry_banner(
                bw, bh, active_shot, curr_ball, ov, timestamp_s, total_shots_so_far
            )
            canvas[margin : margin + bh, margin : margin + bw] = banner
            cv2.rectangle(canvas, (margin, margin), (margin + bw, margin + bh), (95, 70, 56), 2)
        if seamless_callout_ctx is not None:
            top_y = (margin + bh + 14) if ov.show_scoreboard else max(20, int(H * 0.05))
            x_right = (W - tw - margin - 8) if ov.show_top_view else W
            canvas = draw_seamless_winner_callout(
                canvas,
                top_y_px=top_y,
                x_bounds=(0, max(240, x_right)),
                **seamless_callout_ctx,
            )

    elif config.layout == "dual_tactical":
        content_h = H - hud_h
        left_w = int(W * 0.46)
        right_w = W - left_w
        canvas[0:content_h, 0:left_w] = render_top_view_panel(
            left_w, content_h, analysis, frame_idx, active_shot, ov
        )
        canvas[0:content_h, left_w:W] = render_side_view_panel(
            right_w, content_h, analysis, frame_idx, active_shot, ov
        )
        if ov.show_scoreboard:
            canvas[content_h:H, 0:W] = render_telemetry_banner(
                W, hud_h, active_shot, curr_ball, ov, timestamp_s, total_shots_so_far
            )

    else:  # vertical_reel (9:16) — Full-Width Stacked Landscape Top View + Landscape Side View!
        top_video_h = int(H * 0.48)
        mid_hud_h = max(76, min(122, int(H * 0.076))) if ov.show_scoreboard else 0
        bot_pov_h = H - top_video_h - mid_hud_h

        panel = _resize_cover(main_ar, W, top_video_h)
        if seamless_callout_ctx is not None:
            panel = draw_seamless_winner_callout(
                panel,
                top_y_px=max(18, int(top_video_h * 0.048)),
                **seamless_callout_ctx,
            )
        canvas[0:top_video_h, 0:W] = panel
        if ov.show_scoreboard:
            canvas[top_video_h : top_video_h + mid_hud_h, 0:W] = render_telemetry_banner(
                W, mid_hud_h, active_shot, curr_ball, ov, timestamp_s, total_shots_so_far
            )
        pov_y0 = top_video_h + mid_hud_h
        if ov.show_top_view and ov.show_side_view:
            top_pov_h = int(bot_pov_h * 0.54)
            side_pov_h = bot_pov_h - top_pov_h
            canvas[pov_y0 : pov_y0 + top_pov_h, 0:W] = render_top_view_panel(
                W, top_pov_h, analysis, frame_idx, active_shot, ov, landscape=True
            )
            canvas[pov_y0 + top_pov_h : H, 0:W] = render_side_view_panel(
                W, side_pov_h, analysis, frame_idx, active_shot, ov
            )
            # Clean horizontal separator between Landscape Top View and Landscape Side View (BGR slate)
            cv2.line(canvas, (0, pov_y0 + top_pov_h), (W, pov_y0 + top_pov_h), (68, 50, 36), 2)
        elif ov.show_top_view:
            canvas[pov_y0:H, 0:W] = render_top_view_panel(
                W, bot_pov_h, analysis, frame_idx, active_shot, ov, landscape=True
            )
        elif ov.show_side_view:
            canvas[pov_y0:H, 0:W] = render_side_view_panel(
                W, bot_pov_h, analysis, frame_idx, active_shot, ov
            )

    return canvas


def _select_frame_indices(
    total_frames: int,
    fps: float,
    analysis: ProjectAnalysis,
    config: ExportConfig,
) -> list[int]:
    duration_s = total_frames / fps if fps > 0 else 0.0
    t_start = max(0.0, config.start_time_s) if config.start_time_s is not None else 0.0
    t_end = min(duration_s, config.end_time_s) if config.end_time_s is not None else duration_s
    if t_end <= t_start:
        t_start, t_end = 0.0, duration_s

    intervals: list[tuple[float, float]] = []
    if config.auto_trim_rallies and analysis.rallies:
        for r in analysis.rallies:
            rs = max(t_start, r.start_time_s)
            re = min(t_end, r.end_time_s)
            if re > rs:
                intervals.append((rs, re))
    if not intervals:
        intervals = [(t_start, t_end)]

    selected: list[int] = []
    for s_t, e_t in intervals:
        f0 = max(0, int(math.floor(s_t * fps)))
        f1 = min(total_frames - 1, int(math.ceil(e_t * fps)))
        selected.extend(range(f0, f1 + 1))

    # Deduplicate preserving order
    seen: set[int] = set()
    ordered: list[int] = []
    for f in selected:
        if f not in seen:
            seen.add(f)
            ordered.append(f)

    if not ordered:
        ordered = list(range(total_frames))

    # Apply playback speed resampling
    speed = float(config.playback_speed)
    if abs(speed - 1.0) > 1e-3:
        n_out = max(1, int(round(len(ordered) / speed)))
        resampled = [
            ordered[min(len(ordered) - 1, int(round(i * speed)))] for i in range(n_out)
        ]
        return resampled

    return ordered


def _probe_source_audio_duration(source_video_path: str | Path, ffmpeg_exe: str) -> Optional[float]:
    """Return source container duration (seconds) if the video has an audio stream, else None."""
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(source_video_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=15,
        )
        info = res.stderr or ""
        if "Audio:" not in info:
            return None
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
        if m:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
            dur = hh * 3600.0 + mm * 60.0 + ss
            if dur > 0.05:
                return dur
        return 0.0
    except Exception:  # noqa: BLE001
        return None


def _format_atempo_filters(tempo: float) -> str:
    """Build chained FFmpeg `atempo` stages (each within [0.5, 2.0]) matching `tempo`."""
    t = max(0.15, min(6.0, float(tempo)))
    if abs(t - 1.0) <= 1e-3:
        return ""
    if t < 0.5:
        n_stages = max(2, int(math.ceil(math.log(t) / math.log(0.5))))
        stage = t ** (1.0 / n_stages)
        return ",".join(f"atempo={stage:.5f}" for _ in range(n_stages))
    if t > 2.0:
        n_stages = max(2, int(math.ceil(math.log(t) / math.log(2.0))))
        stage = t ** (1.0 / n_stages)
        return ",".join(f"atempo={stage:.5f}" for _ in range(n_stages))
    return f"atempo={t:.5f}"


def _mux_synced_source_audio(
    ffmpeg_exe: str,
    video_tmp_path: Path,
    source_video_path: Path,
    out_path: Path,
    audio_timeline: list[tuple[str, int, int, int]],
    fps: float,
    src_audio_dur: float,
) -> bool:
    """
    Time-align original audio from `source_video_path` to match every emitted video segment
    (custom trim, auto-trim rallies, playback speed, Seamless FX hit-stop, and Winner Replay slow-mo)
    and mux with `-c:v copy` (zero video quality loss, <0.2s overhead).
    """
    if not audio_timeline or fps <= 0:
        return False

    chains: list[str] = []
    n_segs = len(audio_timeline)
    for idx, (kind, f0, f1, n_out) in enumerate(audio_timeline):
        if n_out <= 0:
            continue
        target_dur = max(0.02, n_out / fps)
        t0 = max(0.0, f0 / fps)
        t1 = max(t0 + 0.04, (f1 + 1) / fps)
        if src_audio_dur > 0.08:
            t0 = min(max(0.0, src_audio_dur - 0.04), t0)
            t1 = max(t0 + 0.04, min(src_audio_dur, t1))

        src_span = max(0.04, t1 - t0)
        atempo_str = _format_atempo_filters(src_span / target_dur)
        vol_str = ",volume=0.72" if kind == "hitstop" else ""
        fade_d = min(0.008, target_dur * 0.25)
        out_lbl = "aout" if n_segs == 1 else f"a{len(chains)}"

        chain = f"[1:a]atrim=start={t0:.5f}:end={t1:.5f},asetpts=PTS-STARTPTS"
        if atempo_str:
            chain += f",{atempo_str}"
        chain += (
            f"{vol_str},apad=whole_dur={target_dur:.5f},atrim=0:{target_dur:.5f},"
            f"asetpts=PTS-STARTPTS,afade=t=in:st=0:d={fade_d:.5f},"
            f"afade=t=out:st={max(0.0, target_dur - fade_d):.5f}:d={fade_d:.5f}[{out_lbl}]"
        )
        chains.append(chain)

    if not chains:
        return False

    if len(chains) > 1:
        inputs = "".join(f"[a{i}]" for i in range(len(chains)))
        filter_graph = ";".join(chains) + f";{inputs}concat=n={len(chains)}:v=0:a=1[aout]"
    else:
        filter_graph = chains[0]

    filter_file: Optional[Path] = None
    try:
        mux_cmd = [
            ffmpeg_exe,
            "-y",
            "-i", str(video_tmp_path),
            "-i", str(source_video_path),
        ]
        if len(filter_graph) > 10000:
            filter_file = out_path.with_name(out_path.stem + "._afilter.txt")
            filter_file.write_text(filter_graph, encoding="utf-8")
            mux_cmd.extend(["-/filter_complex", str(filter_file)])
        else:
            mux_cmd.extend(["-filter_complex", filter_graph])

        mux_cmd.extend(
            [
                "-map", "0:v:0",
                "-map", "[aout]",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", "44100",
                "-ac", "2",
                "-movflags", "+faststart",
                str(out_path),
            ]
        )
        res = subprocess.run(mux_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        return res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
    except Exception:  # noqa: BLE001
        return False
    finally:
        if filter_file is not None:
            filter_file.unlink(missing_ok=True)


def export_multipov_video(
    source_video_path: str | Path,
    output_mp4_path: str | Path,
    analysis: ProjectAnalysis,
    config: ExportConfig,
    on_progress: Optional[Callable[[int], None]] = None,
    near_handedness: Handedness = "right",
    far_handedness: Handedness = "right",
) -> Path:
    """Render synchronized Multi-POV video (plus optional 3D Winner Mannequin replays) and encode H.264 MP4."""
    cap = cv2.VideoCapture(str(source_video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open source video: {source_video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0

    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_src_frames <= 0:
        # Fallback count if container header omits frame count
        cnt = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            cnt += 1
        total_src_frames = cnt
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if total_src_frames <= 0:
        cap.release()
        raise ValueError("Source video contains no frames.")

    frame_sequence = _select_frame_indices(total_src_frames, fps, analysis, config)
    W, H = _resolve_output_dimensions(config)
    out_path = Path(output_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Identify winner shots inside selected frame_sequence & configure chosen Winner Presentation:
    #   - "replay_cut": Mode 1 — append dedicated 120-frame slow-mo Winner Replay scene after point
    #   - "seamless_fx": Mode 2 — 1 continuous scene with main video transforming into chosen animation FX!
    win_style = getattr(config, "winner_style", "spider_verse") or "spider_verse"
    win_pres = getattr(config, "winner_presentation", "replay_cut") or "replay_cut"
    winner_triggers: dict[int, list[ShotEvent]] = {}
    seamless_windows: list[dict] = []
    n_seamless_hitstop = 4

    if getattr(config, "enable_winner_mode", True) and frame_sequence:
        selected_set = set(frame_sequence)
        target_winners: list[ShotEvent] = []
        seen_wids: set[str] = set()
        for ws in analysis.shots:
            if not getattr(ws, "is_winner", False):
                continue
            has_overlap = any(ws.hit_frame <= f <= ws.end_frame + 5 for f in selected_set)
            if has_overlap or ws.end_frame in selected_set:
                if ws.id not in seen_wids:
                    seen_wids.add(ws.id)
                    target_winners.append(ws)

        # Fallback: if cropped clip has no tagged is_winner shot, apply winner effect to closing shot!
        if not target_winners and analysis.shots:
            f_lo, f_hi = min(frame_sequence), max(frame_sequence)
            in_clip_shots = [
                s for s in analysis.shots if s.hit_frame <= f_hi and s.end_frame >= f_lo
            ]
            if in_clip_shots:
                target_winners.append(max(in_clip_shots, key=lambda s: s.end_frame))

        if win_pres == "seamless_fx":
            # Pre-Hit Anticipation Lead-In: starts morphing ~1.05s BEFORE the player hits the winner,
            # reaching 100% FULL Animation FX ~0.50s BEFORE racket contact so the player's backswing
            # and strike play out in full style!
            lead_in_total = max(10, int(round(1.05 * fps)))
            pre_full_hold = max(5, int(round(0.50 * fps)))
            ramp_out = max(5, int(round(0.40 * fps)))
            for ws in target_winners:
                f_in_start = max(0, ws.hit_frame - lead_in_total)
                f_full_start = max(f_in_start, ws.hit_frame - pre_full_hold)
                f_hold_end = max(
                    ws.end_frame + int(round(0.65 * fps)),
                    ws.hit_frame + int(round(1.35 * fps)),
                )
                later_hits = [s.hit_frame for s in analysis.shots if s.hit_frame > ws.end_frame + 4]
                if later_hits:
                    f_hold_end = max(ws.end_frame, min(f_hold_end, min(later_hits) - ramp_out - 2))
                f_out_end = f_hold_end + ramp_out
                hitstop_trig = min(
                    (f for f in selected_set if abs(f - ws.hit_frame) <= 2),
                    key=lambda f: abs(f - ws.hit_frame),
                    default=None,
                )
                seamless_windows.append(
                    {
                        "shot": ws,
                        "f_in_start": f_in_start,
                        "f_full_start": f_full_start,
                        "f_hold_end": f_hold_end,
                        "f_out_end": f_out_end,
                        "hitstop_trig": hitstop_trig,
                    }
                )
        else:
            for ws in target_winners:
                candidates = [f for f in frame_sequence if ws.hit_frame <= f <= ws.end_frame + 5]
                if candidates:
                    trig_f = max(candidates)
                    winner_triggers.setdefault(trig_f, []).append(ws)
                elif ws.end_frame in selected_set:
                    winner_triggers.setdefault(ws.end_frame, []).append(ws)
                else:
                    winner_triggers.setdefault(frame_sequence[-1], []).append(ws)

    winner_clip_frames = 120
    if win_pres == "seamless_fx":
        total_winner_frames = sum(
            n_seamless_hitstop for sw in seamless_windows if sw["hitstop_trig"] is not None
        )
    else:
        total_winner_frames = sum(len(v) for v in winner_triggers.values()) * winner_clip_frames
    total_out = len(frame_sequence) + total_winner_frames

    ffmpeg_exe = get_ffmpeg_path()
    src_path_obj = Path(source_video_path)
    src_audio_dur = _probe_source_audio_duration(src_path_obj, ffmpeg_exe)
    has_source_audio = src_audio_dur is not None
    if src_audio_dur is not None and src_audio_dur <= 0.05:
        src_audio_dur = total_src_frames / fps

    video_encode_target = (
        out_path.with_name(out_path.stem + "._vtmp.mp4") if has_source_audio else out_path
    )

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "bgr24",
        "-r", f"{fps:.3f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(video_encode_target),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Stream source video sequentially in O(1) RAM (supports 500MB+ source videos!)
    written = 0
    audio_timeline: list[tuple[str, int, int, int]] = []
    triggered_ids: set[str] = set()
    seamless_hitstop_ids: set[str] = set()
    recent_raw_frames: dict[int, np.ndarray] = {}
    halftone_grid: Optional[np.ndarray] = None
    last_pct = -1
    seq_pos = 0
    n_seq = len(frame_sequence)
    max_needed_frame = frame_sequence[-1] if frame_sequence else -1

    def _eval_seamless_window(f_idx: int) -> Optional[tuple[dict, float]]:
        best_sw: Optional[dict] = None
        best_blend = 0.0
        for sw in seamless_windows:
            f_in = sw["f_in_start"]
            f_full = sw["f_full_start"]
            f_hold = sw["f_hold_end"]
            f_out = sw["f_out_end"]
            if f_idx < f_in or f_idx > f_out:
                continue
            if f_idx >= f_full and f_idx <= f_hold:
                b_val = 1.0
            elif f_idx < f_full:
                b_val = _smoothstep(float(f_in), float(max(f_in + 1, f_full)), float(f_idx))
            else:
                b_val = 1.0 - _smoothstep(float(f_hold), float(max(f_hold + 1, f_out)), float(f_idx))
            if b_val > best_blend:
                best_blend = b_val
                best_sw = sw
        if best_sw is not None and best_blend > 0.005:
            return best_sw, best_blend
        return None

    try:
        cur_f = 0
        while seq_pos < n_seq and cur_f <= max_needed_frame:
            ok, src_frame = cap.read()
            if not ok or src_frame is None:
                break

            if seamless_windows:
                need_buf = any(
                    (sw["f_in_start"] - 8) <= cur_f <= sw["f_out_end"] for sw in seamless_windows
                )
                if need_buf:
                    recent_raw_frames[cur_f] = src_frame
                    if halftone_grid is None and win_style == "spider_verse":
                        sh_f, sw_f = src_frame.shape[:2]
                        halftone_grid = _build_halftone_pattern(sh_f, sw_f)
                # Evict frames older than 8 ticks to stay strictly O(1) RAM
                stale_keys = [k for k in recent_raw_frames if k < cur_f - 8]
                for k in stale_keys:
                    del recent_raw_frames[k]

            if frame_sequence[seq_pos] == cur_f:
                main_ar_override: Optional[np.ndarray] = None
                seamless_callout_ctx: Optional[dict] = None
                sw_match = _eval_seamless_window(cur_f) if seamless_windows else None

                if sw_match is not None:
                    sw_info, fx_blend = sw_match
                    ws_cur: ShotEvent = sw_info["shot"]
                    active_s = find_active_shot(analysis.shots, cur_f)
                    normal_ar = draw_ar_court_and_ball(
                        src_frame, analysis, cur_f, active_s, config.overlays
                    )
                    main_ar_override = render_seamless_winner_frame(
                        raw_frame_bgr=src_frame,
                        normal_ar_bgr=normal_ar,
                        frame_f=float(cur_f),
                        fps=fps,
                        shot=ws_cur,
                        analysis=analysis,
                        winner_style=win_style,
                        fx_blend=fx_blend,
                        recent_raw_frames=recent_raw_frames,
                        show_ar_court=config.overlays.show_ar_court,
                        is_hitstop=False,
                        hitstop_u=0.0,
                        halftone_grid=halftone_grid,
                    )
                    seamless_callout_ctx = {
                        "shot": ws_cur,
                        "winner_style": win_style,
                        "frame_f": float(cur_f),
                        "fps": fps,
                        "fx_blend": fx_blend,
                        "f_in_start": float(sw_info["f_in_start"]),
                        "is_hitstop": False,
                    }

                composed = compose_multipov_frame(
                    src_frame,
                    frame_idx=cur_f,
                    timestamp_s=cur_f / fps,
                    analysis=analysis,
                    config=config,
                    main_ar_override=main_ar_override,
                    seamless_callout_ctx=seamless_callout_ctx,
                )
                composed_bytes = composed.tobytes()

                # Emit frame (potentially multiple times when playback_speed < 1.0)
                while seq_pos < n_seq and frame_sequence[seq_pos] == cur_f:
                    proc.stdin.write(composed_bytes)
                    written += 1
                    seq_pos += 1
                    if (
                        audio_timeline
                        and audio_timeline[-1][0] == "main"
                        and 0 <= (cur_f - audio_timeline[-1][2]) <= 3
                    ):
                        _, fs_prev, _, n_prev = audio_timeline[-1]
                        audio_timeline[-1] = ("main", fs_prev, cur_f, n_prev + 1)
                    else:
                        audio_timeline.append(("main", cur_f, cur_f, 1))

                    # Mode 2 ("seamless_fx"): brief 4-frame in-flow Impact Hit-Stop right at winner contact!
                    if (
                        sw_match is not None
                        and (seq_pos >= n_seq or frame_sequence[seq_pos] != cur_f)
                        and sw_match[0]["hitstop_trig"] == cur_f
                        and sw_match[0]["shot"].id not in seamless_hitstop_ids
                    ):
                        sw_info = sw_match[0]
                        ws_cur = sw_info["shot"]
                        seamless_hitstop_ids.add(ws_cur.id)
                        active_s = find_active_shot(analysis.shots, cur_f)
                        normal_ar = draw_ar_court_and_ball(
                            src_frame, analysis, cur_f, active_s, config.overlays
                        )
                        for hk in range(n_seamless_hitstop):
                            hs_u = (hk + 1) / float(max(1, n_seamless_hitstop))
                            hs_ar = render_seamless_winner_frame(
                                raw_frame_bgr=src_frame,
                                normal_ar_bgr=normal_ar,
                                frame_f=float(cur_f) + hs_u * 0.12,
                                fps=fps,
                                shot=ws_cur,
                                analysis=analysis,
                                winner_style=win_style,
                                fx_blend=1.0,
                                recent_raw_frames=recent_raw_frames,
                                show_ar_court=config.overlays.show_ar_court,
                                is_hitstop=True,
                                hitstop_u=hs_u,
                                halftone_grid=halftone_grid,
                            )
                            hs_callout = {
                                "shot": ws_cur,
                                "winner_style": win_style,
                                "frame_f": float(cur_f),
                                "fps": fps,
                                "fx_blend": 1.0,
                                "f_in_start": float(sw_info["f_in_start"]),
                                "is_hitstop": True,
                            }
                            hs_composed = compose_multipov_frame(
                                src_frame,
                                frame_idx=cur_f,
                                timestamp_s=cur_f / fps,
                                analysis=analysis,
                                config=config,
                                main_ar_override=hs_ar,
                                seamless_callout_ctx=hs_callout,
                            )
                            proc.stdin.write(hs_composed.tobytes())
                            written += 1
                        audio_timeline.append(
                            ("hitstop", max(0, cur_f - 2), max(0, cur_f - 1), n_seamless_hitstop)
                        )

                    # Mode 1 ("replay_cut"): append dedicated 120-frame slow-mo Winner Replay scene
                    if cur_f in winner_triggers and (seq_pos >= n_seq or frame_sequence[seq_pos] != cur_f):
                        for ws in winner_triggers[cur_f]:
                            if ws.id in triggered_ids:
                                continue
                            triggered_ids.add(ws.id)
                            hand = near_handedness if ws.player == "near" else far_handedness
                            replay_frames = render_winner_replay_frames(
                                W,
                                H,
                                ws,
                                analysis,
                                handedness=hand,
                                n_frames=winner_clip_frames,
                                source_video_path=source_video_path,
                                winner_style=win_style,
                            )
                            for rf in replay_frames:
                                proc.stdin.write(rf.tobytes())
                                written += 1
                            rep_f0 = max(0, ws.hit_frame - int(round(0.85 * fps)))
                            rep_f1 = min(
                                total_src_frames - 1,
                                max(
                                    ws.end_frame + int(round(0.48 * fps)),
                                    ws.hit_frame + int(round(1.38 * fps)),
                                ),
                            )
                            audio_timeline.append(
                                ("replay", rep_f0, max(rep_f0, rep_f1), len(replay_frames))
                            )

                pct = int((written * 95) / max(1, total_out))
                if on_progress is not None and pct != last_pct and (pct % 5 == 0 or written >= total_out):
                    last_pct = pct
                    on_progress(min(98, pct))

            cur_f += 1

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait(timeout=300)
        if ret != 0:
            raise RuntimeError(f"FFmpeg export failed ({ret}): {stderr_bytes.decode(errors='ignore')}")

        if has_source_audio and video_encode_target != out_path:
            if on_progress is not None:
                on_progress(99)
            mux_ok = _mux_synced_source_audio(
                ffmpeg_exe=ffmpeg_exe,
                video_tmp_path=video_encode_target,
                source_video_path=src_path_obj,
                out_path=out_path,
                audio_timeline=audio_timeline,
                fps=fps,
                src_audio_dur=float(src_audio_dur or 0.0),
            )
            if not mux_ok and video_encode_target.exists():
                shutil.move(str(video_encode_target), str(out_path))

        if on_progress is not None:
            on_progress(100)
    finally:
        cap.release()
        if proc.poll() is None:
            proc.kill()
        if has_source_audio and video_encode_target != out_path:
            video_encode_target.unlink(missing_ok=True)

    return out_path
