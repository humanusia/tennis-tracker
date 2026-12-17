"use client";

import React, { useEffect, useRef } from "react";
import {
  ITF_COURT,
  SHOT_COLORS,
  getPlayerTrailAtTime,
  interpolateBallAtTime,
  interpolatePlayersAtTime,
  sampleSubframeBallSpline,
} from "@/lib/courtMath";
import type {
  BallPoint,
  OverlayOptions,
  ProjectAnalysis,
  ShotEvent,
} from "@/lib/types";

interface TopViewCanvasProps {
  analysis: ProjectAnalysis;
  currentTimeS: number;
  currentFrame: number;
  activeShot: ShotEvent | null;
  currentBall: BallPoint | null;
  overlays: OverlayOptions;
  landscape?: boolean;
  className?: string;
}

export function TopViewCanvas({
  analysis,
  currentTimeS,
  currentFrame,
  activeShot,
  currentBall,
  overlays,
  landscape = false,
  className = "",
}: TopViewCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  void currentFrame;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.max(200, Math.round(rect.width * dpr));
    const H = Math.max(200, Math.round(rect.height * dpr));
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;
    const hdrH = 30;

    // Rally-safe, <=0.40s gap-safe 60fps sub-frame interpolated ball position
    const displayBall =
      interpolateBallAtTime(
        analysis.ball_track,
        currentTimeS,
        0.40,
        analysis.shots,
        analysis.rallies
      ) ||
      (activeShot
        ? interpolateBallAtTime(
            activeShot.trajectory_3d,
            currentTimeS,
            0.40,
            analysis.shots,
            analysis.rallies
          )
        : null) ||
      (analysis.ball_track.length === 0 ? currentBall : null);

    // Background
    ctx.fillStyle = "#08121e";
    ctx.fillRect(0, 0, w, h);

    // Header
    ctx.fillStyle = "#0b1322";
    ctx.fillRect(0, 0, w, hdrH);
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, hdrH);
    ctx.lineTo(w, hdrH);
    ctx.stroke();

    ctx.font = "700 10px system-ui, sans-serif";
    ctx.fillStyle = "#bef264";
    ctx.fillText("TOP VIEW", 10, 19);

    if (displayBall) {
      ctx.font = "500 10px ui-monospace, monospace";
      ctx.fillStyle = "#94a3b8";
      const txt = `X:${displayBall.x_m >= 0 ? "+" : ""}${displayBall.x_m.toFixed(1)}m Y:${displayBall.y_m >= 0 ? "+" : ""}${displayBall.y_m.toFixed(1)}m`;
      const tw = ctx.measureText(txt).width;
      ctx.fillText(txt, Math.max(130, w - tw - 10), 19);
    }

    // Court coordinate mapping (Portrait default vs Landscape 90° rotated for 9:16 Reel)
    const padX = 12;
    const padY = 10;
    const availW = w - padX * 2;
    const availH = h - hdrH - padY * 2;
    const scale = landscape
      ? Math.min(availW / 30.2, availH / 15.2)
      : Math.min(availW / 15.2, availH / 30.2);
    const cx = w * 0.5;
    const cy = hdrH + padY + availH * 0.5;

    const w2p = (wx: number, wy: number): [number, number] => {
      const cwx = Math.max(-7.4, Math.min(7.4, wx));
      const cwy = Math.max(-14.8, Math.min(14.8, wy));
      if (landscape) {
        return [cx + cwy * scale, cy + cwx * scale];
      }
      return [cx + cwx * scale, cy - cwy * scale];
    };

    const fillCourtRect = (
      xA: number,
      yA: number,
      xB: number,
      yB: number,
      fillStyle: string,
      strokeOnly = false
    ) => {
      const [px0, py0] = w2p(xA, yA);
      const [px1, py1] = w2p(xB, yB);
      const rx = Math.min(px0, px1);
      const ry = Math.min(py0, py1);
      const rw = Math.abs(px1 - px0);
      const rh = Math.abs(py1 - py0);
      if (strokeOnly) {
        ctx.strokeRect(rx, ry, rw, rh);
      } else {
        ctx.fillStyle = fillStyle;
        ctx.fillRect(rx, ry, rw, rh);
      }
      return { rx, ry, rw, rh };
    };

    // Outer forest green apron
    const apronRect = fillCourtRect(-7.2, 14.5, 7.2, -14.5, "#294f2d");

    // Inner US Open blue court
    fillCourtRect(
      -ITF_COURT.HALF_DOUBLES_W_M,
      ITF_COURT.HALF_LENGTH_M,
      ITF_COURT.HALF_DOUBLES_W_M,
      -ITF_COURT.HALF_LENGTH_M,
      "#1f5399"
    );

    // White ITF court lines
    ctx.strokeStyle = "#f1f5f9";
    ctx.lineWidth = 1.6;
    fillCourtRect(
      -ITF_COURT.HALF_DOUBLES_W_M,
      ITF_COURT.HALF_LENGTH_M,
      ITF_COURT.HALF_DOUBLES_W_M,
      -ITF_COURT.HALF_LENGTH_M,
      "",
      true
    );

    if (landscape) {
      ctx.font = "700 9px system-ui, sans-serif";
      ctx.fillStyle = "rgba(209, 232, 209, 0.85)";
      ctx.fillText("NEAR", apronRect.rx + 5, apronRect.ry + 11);
      const fw = ctx.measureText("FAR").width;
      ctx.fillText("FAR", apronRect.rx + apronRect.rw - fw - 5, apronRect.ry + 11);
    }

    const drawLine = (x1: number, y1: number, x2: number, y2: number) => {
      const [px1, py1] = w2p(x1, y1);
      const [px2, py2] = w2p(x2, y2);
      ctx.beginPath();
      ctx.moveTo(px1, py1);
      ctx.lineTo(px2, py2);
      ctx.stroke();
    };

    // Singles sidelines
    drawLine(
      -ITF_COURT.HALF_SINGLES_W_M,
      ITF_COURT.HALF_LENGTH_M,
      -ITF_COURT.HALF_SINGLES_W_M,
      -ITF_COURT.HALF_LENGTH_M
    );
    drawLine(
      ITF_COURT.HALF_SINGLES_W_M,
      ITF_COURT.HALF_LENGTH_M,
      ITF_COURT.HALF_SINGLES_W_M,
      -ITF_COURT.HALF_LENGTH_M
    );
    // Service lines
    drawLine(
      -ITF_COURT.HALF_SINGLES_W_M,
      ITF_COURT.SERVICE_DIST_M,
      ITF_COURT.HALF_SINGLES_W_M,
      ITF_COURT.SERVICE_DIST_M
    );
    drawLine(
      -ITF_COURT.HALF_SINGLES_W_M,
      -ITF_COURT.SERVICE_DIST_M,
      ITF_COURT.HALF_SINGLES_W_M,
      -ITF_COURT.SERVICE_DIST_M
    );
    // Center service line & marks
    drawLine(0, ITF_COURT.SERVICE_DIST_M, 0, -ITF_COURT.SERVICE_DIST_M);
    drawLine(0, ITF_COURT.HALF_LENGTH_M, 0, ITF_COURT.HALF_LENGTH_M - 0.35);
    drawLine(0, -ITF_COURT.HALF_LENGTH_M, 0, -ITF_COURT.HALF_LENGTH_M + 0.35);

    // Net line
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 2.6;
    drawLine(-ITF_COURT.NET_POST_X_M, 0, ITF_COURT.NET_POST_X_M, 0);

    // Smooth 60fps interpolated players + subtle fading movement wake
    const players = interpolatePlayersAtTime(analysis.player_tracks, currentTimeS);
    for (const [side, p] of [
      ["near", players.near],
      ["far", players.far],
    ] as const) {
      if (!p) continue;
      const pCol = side === "near" ? "#38bdf8" : "#fb7185";
      const pTrail = getPlayerTrailAtTime(analysis.player_tracks, side, currentTimeS, 0.65);
      if (pTrail.length >= 2) {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        for (let i = 1; i < pTrail.length; i++) {
          const [tx0, ty0] = w2p(pTrail[i - 1][0], pTrail[i - 1][1]);
          const [tx1, ty1] = w2p(pTrail[i][0], pTrail[i][1]);
          const a = i / (pTrail.length - 1);
          ctx.strokeStyle = pCol;
          ctx.globalAlpha = 0.08 + 0.34 * a;
          ctx.lineWidth = 1.2 + 2.4 * a;
          ctx.beginPath();
          ctx.moveTo(tx0, ty0);
          ctx.lineTo(tx1, ty1);
          ctx.stroke();
        }
        ctx.restore();
      }

      const [px, py] = w2p(p.foot_x_m, p.foot_y_m);
      ctx.save();
      ctx.fillStyle = "rgba(0,0,0,0.35)";
      ctx.beginPath();
      ctx.ellipse(px, py + 2.5, 6.5, 3.8, 0, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = pCol;
      ctx.beginPath();
      ctx.arc(px, py, 5.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    }

    // Bounce markers: clean solid dots ONLY ("titik saja", r=3 historical, r=4 active, ZERO outer ring/halo!)
    if (overlays.show_bounce_markers) {
      // Historical bounces first (r = 3)
      for (const s of analysis.shots) {
        if (
          s.bounce_time_s != null &&
          s.bounce_pos_m &&
          s.bounce_time_s <= currentTimeS + 0.02 &&
          activeShot?.id !== s.id
        ) {
          const [bx, by] = w2p(s.bounce_pos_m[0], s.bounce_pos_m[1]);
          ctx.fillStyle = s.in_bounds !== false ? "#22c55e" : "#ef4444";
          ctx.beginPath();
          ctx.arc(bx, by, 2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      // Active shot bounce on top (r = 4, solid dot only, zero halo)
      if (
        activeShot &&
        activeShot.bounce_time_s != null &&
        activeShot.bounce_pos_m &&
        activeShot.bounce_time_s <= currentTimeS + 0.02
      ) {
        const [bx, by] = w2p(activeShot.bounce_pos_m[0], activeShot.bounce_pos_m[1]);
        ctx.fillStyle = activeShot.in_bounds !== false ? "#22c55e" : "#ef4444";
        ctx.beginPath();
        ctx.arc(bx, by, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const useYellow = (overlays.trail_color_mode ?? "yellow") === "yellow";
    const col = useYellow
      ? "#d8f42e"
      : activeShot
        ? SHOT_COLORS[activeShot.shot_type] || "#bef264"
        : "#d8f42e";

    // Subtle dashed preview of current active shot flight path (gap-guarded)
    if (activeShot && activeShot.trajectory_3d.length > 1) {
      const traj = activeShot.trajectory_3d.filter((pt) => pt.timestamp_s <= currentTimeS);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = useYellow ? "rgba(216, 244, 46, 0.12)" : `${col}3d`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      traj.forEach((pt, idx) => {
        const [px, py] = w2p(pt.x_m, pt.y_m);
        const broken =
          idx === 0 ||
          pt.timestamp_s - traj[idx - 1].timestamp_s > 0.40 ||
          Math.hypot(pt.x_m - traj[idx - 1].x_m, pt.y_m - traj[idx - 1].y_m) > 7.8;
        if (broken) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Zero-overshoot Centripetal Catmull-Rom (alpha=0.5, >32 deg kink-clamped) rally-safe ribbon
    const worldRibbonPts = sampleSubframeBallSpline(analysis.ball_track, currentTimeS, {
      windowS: 0.35,
      maxGapS: 0.17,
      mode: "top_xy",
      shots: analysis.shots,
      rallies: analysis.rallies,
      stepsPerSegment: 5,
    });

    if (worldRibbonPts.length >= 2) {
      const ptsToDraw = worldRibbonPts.map(([wx, wy]) => w2p(wx, wy));
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      const total = ptsToDraw.length - 1;
      for (let i = 1; i < ptsToDraw.length; i++) {
        const alpha = Math.pow(i / total, 1.25);
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.04 + 0.92 * alpha;
        ctx.lineWidth = 0.6 + 1.1 * alpha;
        ctx.beginPath();
        ctx.moveTo(ptsToDraw[i - 1][0], ptsToDraw[i - 1][1]);
        ctx.lineTo(ptsToDraw[i][0], ptsToDraw[i][1]);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 60fps sub-frame leading ball dot locked to ribbon tip
    if (displayBall) {
      const leadXY =
        worldRibbonPts.length > 0
          ? worldRibbonPts[worldRibbonPts.length - 1]
          : ([displayBall.x_m, displayBall.y_m] as [number, number]);
      const [bx, by] = w2p(leadXY[0], leadXY[1]);
      ctx.save();
      if (useYellow) {
        ctx.shadowColor = "#d8f42e";
        ctx.shadowBlur = 5;
      }
      ctx.fillStyle = useYellow ? "#e4ff47" : "#ffffff";
      ctx.beginPath();
      ctx.arc(bx, by, 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    ctx.restore();
  }, [analysis, currentTimeS, activeShot, currentBall, overlays, landscape]);

  return (
    <canvas
      ref={canvasRef}
      className={`block h-full w-full rounded-xl border border-slate-800 ${className}`}
    />
  );
}
