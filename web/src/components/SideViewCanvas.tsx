"use client";

import React, { useEffect, useRef } from "react";
import {
  ITF_COURT,
  SHOT_COLORS,
  interpolateBallAtTime,
  sampleSubframeBallSpline,
} from "@/lib/courtMath";
import type {
  BallPoint,
  OverlayOptions,
  ProjectAnalysis,
  ShotEvent,
} from "@/lib/types";

interface SideViewCanvasProps {
  analysis: ProjectAnalysis;
  currentTimeS: number;
  activeShot: ShotEvent | null;
  currentBall: BallPoint | null;
  overlays: OverlayOptions;
  className?: string;
}

export function SideViewCanvas({
  analysis,
  currentTimeS,
  activeShot,
  currentBall,
  overlays,
  className = "",
}: SideViewCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.max(220, Math.round(rect.width * dpr));
    const H = Math.max(160, Math.round(rect.height * dpr));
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

    // Rally-safe, <=0.40s gap-safe 60fps sub-frame interpolated ball state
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

    ctx.fillStyle = "#0a111d";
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
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("SIDE VIEW", 10, 19);

    if (displayBall) {
      ctx.font = "600 10px ui-monospace, monospace";
      ctx.fillStyle = "#bef264";
      const txt = `Z:${displayBall.z_m.toFixed(2)}m • ${displayBall.speed_kmh.toFixed(0)} km/h`;
      const tw = ctx.measureText(txt).width;
      ctx.fillText(txt, Math.max(140, w - tw - 10), 19);
    }

    const padL = 32;
    const padR = 14;
    const padT = hdrH + 16;
    const padB = 24;
    const plotW = Math.max(40, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);

    const yMin = -15.0;
    const yMax = 15.0;
    const zMin = 0.0;
    const zMax = 5.0;

    const wz2p = (wy: number, wz: number): [number, number] => [
      padL + ((Math.max(yMin, Math.min(yMax, wy)) - yMin) / (yMax - yMin)) * plotW,
      padT + plotH - ((Math.max(zMin, Math.min(zMax, wz)) - zMin) / (zMax - zMin)) * plotH,
    ];

    // Height gridlines 1m..4m
    ctx.font = "500 9px ui-monospace, monospace";
    for (const zm of [1, 2, 3, 4]) {
      const [x0, y0] = wz2p(yMin, zm);
      const [x1] = wz2p(yMax, zm);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y0);
      ctx.stroke();

      ctx.fillStyle = "#64748b";
      ctx.fillText(`${zm}m`, 6, y0 + 3);
    }

    // Court floor & lines
    const [fx0, fy0] = wz2p(yMin, 0);
    const [fx1] = wz2p(yMax, 0);
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(fx0, fy0);
    ctx.lineTo(fx1, fy0);
    ctx.stroke();

    const [cx0] = wz2p(-ITF_COURT.HALF_LENGTH_M, 0);
    const [cx1] = wz2p(ITF_COURT.HALF_LENGTH_M, 0);
    ctx.strokeStyle = "#2563eb";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(cx0, fy0);
    ctx.lineTo(cx1, fy0);
    ctx.stroke();

    // Ticks
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1.5;
    for (const ym of [
      -ITF_COURT.HALF_LENGTH_M,
      -ITF_COURT.SERVICE_DIST_M,
      0,
      ITF_COURT.SERVICE_DIST_M,
      ITF_COURT.HALF_LENGTH_M,
    ]) {
      const [tx, ty] = wz2p(ym, 0);
      ctx.beginPath();
      ctx.moveTo(tx, ty - 4);
      ctx.lineTo(tx, ty + 4);
      ctx.stroke();
    }

    // Center net
    const [nx, ny0] = wz2p(0, 0);
    const [, ny1] = wz2p(0, ITF_COURT.NET_CENTER_M);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(nx, ny0);
    ctx.lineTo(nx, ny1);
    ctx.stroke();

    // Floor labels
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 9px system-ui, sans-serif";
    ctx.fillText("NEAR", cx0 - 12, fy0 + 15);
    ctx.fillText("NET", nx - 9, fy0 + 15);
    ctx.fillText("FAR", cx1 - 10, fy0 + 15);

    // Bounce markers on ground: clean solid dots ONLY ("titik saja", r=3 historical, r=4 active, ZERO ring/halo!)
    if (overlays.show_bounce_markers) {
      for (const s of analysis.shots) {
        if (
          s.bounce_time_s != null &&
          s.bounce_pos_m &&
          s.bounce_time_s <= currentTimeS + 0.02 &&
          activeShot?.id !== s.id
        ) {
          const [bx, by] = wz2p(s.bounce_pos_m[1], 0);
          ctx.fillStyle = s.in_bounds !== false ? "#22c55e" : "#ef4444";
          ctx.beginPath();
          ctx.arc(bx, by, 2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      if (
        activeShot &&
        activeShot.bounce_time_s != null &&
        activeShot.bounce_pos_m &&
        activeShot.bounce_time_s <= currentTimeS + 0.02
      ) {
        const [bx, by] = wz2p(activeShot.bounce_pos_m[1], 0);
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
        ? SHOT_COLORS[activeShot.shot_type] || "#38bdf8"
        : "#d8f42e";

    // Subtle dashed preview of current active shot arc + non-overlapping annotations
    if (activeShot && activeShot.trajectory_3d.length > 1) {
      const traj = activeShot.trajectory_3d.filter((pt) => pt.timestamp_s <= currentTimeS);

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = useYellow ? "rgba(216, 244, 46, 0.12)" : `${col}40`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      traj.forEach((pt, idx) => {
        const [px, py] = wz2p(pt.y_m, Math.max(0, pt.z_m));
        const broken =
          idx === 0 ||
          pt.timestamp_s - traj[idx - 1].timestamp_s > 0.40 ||
          Math.abs(pt.y_m - traj[idx - 1].y_m) > 7.8;
        if (broken) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();

      let peakBox: { x0: number; y0: number; x1: number; y1: number } | null = null;
      const traveled = traj.filter((pt) => pt.timestamp_s <= currentTimeS + 0.015);
      if (traveled.length >= 2) {
        const peakPt = traveled.reduce((best, p) => (p.z_m > best.z_m ? p : best), traveled[0]);
        const [pkx, pky] = wz2p(peakPt.y_m, Math.max(0, peakPt.z_m));
        const pkTxt = `Peak ${activeShot.peak_height_m.toFixed(2)}m`;
        ctx.font = "600 9px ui-monospace, monospace";
        const pkW = ctx.measureText(pkTxt).width;
        const pkDrawX = Math.min(w - pkW - 8, Math.max(padL, pkx - pkW * 0.5));
        const pkDrawY = Math.max(hdrH + 12, pky - 8);
        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(pkTxt, pkDrawX, pkDrawY);
        peakBox = { x0: pkDrawX - 3, y0: pkDrawY - 10, x1: pkDrawX + pkW + 3, y1: pkDrawY + 3 };
      }

      // Net clearance tag (shifts gently if Peak label sits right above the net)
      if (overlays.show_net_clearance && activeShot.net_clearance_m != null) {
        const [ncx, ncy] = wz2p(0, ITF_COURT.NET_CENTER_M + Math.max(0, activeShot.net_clearance_m));
        const ncTxt = `Net ${activeShot.net_clearance_m >= 0 ? "+" : ""}${activeShot.net_clearance_m.toFixed(2)}m`;
        ctx.font = "600 9px ui-monospace, monospace";
        const ncW = ctx.measureText(ncTxt).width;
        const ncDrawX = Math.min(w - ncW - 8, ncx + 6);
        let ncDrawY = Math.max(hdrH + 12, ncy - 4);
        if (
          peakBox &&
          !(
            ncDrawX + ncW < peakBox.x0 ||
            ncDrawX > peakBox.x1 ||
            ncDrawY < peakBox.y0 ||
            ncDrawY - 10 > peakBox.y1
          )
        ) {
          ncDrawY = Math.min(fy0 - 6, peakBox.y1 + 11);
        }
        ctx.fillStyle = "#bef264";
        ctx.fillText(ncTxt, ncDrawX, ncDrawY);
      }
    }

    // Zero-overshoot Centripetal Catmull-Rom (alpha=0.5, >32 deg kink-clamped, monotone-Y, Z>=0) rally-safe ribbon
    const sideRibbonPts = sampleSubframeBallSpline(analysis.ball_track, currentTimeS, {
      windowS: 0.35,
      maxGapS: 0.17,
      mode: "side_yz",
      shots: analysis.shots,
      rallies: analysis.rallies,
      stepsPerSegment: 5,
    });

    if (sideRibbonPts.length >= 2) {
      const ptsToDraw = sideRibbonPts.map(([wy, wz]) => wz2p(wy, wz));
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

    // 60fps sub-frame leading ball dot + vertical height drop line locked to ribbon tip
    if (displayBall) {
      const leadYZ =
        sideRibbonPts.length > 0
          ? sideRibbonPts[sideRibbonPts.length - 1]
          : ([displayBall.y_m, Math.max(0, displayBall.z_m)] as [number, number]);
      const [bx, by] = wz2p(leadYZ[0], leadYZ[1]);
      const [, gy] = wz2p(leadYZ[0], 0);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx, gy);
      ctx.stroke();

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
  }, [analysis, currentTimeS, activeShot, currentBall, overlays]);

  return (
    <canvas
      ref={canvasRef}
      className={`block h-full w-full rounded-xl border border-slate-800 ${className}`}
    />
  );
}
