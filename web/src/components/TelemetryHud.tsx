"use client";

import React from "react";
import { SHOT_COLORS, SHOT_LABELS } from "@/lib/courtMath";
import type { BallPoint, OverlayOptions, ShotEvent } from "@/lib/types";

interface TelemetryHudProps {
  activeShot: ShotEvent | null;
  currentBall: BallPoint | null;
  currentTimeS: number;
  shotsSoFar: number;
  overlays: OverlayOptions;
}

export function TelemetryHud({
  activeShot,
  currentBall,
  currentTimeS,
  shotsSoFar,
  overlays,
}: TelemetryHudProps) {
  if (!overlays.show_scoreboard) return null;

  if (!activeShot) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0b1322] px-4 py-2.5">
        <div className="flex items-center gap-3">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-lime-400/70" />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            CourtVision Telemetry
          </span>
          <span className="text-xs text-slate-500">•</span>
          <span className="text-xs text-slate-300">
            Waiting for ball impact
          </span>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-400 tabular-nums">
          <span>t = {currentTimeS.toFixed(2)}s</span>
          <span>Shots played: {shotsSoFar}</span>
        </div>
      </div>
    );
  }

  const shotColor = SHOT_COLORS[activeShot.shot_type] || "#94a3b8";

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0b1322] px-4 py-2.5 shadow-lg">
      {/* Shot Type Badge */}
      <div className="flex items-center gap-3">
        {overlays.show_shot_type && (
          <div
            className="flex flex-col rounded-lg border px-3 py-1.5"
            style={{
              borderColor: shotColor,
              backgroundColor: "rgba(15, 23, 42, 0.9)",
            }}
          >
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              {activeShot.player.toUpperCase()} PLAYER • #{activeShot.index}
              {activeShot.is_manual_override ? " (EDITED)" : ""}
            </span>
            <span
              className="text-sm font-extrabold tracking-wide"
              style={{ color: shotColor }}
            >
              {SHOT_LABELS[activeShot.shot_type]}
            </span>
          </div>
        )}

        {/* Speed km/h */}
        {overlays.show_speed_kmh && (
          <div className="flex flex-col px-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Ball Speed
            </span>
            <div className="flex items-baseline gap-1.5 tabular-nums">
              <span className="text-2xl font-black leading-none text-lime-300">
                {activeShot.speed_kmh.toFixed(0)}
              </span>
              <span className="text-xs font-bold text-lime-400/80">km/h</span>
              {currentBall && (
                <span className="ml-2 text-[11px] text-slate-400">
                  (live {currentBall.speed_kmh.toFixed(0)} km/h)
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Net Clearance, Peak, Spin & In/Out */}
      <div className="flex flex-wrap items-center gap-4">
        {overlays.show_net_clearance && (
          <div className="flex items-center gap-4 text-xs tabular-nums">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Net Clear
              </div>
              <div className="font-bold text-slate-100">
                {activeShot.net_clearance_m != null
                  ? `${activeShot.net_clearance_m >= 0 ? "+" : ""}${activeShot.net_clearance_m.toFixed(2)}m`
                  : "—"}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Peak Arc
              </div>
              <div className="font-bold text-slate-100">
                {activeShot.peak_height_m.toFixed(2)}m
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Spin
              </div>
              <div
                className={`font-bold uppercase ${
                  activeShot.spin === "topspin"
                    ? "text-amber-300"
                    : activeShot.spin === "slice"
                      ? "text-emerald-300"
                      : activeShot.spin === "kick"
                        ? "text-violet-300"
                        : "text-slate-200"
                }`}
              >
                {activeShot.spin}
              </div>
            </div>
          </div>
        )}

        <div className="flex items-center gap-2">
          {activeShot.is_winner && (
            <div className="rounded-lg border border-amber-400/70 bg-amber-500/15 px-3 py-1.5 text-xs font-black tracking-wider text-amber-300">
              🏆 WINNER
            </div>
          )}
          {activeShot.in_bounds != null && (
            <div
              className={`rounded-lg border px-3 py-1.5 text-xs font-black tracking-widest ${
                activeShot.in_bounds
                  ? "border-emerald-500/70 bg-emerald-950/60 text-emerald-400"
                  : "border-rose-500/70 bg-rose-950/60 text-rose-400"
              }`}
            >
              {activeShot.in_bounds ? "IN" : "OUT"}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
