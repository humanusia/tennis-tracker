"use client";

import React from "react";
import { SHOT_COLORS, SHOT_LABELS } from "@/lib/courtMath";
import type { MatchStats } from "@/lib/types";

interface MatchStatsPanelProps {
  stats: MatchStats;
}

export function MatchStatsPanel({ stats }: MatchStatsPanelProps) {
  const totalCalls = stats.in_count + stats.out_count;
  const inRate = totalCalls > 0 ? Math.round((stats.in_count / totalCalls) * 100) : 0;

  return (
    <div className="space-y-4 rounded-xl border border-slate-800 bg-[#0b1322] p-3.5">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
          Match Analytics
        </h3>
        <span className="text-[11px] text-slate-400 tabular-nums">
          Active {stats.active_play_s.toFixed(1)}s / {stats.total_duration_s.toFixed(1)}s
        </span>
      </div>

      {/* KPI Grid (2x2 so narrow right sidebar never cramps or wraps) */}
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-[10px] uppercase text-slate-400">Top Speed</div>
          <div className="mt-0.5 text-lg font-black text-lime-300 tabular-nums">
            {stats.max_speed_kmh.toFixed(0)} <span className="text-[10px] font-semibold">km/h</span>
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-[10px] uppercase text-slate-400">Avg Speed</div>
          <div className="mt-0.5 text-lg font-black text-sky-300 tabular-nums">
            {stats.avg_speed_kmh.toFixed(0)} <span className="text-[10px] font-semibold">km/h</span>
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-[10px] uppercase text-slate-400">Shots / Rallies</div>
          <div className="mt-0.5 text-lg font-black text-slate-100 tabular-nums">
            {stats.total_shots} <span className="text-xs font-semibold text-slate-400">/ {stats.total_rallies}</span>
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-[10px] uppercase text-slate-400">In Bounds</div>
          <div className="mt-0.5 text-lg font-black text-emerald-400 tabular-nums">
            {totalCalls > 0 ? `${inRate}%` : "—"}
          </div>
        </div>
      </div>

      {/* Shot Breakdown Bars */}
      <div className="space-y-2">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Shot Type Breakdown
        </div>
        {stats.shot_breakdown.length === 0 ? (
          <div className="text-xs text-slate-500">No shot data recorded.</div>
        ) : (
          <div className="space-y-1.5">
            {stats.shot_breakdown.map((row) => {
              const pct =
                stats.total_shots > 0
                  ? Math.round((row.count / stats.total_shots) * 100)
                  : 0;
              const col = SHOT_COLORS[row.shot_type] || "#94a3b8";
              return (
                <div key={row.shot_type} className="space-y-1 text-xs">
                  <div className="flex items-center justify-between tabular-nums">
                    <span className="font-semibold" style={{ color: col }}>
                      {SHOT_LABELS[row.shot_type]} ({row.count})
                    </span>
                    <span className="text-slate-300">
                      avg {row.avg_speed_kmh.toFixed(0)} • max{" "}
                      {row.max_speed_kmh.toFixed(0)} km/h
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
                    <div
                      className="h-full rounded-full"
                      style={{ width: `${pct}%`, backgroundColor: col }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Near vs Far Summary */}
      <div className="grid grid-cols-2 gap-2 border-t border-slate-800 pt-2.5 text-xs tabular-nums">
        <div className="rounded-lg bg-slate-950/60 p-2">
          <div className="font-bold text-sky-400">NEAR PLAYER</div>
          <div className="text-slate-300">
            {stats.near_player.shot_count} shots • max{" "}
            {stats.near_player.max_speed_kmh.toFixed(0)} km/h
          </div>
        </div>
        <div className="rounded-lg bg-slate-950/60 p-2">
          <div className="font-bold text-rose-400">FAR PLAYER</div>
          <div className="text-slate-300">
            {stats.far_player.shot_count} shots • max{" "}
            {stats.far_player.max_speed_kmh.toFixed(0)} km/h
          </div>
        </div>
      </div>
    </div>
  );
}
