"use client";

import React, { useCallback, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  GripHorizontal,
  Pause,
  Play,
  RotateCcw,
  Scissors,
  Sparkles,
  Trophy,
} from "lucide-react";
import { SHOT_COLORS, SHOT_LABELS } from "@/lib/courtMath";
import type { RallySegment, ShotEvent } from "@/lib/types";

interface TimelineEditorProps {
  durationS: number;
  fps: number;
  currentTimeS: number;
  isPlaying: boolean;
  playbackRate: number;
  autoTrimRallies: boolean;
  trimStartS: number;
  trimEndS: number;
  shots: ShotEvent[];
  rallies: RallySegment[];
  selectedShotId: string | null;
  onTogglePlay: () => void;
  onSeek: (t: number) => void;
  onStepFrame: (delta: number) => void;
  onPlaybackRateChange: (rate: number) => void;
  onAutoTrimChange: (enabled: boolean) => void;
  onTrimRangeChange: (startS: number, endS: number) => void;
  onSelectShot: (shot: ShotEvent) => void;
}

type DragMode = "scrub" | "left" | "right" | "window" | null;

const MIN_CLIP_S = 0.35;

export function TimelineEditor({
  durationS,
  fps,
  currentTimeS,
  isPlaying,
  playbackRate,
  autoTrimRallies,
  trimStartS,
  trimEndS,
  shots,
  rallies,
  selectedShotId,
  onTogglePlay,
  onSeek,
  onStepFrame,
  onPlaybackRateChange,
  onAutoTrimChange,
  onTrimRangeChange,
  onSelectShot,
}: TimelineEditorProps) {
  const safeDur = Math.max(0.1, durationS);
  const clampedStart = Math.max(0, Math.min(safeDur - MIN_CLIP_S, trimStartS));
  const clampedEnd = Math.max(
    Math.min(safeDur, clampedStart + MIN_CLIP_S),
    Math.min(safeDur, trimEndS)
  );
  const clipDur = Math.max(0, clampedEnd - clampedStart);
  const isCropped = clampedStart > 0.05 || clampedEnd < safeDur - 0.05;

  const trackRef = useRef<HTMLDivElement | null>(null);
  const [dragMode, setDragMode] = useState<DragMode>(null);
  const windowDragRef = useRef<{ anchorTimeS: number; origStart: number; origEnd: number }>({
    anchorTimeS: 0,
    origStart: 0,
    origEnd: safeDur,
  });

  const clientXToTime = useCallback(
    (clientX: number): number => {
      const el = trackRef.current;
      if (!el) return 0;
      const rect = el.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      return ratio * safeDur;
    },
    [safeDur]
  );

  const beginDrag = (mode: Exclude<DragMode, null>, e: React.PointerEvent) => {
    e.stopPropagation();
    const t = clientXToTime(e.clientX);
    setDragMode(mode);
    trackRef.current?.setPointerCapture?.(e.pointerId);

    if (mode === "window") {
      windowDragRef.current = {
        anchorTimeS: t,
        origStart: clampedStart,
        origEnd: clampedEnd,
      };
    } else if (mode === "left") {
      const ns = Math.max(0, Math.min(clampedEnd - MIN_CLIP_S, t));
      onTrimRangeChange(ns, clampedEnd);
      onSeek(ns);
    } else if (mode === "right") {
      const ne = Math.min(safeDur, Math.max(clampedStart + MIN_CLIP_S, t));
      onTrimRangeChange(clampedStart, ne);
      onSeek(ne);
    } else if (mode === "scrub") {
      onSeek(t);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragMode) return;
    const t = clientXToTime(e.clientX);

    if (dragMode === "scrub") {
      onSeek(t);
    } else if (dragMode === "left") {
      const ns = Math.max(0, Math.min(clampedEnd - MIN_CLIP_S, t));
      onTrimRangeChange(Number(ns.toFixed(2)), clampedEnd);
      onSeek(ns);
    } else if (dragMode === "right") {
      const ne = Math.min(safeDur, Math.max(clampedStart + MIN_CLIP_S, t));
      onTrimRangeChange(clampedStart, Number(ne.toFixed(2)));
      onSeek(ne);
    } else if (dragMode === "window") {
      const { anchorTimeS, origStart, origEnd } = windowDragRef.current;
      const span = origEnd - origStart;
      const delta = t - anchorTimeS;
      let ns = origStart + delta;
      if (ns < 0) ns = 0;
      if (ns + span > safeDur) ns = Math.max(0, safeDur - span);
      const ne = Math.min(safeDur, ns + span);
      onTrimRangeChange(Number(ns.toFixed(2)), Number(ne.toFixed(2)));
      onSeek(ns);
    }
  };

  const endDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragMode) return;
    if (trackRef.current?.hasPointerCapture?.(e.pointerId)) {
      trackRef.current.releasePointerCapture(e.pointerId);
    }
    setDragMode(null);
  };

  const snapToActiveRally = () => {
    if (!rallies.length) return;
    const inside = rallies.find(
      (r) => currentTimeS >= r.start_time_s - 0.5 && currentTimeS <= r.end_time_s + 0.5
    );
    const target =
      inside ||
      rallies.reduce((best, r) => {
        const dBest = Math.abs((best.start_time_s + best.end_time_s) * 0.5 - currentTimeS);
        const dCur = Math.abs((r.start_time_s + r.end_time_s) * 0.5 - currentTimeS);
        return dCur < dBest ? r : best;
      }, rallies[0]);

    const ns = Math.max(0, target.start_time_s);
    const ne = Math.min(safeDur, Math.max(ns + MIN_CLIP_S, target.end_time_s));
    onTrimRangeChange(Number(ns.toFixed(2)), Number(ne.toFixed(2)));
    onSeek(ns);
  };

  const leftPct = (clampedStart / safeDur) * 100;
  const rightPct = (clampedEnd / safeDur) * 100;
  const widthPct = Math.max(0.5, rightPct - leftPct);
  const playheadPct = Math.max(0, Math.min(100, (currentTimeS / safeDur) * 100));

  return (
    <div className="space-y-3 rounded-xl border border-slate-800 bg-[#0b1322] p-3.5 select-none">
      {/* Transport + Speed + Auto-Trim Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onStepFrame(-1)}
            title="Previous frame (-1f)"
            className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-200 hover:bg-slate-800"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onTogglePlay}
            className="inline-flex items-center gap-1.5 rounded-lg bg-lime-400 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-lime-300"
          >
            {isPlaying ? (
              <>
                <Pause className="h-3.5 w-3.5" /> Pause
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" /> Play
              </>
            )}
          </button>
          <button
            type="button"
            onClick={() => onStepFrame(1)}
            title="Next frame (+1f)"
            className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-200 hover:bg-slate-800"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
          <span className="ml-2 text-xs font-medium text-slate-300 tabular-nums">
            {currentTimeS.toFixed(2)}s / {safeDur.toFixed(2)}s
            <span className="ml-2 text-slate-500">
              (f#{Math.round(currentTimeS * fps)})
            </span>
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Playback Rate */}
          <div className="flex items-center rounded-lg border border-slate-800 bg-slate-950 p-0.5">
            {[0.25, 0.5, 1.0, 1.5].map((rate) => (
              <button
                key={rate}
                type="button"
                onClick={() => onPlaybackRateChange(rate)}
                className={`rounded-md px-2 py-1 text-[11px] font-semibold tabular-nums transition ${
                  Math.abs(playbackRate - rate) < 0.01
                    ? "bg-slate-800 text-lime-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {rate}x
              </button>
            ))}
          </div>

          {/* Auto-Trim Dead Time */}
          <button
            type="button"
            onClick={() => onAutoTrimChange(!autoTrimRallies)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
              autoTrimRallies
                ? "border-lime-400/60 bg-lime-400/15 text-lime-300"
                : "border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Auto-Trim Rallies ({rallies.length})
          </button>
        </div>
      </div>

      {/* Interactive Scrubber + Draggable Video Crop Range Bar */}
      <div className="space-y-2">
        {/* Live Crop Window Status Banner */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-bold tabular-nums ${
                isCropped
                  ? "border-lime-400/50 bg-lime-400/15 text-lime-300"
                  : "border-slate-700 bg-slate-900/90 text-slate-300"
              }`}
            >
              <Scissors className="h-3 w-3" />
              {isCropped ? "VIDEO CROP AKTIF:" : "CROP RANGE:"}{" "}
              {clampedStart.toFixed(1)}s — {clampedEnd.toFixed(1)}s
              <span className="text-slate-400">({clipDur.toFixed(1)}s)</span>
            </span>
            <span className="hidden text-slate-500 sm:inline">
              Geser bar hijau kiri/kanan untuk potong video yang mau diambil
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                const ns = Math.max(0, Math.min(clampedEnd - MIN_CLIP_S, currentTimeS));
                onTrimRangeChange(Number(ns.toFixed(2)), clampedEnd);
              }}
              className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-semibold text-slate-200 hover:border-lime-400/60 hover:text-lime-300"
            >
              [ Set Start
            </button>
            <button
              type="button"
              onClick={() => {
                const ne = Math.min(safeDur, Math.max(clampedStart + MIN_CLIP_S, currentTimeS));
                onTrimRangeChange(clampedStart, Number(ne.toFixed(2)));
              }}
              className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-semibold text-slate-200 hover:border-lime-400/60 hover:text-lime-300"
            >
              Set End ]
            </button>
            {rallies.length > 0 && (
              <button
                type="button"
                onClick={snapToActiveRally}
                className="rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 text-[10px] font-semibold text-sky-300 hover:bg-sky-500/20"
              >
                Crop Rally Ini
              </button>
            )}
            {isCropped && (
              <button
                type="button"
                onClick={() => onTrimRangeChange(0, safeDur)}
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-semibold text-amber-300 hover:bg-slate-800"
              >
                <RotateCcw className="h-2.5 w-2.5" />
                Reset
              </button>
            )}
          </div>
        </div>

        {/* Main Draggable Timeline + Crop Handle Bar */}
        <div
          ref={trackRef}
          onPointerDown={(e) => beginDrag("scrub", e)}
          onPointerMove={handlePointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className="relative h-16 w-full cursor-pointer touch-none rounded-lg border border-slate-800 bg-slate-950"
        >
          {/* Dimmed Excluded Regions outside [trimStartS .. trimEndS] */}
          {leftPct > 0.1 && (
            <div
              className="pointer-events-none absolute inset-y-0 left-0 rounded-l-lg bg-slate-950/80"
              style={{
                width: `${leftPct}%`,
                backgroundImage:
                  "repeating-linear-gradient(-45deg, rgba(15,23,42,0.5) 0 6px, rgba(30,41,59,0.55) 6px 12px)",
              }}
            />
          )}
          {rightPct < 99.9 && (
            <div
              className="pointer-events-none absolute inset-y-0 right-0 rounded-r-lg bg-slate-950/80"
              style={{
                width: `${100 - rightPct}%`,
                backgroundImage:
                  "repeating-linear-gradient(-45deg, rgba(15,23,42,0.5) 0 6px, rgba(30,41,59,0.55) 6px 12px)",
              }}
            />
          )}

          {/* Rally Segments */}
          {rallies.map((r) => {
            const left = (r.start_time_s / safeDur) * 100;
            const width = ((r.end_time_s - r.start_time_s) / safeDur) * 100;
            return (
              <div
                key={r.id}
                title={`Rally #${r.index} (${r.shot_count} shots, max ${r.max_speed_kmh} km/h)`}
                className="pointer-events-none absolute top-3.5 h-4 rounded border border-sky-400/35 bg-sky-400/15"
                style={{ left: `${left}%`, width: `${Math.max(1.0, width)}%` }}
              >
                <span className="px-1 text-[9px] font-bold text-sky-300">
                  R{r.index}
                </span>
              </div>
            );
          })}

          {/* Shot Markers + Winner Crown Indicators */}
          {shots.map((s) => {
            const left = (s.hit_time_s / safeDur) * 100;
            const col = SHOT_COLORS[s.shot_type] || "#94a3b8";
            const isSel = selectedShotId === s.id;
            return (
              <button
                key={s.id}
                type="button"
                onPointerDown={(e) => e.stopPropagation()}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectShot(s);
                }}
                title={`#${s.index} ${SHOT_LABELS[s.shot_type]} • ${s.speed_kmh} km/h${
                  s.is_winner ? " • WINNER" : ""
                }`}
                style={{ left: `${left}%`, backgroundColor: col }}
                className={`absolute bottom-2 z-10 h-5 w-2 -translate-x-1/2 rounded-sm transition hover:scale-125 ${
                  isSel ? "scale-125 ring-2 ring-white" : "opacity-90"
                }`}
              >
                {s.is_winner && (
                  <Trophy className="absolute -top-3.5 left-1/2 h-3 w-3 -translate-x-1/2 text-amber-400 drop-shadow" />
                )}
              </button>
            );
          })}

          {/* Draggable Selected Crop Window Frame (Top + Bottom Lime Rails + Window Pan Bar) */}
          <div
            className="pointer-events-none absolute inset-y-0 z-20 rounded border-y-2 border-lime-400/90 bg-lime-400/[0.05] shadow-[inset_0_0_16px_rgba(190,242,100,0.08)]"
            style={{
              left: `${leftPct}%`,
              width: `${widthPct}%`,
            }}
          >
            {/* Center-Top Draggable Bar to slide whole cropped clip left/right */}
            {widthPct > 8 && (
              <div
                onPointerDown={(e) => beginDrag("window", e)}
                title="Geser seluruh area crop ke kiri/kanan"
                className="pointer-events-auto absolute -top-2.5 left-1/2 flex -translate-x-1/2 cursor-grab items-center gap-1 rounded-full border border-lime-400 bg-slate-950 px-2 py-0.5 text-[9px] font-extrabold text-lime-300 shadow-lg hover:bg-slate-900 active:cursor-grabbing"
              >
                <GripHorizontal className="h-3 w-3" />
                <span className="tabular-nums">{clipDur.toFixed(1)}s</span>
              </div>
            )}
          </div>

          {/* Left Draggable Crop Handle (Trim In) */}
          <div
            onPointerDown={(e) => beginDrag("left", e)}
            title="Geser batas awal video (Crop Start)"
            style={{ left: `${leftPct}%` }}
            className={`absolute inset-y-0 z-30 flex w-4 -translate-x-1/2 cursor-ew-resize items-center justify-center rounded-l-md border border-lime-300 bg-lime-400 shadow-[0_0_12px_rgba(190,242,100,0.65)] transition-transform ${
              dragMode === "left" ? "scale-y-105 bg-amber-300" : "hover:bg-lime-300"
            }`}
          >
            <div className="flex gap-0.5">
              <span className="h-5 w-0.5 rounded-full bg-slate-950/70" />
              <span className="h-5 w-0.5 rounded-full bg-slate-950/70" />
            </div>
            {dragMode === "left" && (
              <span className="pointer-events-none absolute -top-7 left-1/2 -translate-x-1/2 whitespace-nowrap rounded bg-amber-400 px-1.5 py-0.5 font-mono text-[10px] font-black text-slate-950 shadow">
                IN {clampedStart.toFixed(2)}s
              </span>
            )}
          </div>

          {/* Right Draggable Crop Handle (Trim Out) */}
          <div
            onPointerDown={(e) => beginDrag("right", e)}
            title="Geser batas akhir video (Crop End)"
            style={{ left: `${rightPct}%` }}
            className={`absolute inset-y-0 z-30 flex w-4 -translate-x-1/2 cursor-ew-resize items-center justify-center rounded-r-md border border-lime-300 bg-lime-400 shadow-[0_0_12px_rgba(190,242,100,0.65)] transition-transform ${
              dragMode === "right" ? "scale-y-105 bg-amber-300" : "hover:bg-lime-300"
            }`}
          >
            <div className="flex gap-0.5">
              <span className="h-5 w-0.5 rounded-full bg-slate-950/70" />
              <span className="h-5 w-0.5 rounded-full bg-slate-950/70" />
            </div>
            {dragMode === "right" && (
              <span className="pointer-events-none absolute -top-7 left-1/2 -translate-x-1/2 whitespace-nowrap rounded bg-amber-400 px-1.5 py-0.5 font-mono text-[10px] font-black text-slate-950 shadow">
                OUT {clampedEnd.toFixed(2)}s
              </span>
            )}
          </div>

          {/* Playhead Needle */}
          <div
            className="pointer-events-none absolute inset-y-0 z-20 w-0.5 bg-white shadow-[0_0_10px_rgba(255,255,255,0.95)]"
            style={{ left: `${playheadPct}%` }}
          >
            <div className="absolute -top-1 left-1/2 h-2.5 w-2.5 -translate-x-1/2 rotate-45 rounded-[2px] bg-white shadow" />
          </div>
        </div>

        {/* Fine Numeric Crop Sync + Shot Color Legend */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-0.5 text-[11px] text-slate-400">
          <div className="flex flex-wrap items-center gap-2">
            <span>Start:</span>
            <input
              type="number"
              min={0}
              max={Math.max(0, clampedEnd - MIN_CLIP_S)}
              step={0.1}
              value={Number(clampedStart.toFixed(1))}
              onChange={(e) => {
                const ns = Math.max(
                  0,
                  Math.min(clampedEnd - MIN_CLIP_S, Number(e.target.value) || 0)
                );
                onTrimRangeChange(ns, clampedEnd);
                onSeek(ns);
              }}
              className="w-16 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-xs text-slate-200 tabular-nums"
            />
            <span>s</span>
            <span className="ml-1">End:</span>
            <input
              type="number"
              min={Math.min(safeDur, clampedStart + MIN_CLIP_S)}
              max={safeDur}
              step={0.1}
              value={Number(clampedEnd.toFixed(1))}
              onChange={(e) => {
                const ne = Math.min(
                  safeDur,
                  Math.max(clampedStart + MIN_CLIP_S, Number(e.target.value) || safeDur)
                );
                onTrimRangeChange(clampedStart, ne);
                onSeek(ne);
              }}
              className="w-16 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-xs text-slate-200 tabular-nums"
            />
            <span>s</span>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-[11px]">
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-amber-400" /> Serve
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-sky-400" /> Forehand
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-violet-400" /> Backhand
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-rose-400" /> Volley
            </span>
            <span className="inline-flex items-center gap-1 text-amber-300 font-semibold">
              <Trophy className="h-3 w-3" /> Winner Shot
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
