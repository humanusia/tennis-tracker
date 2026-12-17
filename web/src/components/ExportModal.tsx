"use client";

import React, { useEffect, useState } from "react";
import { Clapperboard, Download, Film, Flame, Loader2, Sparkles, Wand2, X, Zap } from "lucide-react";
import { getExportJob, startExportJob } from "@/lib/api";
import type {
  ExportConfig,
  ExportJob,
  MultiPovLayout,
  OverlayOptions,
  WinnerPresentation,
  WinnerStyle,
} from "@/lib/types";
import { WINNER_PRESENTATION_OPTIONS, WINNER_STYLE_OPTIONS } from "./WinnerMode3D";

interface ExportModalProps {
  projectId: string;
  defaultLayout: MultiPovLayout;
  defaultOverlays: OverlayOptions;
  defaultAutoTrim: boolean;
  defaultTrimStartS: number;
  defaultTrimEndS: number;
  defaultWinnerPresentation?: WinnerPresentation;
  onWinnerPresentationChange?: (mode: WinnerPresentation) => void;
  defaultWinnerStyle?: WinnerStyle;
  onWinnerStyleChange?: (style: WinnerStyle) => void;
  durationS: number;
  onClose: () => void;
}

const LAYOUT_OPTIONS: Array<{ id: MultiPovLayout; label: string; desc: string }> = [
  {
    id: "broadcast_3panel",
    label: "3-Panel Broadcast",
    desc: "Main video + Top View + Side View + Telemetry HUD",
  },
  {
    id: "pip_overlay",
    label: "PiP Overlay",
    desc: "Full-frame video with floating Top & Side cards",
  },
  {
    id: "split_analytical",
    label: "Split Analytical",
    desc: "56% Video left + 44% stacked Top & Side right",
  },
  {
    id: "dual_tactical",
    label: "Dual Tactical (2D/3D)",
    desc: "Hawkeye Top View + Side Elevation + Speed HUD",
  },
  {
    id: "vertical_reel",
    label: "9:16 Social Reel",
    desc: "Vertical mobile format with Top & Side below",
  },
];

export function ExportModal({
  projectId,
  defaultLayout,
  defaultOverlays,
  defaultAutoTrim,
  defaultTrimStartS,
  defaultTrimEndS,
  defaultWinnerPresentation = "replay_cut",
  onWinnerPresentationChange,
  defaultWinnerStyle = "spider_verse",
  onWinnerStyleChange,
  durationS,
  onClose,
}: ExportModalProps) {
  const [layout, setLayout] = useState<MultiPovLayout>(defaultLayout);
  const [resolution, setResolution] = useState<"720p" | "1080p">("720p");
  const [autoTrim, setAutoTrim] = useState<boolean>(defaultAutoTrim);
  const [enableWinnerMode, setEnableWinnerMode] = useState<boolean>(true);
  const [winnerPresentation, setWinnerPresentation] = useState<WinnerPresentation>(
    defaultWinnerPresentation
  );
  const [winnerStyle, setWinnerStyle] = useState<WinnerStyle>(defaultWinnerStyle);
  const [speed, setSpeed] = useState<number>(1.0);
  const [useCustomTrim, setUseCustomTrim] = useState<boolean>(
    defaultTrimStartS > 0.05 || defaultTrimEndS < durationS - 0.05
  );
  const [job, setJob] = useState<ExportJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!job || job.status === "completed" || job.status === "failed") return;
    const timer = setInterval(async () => {
      try {
        const updated = await getExportJob(job.id);
        setJob(updated);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to poll export");
      }
    }, 800);
    return () => clearInterval(timer);
  }, [job]);

  const handleStartExport = async () => {
    setSubmitting(true);
    setError(null);
    const config: ExportConfig = {
      layout,
      resolution,
      auto_trim_rallies: autoTrim,
      enable_winner_mode: enableWinnerMode,
      winner_presentation: winnerPresentation,
      winner_style: winnerStyle,
      playback_speed: speed,
      start_time_s: useCustomTrim ? defaultTrimStartS : null,
      end_time_s: useCustomTrim ? defaultTrimEndS : null,
      overlays: defaultOverlays,
    };
    try {
      const created = await startExportJob(projectId, config);
      setJob(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="max-h-[92vh] w-full max-w-xl overflow-y-auto rounded-2xl border border-slate-700 bg-[#0b1322] p-5 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <Film className="h-5 w-5 text-lime-400" />
            <h2 className="text-base font-bold text-slate-100">
              Export Multi-POV MP4 Video
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-4 space-y-4 text-xs">
          {/* Layout Picker */}
          <div className="space-y-1.5">
            <div className="font-semibold uppercase tracking-wider text-slate-400">
              Multi-POV Layout Preset
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {LAYOUT_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setLayout(opt.id)}
                  className={`rounded-xl border p-2.5 text-left transition ${
                    layout === opt.id
                      ? "border-lime-400 bg-lime-400/10"
                      : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                  }`}
                >
                  <div className="font-bold text-slate-100">{opt.label}</div>
                  <div className="mt-0.5 text-[11px] text-slate-400">
                    {opt.desc}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Options Row */}
          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="font-semibold uppercase tracking-wider text-slate-400">
                Resolution
              </span>
              <select
                value={resolution}
                onChange={(e) => setResolution(e.target.value as "720p" | "1080p")}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
              >
                <option value="720p">720p HD (Fast)</option>
                <option value="1080p">1080p Full HD</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-semibold uppercase tracking-wider text-slate-400">
                Playback Speed
              </span>
              <select
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
              >
                <option value={0.5}>0.5x Slow-Motion</option>
                <option value={0.75}>0.75x Analytical</option>
                <option value={1.0}>1.0x Real-Time</option>
                <option value={1.5}>1.5x Fast</option>
              </select>
            </label>
          </div>

          <div className="flex flex-wrap gap-4 rounded-xl border border-slate-800 bg-slate-950/60 p-3">
            <label className="inline-flex items-center gap-2 text-slate-200">
              <input
                type="checkbox"
                checked={autoTrim}
                onChange={(e) => setAutoTrim(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900"
              />
              Auto-Trim Dead Time (Rallies Only)
            </label>
            <label className="inline-flex items-center gap-2 text-amber-300 font-semibold">
              <input
                type="checkbox"
                checked={enableWinnerMode}
                onChange={(e) => setEnableWinnerMode(e.target.checked)}
                className="rounded border-amber-500/60 bg-slate-900"
              />
              Enable Winner Scene FX 🏆
            </label>
            <label className="inline-flex items-center gap-2 text-slate-200">
              <input
                type="checkbox"
                checked={useCustomTrim}
                onChange={(e) => setUseCustomTrim(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900"
              />
              Use Cropped Clip ({defaultTrimStartS.toFixed(1)}s–{defaultTrimEndS.toFixed(1)}s •{" "}
              {Math.max(0, defaultTrimEndS - defaultTrimStartS).toFixed(1)}s)
            </label>
          </div>

          {enableWinnerMode && (
            <div className="space-y-3 rounded-xl border border-amber-500/25 bg-amber-500/[0.03] p-3">
              <div className="space-y-1.5">
                <div className="font-semibold uppercase tracking-wider text-amber-300/90">
                  Winner Scene Type (2 Pilihan Mode)
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {WINNER_PRESENTATION_OPTIONS.map((opt) => {
                    const active = winnerPresentation === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setWinnerPresentation(opt.id);
                          onWinnerPresentationChange?.(opt.id);
                        }}
                        className={`rounded-xl border p-2.5 text-left transition ${
                          active
                            ? "border-amber-400 bg-amber-400/15"
                            : "border-slate-800 bg-slate-950/80 hover:border-slate-700"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="flex items-center gap-1.5 font-bold text-slate-100">
                            {opt.id === "replay_cut" ? (
                              <Clapperboard className="h-3.5 w-3.5 text-amber-300" />
                            ) : (
                              <Wand2 className="h-3.5 w-3.5 text-cyan-300" />
                            )}
                            {opt.label}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[10px] font-semibold text-amber-300/80">
                          {opt.badge}
                        </div>
                        <div className="mt-1 text-[10px] leading-snug text-slate-400">
                          {opt.desc}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="font-semibold uppercase tracking-wider text-amber-300/90">
                  Winner Animation Style
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                  {WINNER_STYLE_OPTIONS.map((opt) => {
                    const active = winnerStyle === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setWinnerStyle(opt.id);
                          onWinnerStyleChange?.(opt.id);
                        }}
                        className={`rounded-xl border p-2.5 text-left transition ${
                          active
                            ? "border-amber-400 bg-amber-400/15"
                            : "border-slate-800 bg-slate-950/80 hover:border-slate-700"
                        }`}
                      >
                        <div className="flex items-center gap-1.5 font-bold text-slate-100">
                          {opt.id === "spider_verse" ? (
                            <Sparkles className="h-3.5 w-3.5 text-cyan-300" />
                          ) : opt.id === "neon_broadcast" ? (
                            <Zap className="h-3.5 w-3.5 text-lime-300" />
                          ) : (
                            <Flame className="h-3.5 w-3.5 text-orange-400" />
                          )}
                          <span>{opt.label}</span>
                        </div>
                        <div className="mt-1 text-[10px] leading-snug text-slate-400">
                          {opt.desc}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-950/50 p-2.5 text-rose-300">
              {error}
            </div>
          )}

          {/* Progress & Result Preview */}
          {job && (
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950 p-3.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-200">
                  {job.status === "completed"
                    ? "Render Complete!"
                    : job.status === "failed"
                    ? "Render Failed"
                    : "Rendering Multi-POV Video..."}
                </span>
                <span className="font-mono font-bold text-lime-300">
                  {job.progress}%
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-lime-400 transition-all duration-300"
                  style={{ width: `${job.progress}%` }}
                />
              </div>

              {job.status === "failed" && job.error_message && (
                <p className="text-rose-400">{job.error_message}</p>
              )}

              {job.status === "completed" && job.download_url && (
                <div className="space-y-2.5 pt-1">
                  <video
                    src={job.download_url}
                    controls
                    className="max-h-60 w-full rounded-lg border border-slate-800 bg-black"
                  />
                  <a
                    href={job.download_url}
                    download={job.output_filename || "courtvision-multipov.mp4"}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-lime-400 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-lime-300"
                  >
                    <Download className="h-4 w-4" />
                    Download Exported MP4
                  </a>
                </div>
              )}
            </div>
          )}

          {/* Footer CTA */}
          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 font-semibold text-slate-300 hover:bg-slate-800"
            >
              Close
            </button>
            <button
              type="button"
              disabled={
                submitting ||
                (job !== null &&
                  (job.status === "queued" || job.status === "rendering"))
              }
              onClick={handleStartExport}
              className="inline-flex items-center gap-2 rounded-lg bg-lime-400 px-4 py-2 font-bold text-slate-950 hover:bg-lime-300 disabled:opacity-50"
            >
              {submitting ||
              (job && (job.status === "queued" || job.status === "rendering")) ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> Rendering...
                </>
              ) : (
                <>
                  <Film className="h-4 w-4" /> Start MP4 Render
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
