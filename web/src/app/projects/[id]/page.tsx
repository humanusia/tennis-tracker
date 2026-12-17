"use client";

import React, { use, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  Clapperboard,
  Compass,
  Film,
  Layers,
  Loader2,
  RefreshCw,
  SlidersHorizontal,
  Trophy,
  Wand2,
} from "lucide-react";
import { ExportModal } from "@/components/ExportModal";
import { MatchStatsPanel } from "@/components/MatchStatsPanel";
import { MultiPovStage } from "@/components/MultiPovStage";
import { ShotInspector } from "@/components/ShotInspector";
import { TimelineEditor } from "@/components/TimelineEditor";
import { WINNER_STYLE_OPTIONS, WinnerMode3D } from "@/components/WinnerMode3D";
import {
  analyzeProject,
  autoCalibrateProject,
  createManualShot,
  deleteShot,
  getProjectDetail,
  pinBallPoint,
  updateCalibration,
  updateShot,
} from "@/lib/api";
import {
  findActiveShotAtTime,
  interpolateBallAtTime,
} from "@/lib/courtMath";
import type {
  CourtCorners,
  MultiPovLayout,
  OverlayOptions,
  PlayerSide,
  Project,
  ProjectAnalysis,
  ShotEvent,
  ShotType,
  SpinType,
  WinnerPresentation,
  WinnerStyle,
} from "@/lib/types";

const DEFAULT_OVERLAYS: OverlayOptions = {
  show_top_view: true,
  show_side_view: true,
  show_ar_court: true,
  show_ball_trail: true,
  trail_color_mode: "yellow",
  trail_length_frames: 16,
  show_speed_kmh: true,
  show_shot_type: true,
  show_net_clearance: true,
  show_bounce_markers: true,
  show_player_boxes: false,
  show_scoreboard: true,
};

const LAYOUT_LABELS: Array<{ id: MultiPovLayout; label: string }> = [
  { id: "broadcast_3panel", label: "3-Panel" },
  { id: "pip_overlay", label: "PiP" },
  { id: "split_analytical", label: "Split" },
  { id: "dual_tactical", label: "2D/3D Only" },
  { id: "vertical_reel", label: "9:16 Reel" },
];

export default function ProjectStudioPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = use(params);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const [project, setProject] = useState<Project | null>(null);
  const [analysis, setAnalysis] = useState<ProjectAnalysis | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Playback & Editor state
  const [currentTimeS, setCurrentTimeS] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [layout, setLayout] = useState<MultiPovLayout>("broadcast_3panel");
  const [overlays, setOverlays] = useState<OverlayOptions>(DEFAULT_OVERLAYS);
  const [showOverlayMenu, setShowOverlayMenu] = useState(false);

  const [autoTrimRallies, setAutoTrimRallies] = useState(false);
  const [trimStartS, setTrimStartS] = useState(0);
  const [trimEndS, setTrimEndS] = useState(14);

  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [rightTab, setRightTab] = useState<"shots" | "stats">("shots");
  const [calibrationMode, setCalibrationMode] = useState(false);
  const [ballPinMode, setBallPinMode] = useState(false);
  const [showExportModal, setShowExportModal] = useState(false);
  const [winnerModeEnabled, setWinnerModeEnabled] = useState(true);
  const [winnerPresentation, setWinnerPresentation] =
    useState<WinnerPresentation>("replay_cut");
  const [winnerStyle, setWinnerStyle] = useState<WinnerStyle>("spider_verse");
  const [winnerReplayShot, setWinnerReplayShot] = useState<ShotEvent | null>(null);
  const [winnerAutoTriggered, setWinnerAutoTriggered] = useState(false);
  const triggeredWinnerIdsRef = useRef<Set<string>>(new Set());
  const prevTickTimeRef = useRef<number>(0);

  const loadProject = useCallback(async () => {
    try {
      const detail = await getProjectDetail(id);
      setProject(detail.project);
      setAnalysis(detail.analysis || null);
      setTrimEndS(detail.project.duration_s || 14);
      if (detail.analysis?.shots?.length && !selectedShotId) {
        setSelectedShotId(detail.analysis.shots[0].id);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load project");
    } finally {
      setLoading(false);
    }
  }, [id, selectedShotId]);

  useEffect(() => {
    loadProject();
  }, [loadProject]);

  // Poll while analyzing
  useEffect(() => {
    if (!project || project.status !== "analyzing") return;
    const timer = setInterval(async () => {
      try {
        const detail = await getProjectDetail(id);
        setProject(detail.project);
        if (detail.analysis) {
          setAnalysis(detail.analysis);
        }
      } catch {
        // ignore transient poll error
      }
    }, 900);
    return () => clearInterval(timer);
  }, [project, id]);

  // Smooth 60fps requestAnimationFrame clock sync during playback + Auto-Trim + Auto Winner Fatality Trigger
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    if (videoRef.current) {
      prevTickTimeRef.current = videoRef.current.currentTime;
    }

    const tick = () => {
      const vid = videoRef.current;
      if (vid) {
        const t = vid.currentTime;
        const prevT = prevTickTimeRef.current;
        prevTickTimeRef.current = t;
        setCurrentTimeS(t);

        // Auto-Trigger Winner Replay modal ONLY in Mode 1 ("replay_cut");
        // in Mode 2 ("seamless_fx"), playback continues unbroken as 1 scene with live in-video FX!
        if (
          winnerModeEnabled &&
          winnerPresentation === "replay_cut" &&
          !winnerReplayShot &&
          analysis?.shots?.length
        ) {
          const inWindowWinners = analysis.shots.filter(
            (s) =>
              s.is_winner &&
              s.hit_time_s >= trimStartS - 0.25 &&
              s.hit_time_s <= trimEndS + 0.05 &&
              !triggeredWinnerIdsRef.current.has(s.id)
          );
          const crossedWinner = inWindowWinners.find((s) => {
            const triggerT = Math.min(s.end_time_s, trimEndS - 0.05);
            return prevT <= triggerT + 0.04 && t >= triggerT - 0.04;
          });
          if (crossedWinner) {
            triggeredWinnerIdsRef.current.add(crossedWinner.id);
            vid.pause();
            setWinnerAutoTriggered(true);
            setWinnerReplayShot(crossedWinner);
            return;
          }
        }

        // Enforce Trim Out bound (only trigger end-of-clip fallback modal in Mode 1 "replay_cut")
        if (t >= trimEndS - 0.03) {
          if (
            winnerModeEnabled &&
            winnerPresentation === "replay_cut" &&
            !winnerReplayShot &&
            analysis?.shots?.length
          ) {
            const shotsInClip = analysis.shots.filter(
              (s) => s.hit_time_s >= trimStartS - 0.25 && s.hit_time_s <= trimEndS + 0.05
            );
            const anyWinnerAlreadyPlayed = shotsInClip.some((s) =>
              triggeredWinnerIdsRef.current.has(s.id)
            );
            const hasTaggedWinnerInClip = shotsInClip.some((s) => s.is_winner);
            if (!anyWinnerAlreadyPlayed && !hasTaggedWinnerInClip && shotsInClip.length > 0) {
              const closing = shotsInClip[shotsInClip.length - 1];
              triggeredWinnerIdsRef.current.add(closing.id);
              vid.pause();
              setWinnerAutoTriggered(true);
              setWinnerReplayShot(closing);
              return;
            }
          }
          vid.pause();
          vid.currentTime = trimStartS;
          setCurrentTimeS(trimStartS);
          return;
        }

        // Auto-Trim Dead Time during live playback
        if (autoTrimRallies && analysis?.rallies?.length) {
          const inRally = analysis.rallies.some(
            (r) => t >= r.start_time_s - 0.05 && t <= r.end_time_s + 0.02
          );
          if (!inRally) {
            const nextRally = analysis.rallies.find((r) => r.start_time_s > t);
            if (nextRally) {
              vid.currentTime = nextRally.start_time_s;
              setCurrentTimeS(nextRally.start_time_s);
            } else {
              vid.pause();
              return;
            }
          }
        }
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [
    isPlaying,
    autoTrimRallies,
    analysis,
    trimStartS,
    trimEndS,
    winnerModeEnabled,
    winnerPresentation,
    winnerReplayShot,
  ]);

  const seekTo = useCallback((t: number) => {
    const vid = videoRef.current;
    if (vid) {
      vid.currentTime = t;
    }
    prevTickTimeRef.current = t;
    // Allow re-triggering winners that lie after the new seek position
    if (analysis?.shots?.length) {
      for (const s of analysis.shots) {
        if (s.end_time_s > t + 0.15) {
          triggeredWinnerIdsRef.current.delete(s.id);
        }
      }
    }
    setCurrentTimeS(t);
  }, [analysis]);

  const togglePlay = useCallback(() => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      if (vid.currentTime < trimStartS || vid.currentTime >= trimEndS - 0.05) {
        vid.currentTime = trimStartS;
        prevTickTimeRef.current = trimStartS;
        triggeredWinnerIdsRef.current.clear();
      }
      vid.playbackRate = playbackRate;
      vid.play().catch(() => {});
    } else {
      vid.pause();
    }
  }, [playbackRate, trimStartS, trimEndS]);

  const stepFrame = useCallback(
    (delta: number) => {
      const vid = videoRef.current;
      if (!vid || !project) return;
      vid.pause();
      const dt = 1.0 / (project.fps || 30);
      const nextT = Math.max(0, Math.min(project.duration_s, vid.currentTime + delta * dt));
      seekTo(nextT);
    },
    [project, seekTo]
  );

  const handlePlaybackRateChange = (rate: number) => {
    setPlaybackRate(rate);
    if (videoRef.current) {
      videoRef.current.playbackRate = rate;
    }
  };

  const fps = project?.fps || 30;
  const currentFrame = Math.round(currentTimeS * fps);

  const activeShot = useMemo(() => {
    if (!analysis) return null;
    return findActiveShotAtTime(analysis.shots, currentTimeS);
  }, [analysis, currentTimeS]);

  const currentBall = useMemo(() => {
    if (!analysis) return null;
    return interpolateBallAtTime(analysis.ball_track, currentTimeS);
  }, [analysis, currentTimeS]);

  const selectedShot = useMemo(() => {
    if (!analysis) return null;
    return analysis.shots.find((s) => s.id === selectedShotId) || activeShot || analysis.shots[0] || null;
  }, [analysis, selectedShotId, activeShot]);

  const handleSelectShot = (s: ShotEvent) => {
    setSelectedShotId(s.id);
    seekTo(s.hit_time_s);
  };

  const handleReanalyze = async () => {
    if (!project) return;
    setProject({
      ...project,
      status: "analyzing",
      analysis_progress: 1,
      analysis_stage: "Initializing Neural TrackNet + YOLOv8-Pose AI...",
    });
    await analyzeProject(project.id, false);
  };

  const handleSaveCalibration = async (corners: CourtCorners) => {
    if (!project) return;
    const updated = await updateCalibration(project.id, corners, true);
    setAnalysis(updated);
    setCalibrationMode(false);
  };

  const handleUpdateShot = async (
    shotId: string,
    patch: {
      shot_type?: ShotType;
      speed_kmh?: number;
      player?: PlayerSide;
      spin?: SpinType;
      in_bounds?: boolean;
      is_winner?: boolean;
    }
  ) => {
    if (!project) return;
    const updated = await updateShot(project.id, shotId, patch);
    setAnalysis(updated);
  };

  const handleCreateShot = async (payload: {
    hit_frame: number;
    end_frame: number;
    player: PlayerSide;
    shot_type: ShotType;
    spin: SpinType;
    speed_kmh: number;
    in_bounds: boolean;
    is_winner?: boolean;
  }) => {
    if (!project) return;
    const updated = await createManualShot(project.id, payload);
    setAnalysis(updated);
  };

  const handleDeleteShot = async (shotId: string) => {
    if (!project) return;
    const updated = await deleteShot(project.id, shotId);
    setAnalysis(updated);
    if (selectedShotId === shotId) {
      setSelectedShotId(updated.shots[0]?.id || null);
    }
  };

  const handlePinBall = async (frameIdx: number, u: number, v: number) => {
    if (!project) return;
    const updated = await pinBallPoint(project.id, frameIdx, u, v, true);
    setAnalysis(updated);
  };

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#070b14] text-slate-300">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-lime-400" />
        Loading CourtVision Studio...
      </div>
    );
  }

  if (error || !project) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-4 bg-[#070b14] p-6 text-slate-200">
        <p className="text-rose-400">{error || "Project not found"}</p>
        <Link
          href="/"
          className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm hover:bg-slate-800"
        >
          Back to Dashboard
        </Link>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      {/* Studio Top Toolbar */}
      <header className="sticky top-0 z-30 border-b border-slate-800 bg-[#0b1120]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-slate-300 hover:bg-slate-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Projects
            </Link>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-extrabold text-white">
                  {project.title}
                </h1>
                {analysis?.tracker_engine && (
                  <span className="rounded-md border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-emerald-300">
                    {analysis.tracker_engine.startsWith("tracknet")
                      ? analysis.tracker_engine.endsWith("_gpu")
                        ? "AI: TrackNet + Pose (GPU)"
                        : "AI: TrackNet + Pose"
                      : "Fast CV"}
                  </span>
                )}
              </div>
              {analysis && (
                <p className="text-[11px] text-slate-400 tabular-nums">
                  {project.width}×{project.height}@{project.fps.toFixed(0)}fps •
                  Cam Z:{analysis.calibration.camera_position_m[2].toFixed(2)}m •
                  f={analysis.calibration.camera_intrinsics.fx.toFixed(0)}px •
                  Reproj {analysis.calibration.reprojection_error_px.toFixed(2)}px
                </p>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Multi-POV Layout Switcher */}
            <div className="flex items-center rounded-lg border border-slate-800 bg-slate-950 p-0.5">
              {LAYOUT_LABELS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setLayout(item.id)}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition ${
                    layout === item.id
                      ? "bg-lime-400 text-slate-950"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            {/* Winner Mode Toggle + 2-Mode Scene Switcher (Replay Cut vs Seamless FX) */}
            <div className="flex flex-wrap items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 p-0.5">
              <button
                type="button"
                disabled={!analysis}
                onClick={() => {
                  setWinnerModeEnabled((v) => !v);
                }}
                className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-bold transition ${
                  winnerModeEnabled
                    ? "bg-amber-400/20 text-amber-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
                title="Enable/disable Winner Scene FX"
              >
                <Trophy className="h-3.5 w-3.5" />
                {winnerModeEnabled ? "Winner: ON" : "Winner: OFF"}
              </button>
              {winnerModeEnabled && (
                <>
                  <button
                    type="button"
                    onClick={() => setWinnerPresentation("replay_cut")}
                    className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-semibold transition ${
                      winnerPresentation === "replay_cut"
                        ? "bg-amber-400 text-slate-950"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                    title="Mode 1: Scene replay slow-mo khusus setelah poin selesai"
                  >
                    <Clapperboard className="h-3 w-3" />
                    Replay Scene
                  </button>
                  <button
                    type="button"
                    onClick={() => setWinnerPresentation("seamless_fx")}
                    className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-semibold transition ${
                      winnerPresentation === "seamless_fx"
                        ? "bg-cyan-400 text-slate-950"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                    title="Mode 2: Menyatu 1 scene di video utama tanpa cut (spesial efek langsung)"
                  >
                    <Wand2 className="h-3 w-3" />
                    Seamless FX
                  </button>
                  <select
                    value={winnerStyle}
                    onChange={(e) => setWinnerStyle(e.target.value as WinnerStyle)}
                    aria-label="Winner Animation Style"
                    className="rounded-md border border-slate-800 bg-slate-900 px-1.5 py-1 text-[11px] font-semibold text-amber-200"
                  >
                    {WINNER_STYLE_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </>
              )}
            </div>

            {/* Calibration Mode Toggle */}
            <button
              type="button"
              disabled={!analysis}
              onClick={() => {
                videoRef.current?.pause();
                setCalibrationMode((v) => !v);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
                calibrationMode
                  ? "border-lime-400 bg-lime-400/20 text-lime-300"
                  : "border-slate-700 bg-slate-900 text-slate-200 hover:bg-slate-800"
              }`}
            >
              <Compass className="h-3.5 w-3.5" />
              Calibrate Court
            </button>

            {/* Overlays Popover */}
            <div className="relative">
              <button
                type="button"
                onClick={() => setShowOverlayMenu((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-slate-200 hover:bg-slate-800"
              >
                <Layers className="h-3.5 w-3.5 text-sky-400" />
                Overlays
              </button>
              {showOverlayMenu && (
                <div className="absolute right-0 mt-2 w-60 space-y-1.5 rounded-xl border border-slate-700 bg-[#0b1322] p-3 text-xs shadow-2xl">
                  <div className="mb-1.5 flex items-center justify-between border-b border-slate-800 pb-1.5">
                    <span className="font-semibold text-amber-300">Ball Trail Color</span>
                    <button
                      type="button"
                      onClick={() =>
                        setOverlays((prev) => ({
                          ...prev,
                          trail_color_mode:
                            (prev.trail_color_mode ?? "yellow") === "yellow"
                              ? "shot_type"
                              : "yellow",
                        }))
                      }
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-bold text-amber-300"
                    >
                      {(overlays.trail_color_mode ?? "yellow") === "yellow"
                        ? "Yellow Comet"
                        : "Shot Color"}
                    </button>
                  </div>
                  {(
                    [
                      ["show_top_view", "Top-View Court POV"],
                      ["show_side_view", "Side-View Elevation POV"],
                      ["show_ar_court", "AR Court Lines"],
                      ["show_ball_trail", "Ball Trajectory Trail"],
                      ["show_speed_kmh", "Speed Readout (km/h)"],
                      ["show_shot_type", "Shot Type Badge"],
                      ["show_net_clearance", "Net Clearance & Peak"],
                      ["show_bounce_markers", "Bounce In/Out Markers"],
                      ["show_player_boxes", "Player Tracking Boxes"],
                      ["show_scoreboard", "Telemetry HUD Bar"],
                    ] as Array<[keyof OverlayOptions, string]>
                  ).map(([key, label]) => (
                    <label
                      key={key}
                      className="flex cursor-pointer items-center justify-between py-0.5 text-slate-200"
                    >
                      <span>{label}</span>
                      <input
                        type="checkbox"
                        checked={Boolean(overlays[key])}
                        onChange={(e) =>
                          setOverlays((prev) => ({
                            ...prev,
                            [key]: e.target.checked,
                          }))
                        }
                        className="rounded border-slate-600 bg-slate-900"
                      />
                    </label>
                  ))}
                </div>
              )}
            </div>

            {/* Re-analyze */}
            <button
              type="button"
              onClick={handleReanalyze}
              disabled={project.status === "analyzing"}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-slate-200 hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${
                  project.status === "analyzing" ? "animate-spin text-lime-400" : ""
                }`}
              />
              Re-Analyze
            </button>

            {/* Export Modal Trigger */}
            <button
              type="button"
              disabled={!analysis}
              onClick={() => setShowExportModal(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-lime-400 px-3 py-1.5 text-xs font-extrabold text-slate-950 hover:bg-lime-300 disabled:opacity-50"
            >
              <Film className="h-3.5 w-3.5" />
              Export MP4
            </button>
          </div>
        </div>
      </header>

      {/* Main Studio Workspace */}
      <main className="mx-auto max-w-[1600px] space-y-4 p-4">
        {project.status === "analyzing" && (
          <div className="space-y-2 rounded-xl border border-lime-400/35 bg-[#0c1829] px-4 py-3.5 shadow-lg">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2.5 font-semibold text-lime-200">
                <Loader2 className="h-4 w-4 animate-spin text-lime-400" />
                <span>
                  {project.analysis_stage ||
                    "Running CV Court Calibration, Ball Tracking & 3D Physics..."}
                </span>
              </div>
              <span className="font-mono text-sm font-black text-lime-300 tabular-nums">
                {project.analysis_progress ?? 0}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-sky-400 via-lime-400 to-amber-300 transition-all duration-500"
                style={{
                  width: `${Math.max(3, Math.min(100, project.analysis_progress ?? 0))}%`,
                }}
              />
            </div>
          </div>
        )}

        {project.status === "error" && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
            Analysis error: {project.error_message}
          </div>
        )}

        {analysis ? (
          <>
            {winnerModeEnabled && activeShot?.is_winner && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-400/50 bg-gradient-to-r from-amber-500/15 via-slate-900 to-slate-900 px-4 py-2.5">
                <div className="flex items-center gap-2.5 text-xs font-bold text-amber-200">
                  <Trophy className="h-4 w-4 text-amber-400" />
                  <span>
                    WINNER POINT DETECTED — {activeShot.player.toUpperCase()}{" "}
                    {activeShot.shot_type.toUpperCase()} ({activeShot.speed_kmh.toFixed(0)} km/h)
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    videoRef.current?.pause();
                    setWinnerAutoTriggered(false);
                    setWinnerReplayShot(activeShot);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-3 py-1.5 text-xs font-extrabold text-slate-950 hover:bg-amber-300"
                >
                  <Trophy className="h-3.5 w-3.5" />
                  Watch Winner Replay
                </button>
              </div>
            )}

            <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
              {/* Multi-POV Stage + Timeline */}
              <div className="space-y-3 xl:col-span-9">
                <MultiPovStage
                  project={project}
                  analysis={analysis}
                  videoRef={videoRef}
                  layout={layout}
                  overlays={overlays}
                  currentTimeS={currentTimeS}
                  currentFrame={currentFrame}
                  activeShot={activeShot}
                  currentBall={currentBall}
                  calibrationMode={calibrationMode}
                  ballPinMode={ballPinMode}
                  winnerModeEnabled={winnerModeEnabled}
                  winnerPresentation={winnerPresentation}
                  winnerStyle={winnerStyle}
                  trimStartS={trimStartS}
                  trimEndS={trimEndS}
                  onAutoDetectCalibration={() =>
                    autoCalibrateProject(project.id, currentFrame)
                  }
                  onSaveCalibration={handleSaveCalibration}
                  onCancelCalibration={() => setCalibrationMode(false)}
                  onPinBall={handlePinBall}
                  onTimeUpdate={setCurrentTimeS}
                  onPlayStateChange={setIsPlaying}
                />

                <TimelineEditor
                  durationS={project.duration_s}
                  fps={fps}
                  currentTimeS={currentTimeS}
                  isPlaying={isPlaying}
                  playbackRate={playbackRate}
                  autoTrimRallies={autoTrimRallies}
                  trimStartS={trimStartS}
                  trimEndS={trimEndS}
                  shots={analysis.shots}
                  rallies={analysis.rallies}
                  selectedShotId={selectedShot?.id || null}
                  onTogglePlay={togglePlay}
                  onSeek={seekTo}
                  onStepFrame={stepFrame}
                  onPlaybackRateChange={handlePlaybackRateChange}
                  onAutoTrimChange={setAutoTrimRallies}
                  onTrimRangeChange={(s, e) => {
                    setTrimStartS(s);
                    setTrimEndS(e);
                  }}
                  onSelectShot={handleSelectShot}
                />
              </div>

              {/* Right Sidebar: Shots Override | Match Stats */}
              <div className="space-y-3 xl:col-span-3">
                <div className="grid grid-cols-2 rounded-xl border border-slate-800 bg-[#0b1322] p-1 text-xs font-bold">
                  <button
                    type="button"
                    onClick={() => setRightTab("shots")}
                    className={`rounded-lg py-1.5 transition ${
                      rightTab === "shots"
                        ? "bg-slate-800 text-lime-300"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <SlidersHorizontal className="mr-1 inline h-3.5 w-3.5" />
                    Shots ({analysis.shots.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setRightTab("stats")}
                    className={`rounded-lg py-1.5 transition ${
                      rightTab === "stats"
                        ? "bg-slate-800 text-lime-300"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Match Stats
                  </button>
                </div>

                {rightTab === "shots" ? (
                  <ShotInspector
                    shots={analysis.shots}
                    selectedShot={selectedShot}
                    currentFrame={currentFrame}
                    fps={fps}
                    ballPinMode={ballPinMode}
                    onSelectShot={handleSelectShot}
                    onToggleBallPinMode={() => setBallPinMode((v) => !v)}
                    onUpdateShot={handleUpdateShot}
                    onCreateShot={handleCreateShot}
                    onDeleteShot={handleDeleteShot}
                    onPlayWinner3D={(s) => {
                      videoRef.current?.pause();
                      setWinnerAutoTriggered(false);
                      setWinnerReplayShot(s);
                    }}
                  />
                ) : (
                  <MatchStatsPanel stats={analysis.stats} />
                )}
              </div>
            </div>

            {winnerReplayShot && (
              <WinnerMode3D
                project={project}
                shot={winnerReplayShot}
                analysis={analysis}
                nearHandedness={project.near_handedness}
                farHandedness={project.far_handedness}
                autoTriggered={winnerAutoTriggered}
                styleMode={winnerStyle}
                onStyleModeChange={setWinnerStyle}
                onClose={() => {
                  setWinnerReplayShot(null);
                  setWinnerAutoTriggered(false);
                }}
              />
            )}

            {showExportModal && (
              <ExportModal
                projectId={project.id}
                defaultLayout={layout}
                defaultOverlays={overlays}
                defaultAutoTrim={autoTrimRallies}
                defaultTrimStartS={trimStartS}
                defaultTrimEndS={trimEndS}
                defaultWinnerPresentation={winnerPresentation}
                onWinnerPresentationChange={setWinnerPresentation}
                defaultWinnerStyle={winnerStyle}
                onWinnerStyleChange={setWinnerStyle}
                durationS={project.duration_s}
                onClose={() => setShowExportModal(false)}
              />
            )}
          </>
        ) : (
          <div className="rounded-2xl border border-slate-800 bg-[#0b1322] p-8 text-center">
            <video
              ref={videoRef}
              src={project.video_url}
              controls
              className="mx-auto max-h-96 rounded-xl border border-slate-800 bg-black"
            />
            <p className="mt-4 text-sm text-slate-400">
              Analysis is not complete yet. Click <strong>Re-Analyze</strong> above to run CV tracking.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}
