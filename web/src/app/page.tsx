"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  Activity,
  Film,
  Loader2,
  Play,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MB,
  analyzeProject,
  createDemoProject,
  deleteProject,
  listProjects,
  uploadVideoProject,
} from "@/lib/api";
import type { Handedness, Project } from "@/lib/types";

export default function DashboardPage() {
  const router = useRouter();
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Upload form
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("Practice Match");
  const [nearHand, setNearHand] = useState<Handedness>("right");
  const [farHand, setFarHand] = useState<Handedness>("right");
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState<number>(0);
  const [creatingDemo, setCreatingDemo] = useState(false);

  const refreshProjects = async () => {
    try {
      const list = await listProjects();
      setProjects(list);
      setError(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Cannot reach backend API (is uvicorn running on :8000?)"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refreshProjects();
  }, []);

  // Auto-poll dashboard while any project is currently analyzing so progress bars stay live
  useEffect(() => {
    const hasAnalyzing = projects.some((p) => p.status === "analyzing");
    if (!hasAnalyzing) return;
    const timer = setInterval(() => {
      refreshProjects();
    }, 1500);
    return () => clearInterval(timer);
  }, [projects]);

  const handleGenerateDemo = async () => {
    setCreatingDemo(true);
    setError(null);
    try {
      const proj = await createDemoProject({
        title: "Demo Match — Multi-POV Showcase",
        auto_analyze: true,
        near_handedness: "right",
        far_handedness: "right",
      });
      router.push(`/projects/${proj.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create demo");
      setCreatingDemo(false);
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setUploadPct(0);
    setError(null);
    try {
      const proj = await uploadVideoProject(file, title, nearHand, farHand, (pct) => {
        setUploadPct(pct);
      });
      await analyzeProject(proj.id, false);
      router.push(`/projects/${proj.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
      setUploading(false);
      setUploadPct(0);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteProject(id);
      setProjects((prev) => prev.filter((p) => p.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800/80 bg-[#0b1120]/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-lime-400 text-slate-950 font-black">
              CV
            </div>
            <div>
              <h1 className="text-lg font-extrabold tracking-tight text-white">
                CourtVision Studio
              </h1>
              <p className="text-xs text-slate-400">
                AI Tennis Ball Tracking • Multi-POV Top & Side Editor • km/h Telemetry
              </p>
            </div>
          </div>
          <span className="hidden rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-[11px] font-semibold text-lime-300 sm:inline-flex">
            Clean-Room SwingVision Engine + Multi-POV Compositor
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-8 px-6 py-8">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        {/* Action Cards */}
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* 1-Click Demo Card */}
          <div className="flex flex-col justify-between rounded-2xl border border-lime-400/30 bg-gradient-to-br from-slate-900 via-[#0d1729] to-slate-950 p-6 shadow-xl lg:col-span-5">
            <div className="space-y-3">
              <div className="inline-flex items-center gap-1.5 rounded-full border border-lime-400/40 bg-lime-400/10 px-3 py-1 text-xs font-bold text-lime-300">
                <Sparkles className="h-3.5 w-3.5" />
                Instant 3D Calibrated Match
              </div>
              <h2 className="text-xl font-extrabold text-white">
                Launch 3D Demo Match Studio
              </h2>
              <p className="text-sm leading-relaxed text-slate-300">
                Generates a perspective-projected 1280×720 tennis match with
                animated players, two active rallies separated by dead time, and
                runs the full 3D ray-gravity CV pipeline automatically.
              </p>
              <ul className="space-y-1 text-xs text-slate-400">
                <li>• Live Top-View Court & Side-View Elevation POVs</li>
                <li>• Automatic Serve, Forehand, Backhand, Volley & Overhead tags</li>
                <li>• Real-time km/h speed, net clearance & In/Out line calls</li>
              </ul>
            </div>

            <button
              type="button"
              disabled={creatingDemo}
              onClick={handleGenerateDemo}
              className="mt-6 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-lime-400 px-5 py-3 text-sm font-extrabold text-slate-950 transition hover:bg-lime-300 disabled:opacity-60"
            >
              {creatingDemo ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Generating & Analyzing Match...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-current" />
                  Generate Demo Match & Open Editor
                </>
              )}
            </button>
          </div>

          {/* Upload Video Card */}
          <form
            onSubmit={handleUpload}
            className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-[#0b1322] p-6 shadow-xl lg:col-span-7"
          >
            <div className="space-y-4">
              <div className="flex items-center gap-2 text-sm font-bold text-white">
                <Upload className="h-4 w-4 text-sky-400" />
                Upload Real Match / Practice Footage
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <label className="space-y-1 sm:col-span-1">
                  <span className="text-[11px] font-semibold uppercase text-slate-400">
                    Session Title
                  </span>
                  <input
                    type="text"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    required
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] font-semibold uppercase text-slate-400">
                    Near Player Hand
                  </span>
                  <select
                    value={nearHand}
                    onChange={(e) => setNearHand(e.target.value as Handedness)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
                  >
                    <option value="right">Right-Handed</option>
                    <option value="left">Left-Handed</option>
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] font-semibold uppercase text-slate-400">
                    Far Player Hand
                  </span>
                  <select
                    value={farHand}
                    onChange={(e) => setFarHand(e.target.value as Handedness)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
                  >
                    <option value="right">Right-Handed</option>
                    <option value="left">Left-Handed</option>
                  </select>
                </label>
              </div>

              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/70 px-4 py-6 text-center transition hover:border-sky-400/60">
                <Film className="mb-2 h-7 w-7 text-slate-400" />
                <span className="text-sm font-semibold text-slate-200">
                  {file
                    ? `${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)`
                    : "Choose MP4, MOV, or WebM tennis video"}
                </span>
                <span className="mt-1 text-xs text-slate-500">
                  Max {MAX_UPLOAD_MB} MB • Rear baseline angle works best • Drag 4 corners in editor to calibrate
                </span>
                <input
                  type="file"
                  accept="video/*"
                  onChange={(e) => {
                    const picked = e.target.files?.[0] || null;
                    if (picked && picked.size > MAX_UPLOAD_BYTES) {
                      setError(
                        `Ukuran video (${(picked.size / (1024 * 1024)).toFixed(1)} MB) melebihi batas maksimal ${MAX_UPLOAD_MB} MB.`
                      );
                      setFile(null);
                      return;
                    }
                    setError(null);
                    setFile(picked);
                  }}
                  className="hidden"
                />
              </label>
            </div>

            {uploading && (
              <div className="mt-3 space-y-1">
                <div className="flex justify-between text-[11px] font-semibold text-sky-300 tabular-nums">
                  <span>
                    {uploadPct < 100
                      ? `Uploading video... ${uploadPct}%`
                      : "Processing & preparing video frames..."}
                  </span>
                  <span>{uploadPct}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full bg-sky-400 transition-all duration-200"
                    style={{ width: `${Math.max(4, uploadPct)}%` }}
                  />
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={!file || uploading}
              className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl border border-sky-400/50 bg-sky-500/20 px-5 py-2.5 text-sm font-bold text-sky-200 transition hover:bg-sky-500/30 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {uploading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  {uploadPct < 100
                    ? `Uploading (${uploadPct}%)...`
                    : "Processing & Starting Analysis..."}
                </>
              ) : (
                <>
                  <Upload className="h-4 w-4" />
                  Upload & Analyze Session
                </>
              )}
            </button>
          </form>
        </section>

        {/* Recent Projects Grid */}
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-base font-bold text-slate-200">
              <Activity className="h-4 w-4 text-lime-400" />
              Match Sessions ({projects.length})
            </h2>
          </div>

          {loading ? (
            <div className="flex items-center gap-2 text-sm text-slate-400">
              <Loader2 className="h-4 w-4 animate-spin" /> Loading sessions...
            </div>
          ) : projects.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-800 bg-[#0b1322]/50 p-10 text-center text-sm text-slate-400">
              No sessions yet. Click{" "}
              <span className="font-semibold text-lime-300">
                Generate Demo Match & Open Editor
              </span>{" "}
              above to inspect the Multi-POV Studio immediately.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {projects.map((p) => (
                <div
                  key={p.id}
                  className="group overflow-hidden rounded-2xl border border-slate-800 bg-[#0b1322] transition hover:border-slate-700"
                >
                  <Link href={`/projects/${p.id}`} className="block">
                    <div className="relative aspect-video bg-slate-950">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={p.thumbnail_url}
                        alt={p.title}
                        className="h-full w-full object-cover opacity-90 transition group-hover:opacity-100"
                      />
                      <span className="absolute right-2 top-2 rounded-md bg-slate-950/85 px-2 py-0.5 text-[10px] font-bold uppercase text-lime-300 tabular-nums">
                        {p.status === "analyzing"
                          ? `analyzing ${p.analysis_progress ?? 0}%`
                          : p.status}
                      </span>
                      <span className="absolute bottom-2 right-2 rounded bg-slate-950/85 px-1.5 py-0.5 text-[11px] font-mono text-slate-200">
                        {p.duration_s.toFixed(1)}s
                      </span>
                    </div>
                  </Link>

                  <div className="space-y-2 p-4">
                    <div className="flex items-start justify-between gap-2">
                      <Link
                        href={`/projects/${p.id}`}
                        className="font-bold text-slate-100 hover:text-lime-300"
                      >
                        {p.title}
                      </Link>
                      <button
                        type="button"
                        onClick={() => handleDelete(p.id)}
                        className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-rose-400"
                        title="Delete session"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>

                    {p.status === "analyzing" ? (
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[11px] text-lime-300 tabular-nums">
                          <span className="truncate pr-2">
                            {p.analysis_stage || "Analyzing video..."}
                          </span>
                          <span className="font-mono font-bold">
                            {p.analysis_progress ?? 0}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-sky-400 to-lime-400 transition-all duration-500"
                            style={{
                              width: `${Math.max(4, Math.min(100, p.analysis_progress ?? 0))}%`,
                            }}
                          />
                        </div>
                      </div>
                    ) : p.stats_summary ? (
                      <div className="flex items-center justify-between text-xs text-slate-400 tabular-nums">
                        <span>
                          {p.stats_summary.total_shots} shots •{" "}
                          {p.stats_summary.total_rallies} rallies
                        </span>
                        <span className="font-bold text-lime-300">
                          Top {p.stats_summary.max_speed_kmh.toFixed(0)} km/h
                        </span>
                      </div>
                    ) : (
                      <div className="text-xs text-slate-500">
                        {p.width}×{p.height} @ {p.fps.toFixed(0)}fps
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
