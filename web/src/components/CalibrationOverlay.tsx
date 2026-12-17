"use client";

import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Check, Crosshair, RotateCcw, Sparkles, ZoomIn, ZoomOut } from "lucide-react";
import {
  COURT_WIREFRAME_3D,
  ITF_COURT,
  computeHomography4Pt,
  computeOuterCornersFromVisibleAnchors,
  groundToImageH,
} from "@/lib/courtMath";
import type { CourtCalibration, CourtCorners, CourtPoint2D } from "@/lib/types";

interface CalibrationOverlayProps {
  videoWidth: number;
  videoHeight: number;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  calibration: CourtCalibration;
  onAutoDetect: () => Promise<CourtCalibration>;
  onSave: (corners: CourtCorners) => Promise<void>;
  onCancel: () => void;
}

type OuterKey = "far_left" | "far_right" | "near_right" | "near_left";
type VisibleKey = "far_left" | "far_right" | "svc_near_right" | "svc_near_left";

const OUTER_META: Record<
  OuterKey,
  { label: string; color: string; offsetX: number; offsetY: number }
> = {
  far_left: { label: "Far-Left", color: "#38bdf8", offsetX: -54, offsetY: -34 },
  far_right: { label: "Far-Right", color: "#38bdf8", offsetX: 54, offsetY: -34 },
  near_right: { label: "Near-Right", color: "#bef264", offsetX: 54, offsetY: 34 },
  near_left: { label: "Near-Left", color: "#bef264", offsetX: -54, offsetY: 34 },
};

const VISIBLE_META: Record<
  VisibleKey,
  { label: string; color: string; offsetX: number; offsetY: number }
> = {
  far_left: { label: "Far-Left", color: "#38bdf8", offsetX: -54, offsetY: -34 },
  far_right: { label: "Far-Right", color: "#38bdf8", offsetX: 54, offsetY: -34 },
  svc_near_right: { label: "Near Svc-R", color: "#facc15", offsetX: 56, offsetY: 34 },
  svc_near_left: { label: "Near Svc-L", color: "#facc15", offsetX: -56, offsetY: 34 },
};

interface StageMetrics {
  stageW: number;
  stageH: number;
  vidW: number;
  vidH: number;
  vidLeft: number;
  vidTop: number;
}

export function CalibrationOverlay({
  videoWidth,
  videoHeight,
  videoRef,
  calibration,
  onAutoDetect,
  onSave,
  onCancel,
}: CalibrationOverlayProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const videoBoxRef = useRef<HTMLDivElement | null>(null);
  const frameCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<"outer" | "visible4">("outer");
  const [zoom, setZoom] = useState<number>(0.74);
  const [loupeMag, setLoupeMag] = useState<number>(3.0);
  const [frameTick, setFrameTick] = useState<number>(0);

  const [stageDims, setStageDims] = useState<{ w: number; h: number }>({
    w: 1280,
    h: 720,
  });

  const [corners, setCorners] = useState<CourtCorners>(calibration.corners);
  const [visibleAnchors, setVisibleAnchors] = useState<{
    far_left: CourtPoint2D;
    far_right: CourtPoint2D;
    svc_near_right: CourtPoint2D;
    svc_near_left: CourtPoint2D;
  }>(() => {
    const H = calibration.homography_court_to_img;
    const [srx, sry] = groundToImageH(
      ITF_COURT.HALF_SINGLES_W_M,
      -ITF_COURT.SERVICE_DIST_M,
      H
    );
    const [slx, sly] = groundToImageH(
      -ITF_COURT.HALF_SINGLES_W_M,
      -ITF_COURT.SERVICE_DIST_M,
      H
    );
    return {
      far_left: calibration.corners.far_left,
      far_right: calibration.corners.far_right,
      svc_near_right: calibration.corners.service_near_right || { x: srx, y: sry },
      svc_near_left: calibration.corners.service_near_left || { x: slx, y: sly },
    };
  });

  const [activeKey, setActiveKey] = useState<string>("near_left");
  const [draggingKey, setDraggingKey] = useState<string | null>(null);
  const dragOffsetRef = useRef<{ dx: number; dy: number }>({ dx: 0, dy: 0 });
  const [busy, setBusy] = useState(false);

  // Measure live stage dimensions (ResizeObserver keeps aspect-exact mapping 100% locked)
  useLayoutEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        setStageDims({ w: r.width, h: r.height });
      }
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    window.addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);

  // Compute EXACT aspect-preserved video box inside the overscan stage
  const metrics = useMemo<StageMetrics>(() => {
    const safeVW = Math.max(1, videoWidth);
    const safeVH = Math.max(1, videoHeight);
    const availW = Math.max(200, stageDims.w * 0.92);
    const availH = Math.max(160, stageDims.h * 0.80);
    const fitScale = Math.min(availW / safeVW, availH / safeVH);
    const vidW = safeVW * fitScale * zoom;
    const vidH = safeVH * fitScale * zoom;
    const vidLeft = (stageDims.w - vidW) * 0.5;
    const vidTop = (stageDims.h - vidH) * 0.5;
    return {
      stageW: stageDims.w,
      stageH: stageDims.h,
      vidW,
      vidH,
      vidLeft,
      vidTop,
    };
  }, [stageDims, videoWidth, videoHeight, zoom]);

  // Snapshot the paused video frame onto frameCanvasRef reliably and notify loupe
  useEffect(() => {
    const vid = videoRef.current;
    const c = frameCanvasRef.current;
    if (!vid || !c) return;
    c.width = videoWidth;
    c.height = videoHeight;
    const ctx = c.getContext("2d");
    if (!ctx) return;

    const captureFrame = () => {
      try {
        if (vid.readyState >= 2) {
          ctx.clearRect(0, 0, videoWidth, videoHeight);
          ctx.drawImage(vid, 0, 0, videoWidth, videoHeight);
          setFrameTick((t) => t + 1);
          return true;
        }
      } catch {
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(0, 0, videoWidth, videoHeight);
      }
      return false;
    };

    if (!captureFrame()) {
      const onReady = () => {
        captureFrame();
      };
      vid.addEventListener("loadeddata", onReady);
      vid.addEventListener("seeked", onReady);
      const raf = requestAnimationFrame(() => captureFrame());
      return () => {
        vid.removeEventListener("loadeddata", onReady);
        vid.removeEventListener("seeked", onReady);
        cancelAnimationFrame(raf);
      };
    }
  }, [videoRef, videoWidth, videoHeight]);

  useEffect(() => {
    setCorners(calibration.corners);
  }, [calibration]);

  // Derived outer corners in active mode
  const effectiveCorners = useMemo<CourtCorners>(() => {
    if (mode === "outer") return corners;
    return (
      computeOuterCornersFromVisibleAnchors(
        visibleAnchors.far_left,
        visibleAnchors.far_right,
        visibleAnchors.svc_near_right,
        visibleAnchors.svc_near_left
      ) || corners
    );
  }, [mode, corners, visibleAnchors]);

  // Live 4-point homography so ALL ITF lines (singles, service, center T, net) move smoothly at 60fps
  const liveH = useMemo(() => {
    const srcWorld: [CourtPoint2D, CourtPoint2D, CourtPoint2D, CourtPoint2D] = [
      { x: -ITF_COURT.HALF_DOUBLES_W_M, y: ITF_COURT.HALF_LENGTH_M },
      { x: ITF_COURT.HALF_DOUBLES_W_M, y: ITF_COURT.HALF_LENGTH_M },
      { x: ITF_COURT.HALF_DOUBLES_W_M, y: -ITF_COURT.HALF_LENGTH_M },
      { x: -ITF_COURT.HALF_DOUBLES_W_M, y: -ITF_COURT.HALF_LENGTH_M },
    ];
    const dstImg: [CourtPoint2D, CourtPoint2D, CourtPoint2D, CourtPoint2D] = [
      effectiveCorners.far_left,
      effectiveCorners.far_right,
      effectiveCorners.near_right,
      effectiveCorners.near_left,
    ];
    return computeHomography4Pt(srcWorld, dstImg) || calibration.homography_court_to_img;
  }, [effectiveCorners, calibration.homography_court_to_img]);

  // Exact 1:1 coordinate mapping between video pixels and stage CSS pixels
  const vidToStagePx = useCallback(
    (pt: CourtPoint2D): { x: number; y: number } => ({
      x: metrics.vidLeft + (pt.x / videoWidth) * metrics.vidW,
      y: metrics.vidTop + (pt.y / videoHeight) * metrics.vidH,
    }),
    [metrics, videoWidth, videoHeight]
  );

  const clientToVideoPx = useCallback(
    (clientX: number, clientY: number): CourtPoint2D => {
      const box = videoBoxRef.current;
      if (box) {
        const rect = box.getBoundingClientRect();
        if (rect.width > 1 && rect.height > 1) {
          const vx = ((clientX - rect.left) / rect.width) * videoWidth;
          const vy = ((clientY - rect.top) / rect.height) * videoHeight;
          return {
            x: Math.max(-videoWidth * 0.85, Math.min(videoWidth * 1.85, vx)),
            y: Math.max(-videoHeight * 0.5, Math.min(videoHeight * 1.85, vy)),
          };
        }
      }
      const el = stageRef.current;
      if (!el) return { x: 0, y: 0 };
      const sRect = el.getBoundingClientRect();
      const sx = clientX - sRect.left;
      const sy = clientY - sRect.top;
      const vx = ((sx - metrics.vidLeft) / Math.max(1, metrics.vidW)) * videoWidth;
      const vy = ((sy - metrics.vidTop) / Math.max(1, metrics.vidH)) * videoHeight;
      return {
        x: Math.max(-videoWidth * 0.85, Math.min(videoWidth * 1.85, vx)),
        y: Math.max(-videoHeight * 0.5, Math.min(videoHeight * 1.85, vy)),
      };
    },
    [metrics, videoWidth, videoHeight]
  );

  const updateHandlePoint = useCallback(
    (key: string, pt: CourtPoint2D) => {
      if (mode === "outer") {
        setCorners((prev) => ({ ...prev, [key]: pt }));
      } else {
        setVisibleAnchors((prev) => ({ ...prev, [key]: pt }));
      }
    },
    [mode]
  );

  // Active target coordinate for crosshair guide lines + 3x Magnifier Loupe
  const currentTargetPt: CourtPoint2D | null = useMemo(() => {
    const key = draggingKey || activeKey;
    if (mode === "outer") {
      if (key in corners) return corners[key as OuterKey];
      return corners.near_left;
    }
    if (key in visibleAnchors) return visibleAnchors[key as VisibleKey];
    return visibleAnchors.far_left;
  }, [draggingKey, activeKey, mode, corners, visibleAnchors]);

  // Draw Pixel-Exact 3x/5x Precision Magnifier Loupe around currentTargetPt + live ITF lines
  useEffect(() => {
    const loupe = loupeCanvasRef.current;
    const src = frameCanvasRef.current;
    if (!loupe || !src || !currentTargetPt) return;

    const L = 160;
    if (loupe.width !== L || loupe.height !== L) {
      loupe.width = L;
      loupe.height = L;
    }
    const ctx = loupe.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#050912";
    ctx.fillRect(0, 0, L, L);

    const mid = L * 0.5;
    // Draw subtle off-screen coordinate grid
    ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= L; g += 20) {
      ctx.beginPath();
      ctx.moveTo(g, 0);
      ctx.lineTo(g, L);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, g);
      ctx.lineTo(L, g);
      ctx.stroke();
    }

    // Draw zoomed video patch centered at exact (currentTargetPt.x, currentTargetPt.y)
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    const dx = mid - currentTargetPt.x * loupeMag;
    const dy = mid - currentTargetPt.y * loupeMag;
    ctx.drawImage(src, dx, dy, videoWidth * loupeMag, videoHeight * loupeMag);
    ctx.restore();

    // Draw frame boundary dashed box inside loupe if near edge
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.strokeRect(dx, dy, videoWidth * loupeMag, videoHeight * loupeMag);
    ctx.restore();

    // Draw projected live ITF wireframe lines inside loupe for sub-pixel alignment!
    ctx.save();
    for (let idx = 0; idx < 10; idx++) {
      const [p1, p2] = COURT_WIREFRAME_3D[idx];
      const [u1, v1] = groundToImageH(p1[0], p1[1], liveH);
      const [u2, v2] = groundToImageH(p2[0], p2[1], liveH);
      if (![u1, v1, u2, v2].every(Number.isFinite)) continue;
      const lx1 = mid + (u1 - currentTargetPt.x) * loupeMag;
      const ly1 = mid + (v1 - currentTargetPt.y) * loupeMag;
      const lx2 = mid + (u2 - currentTargetPt.x) * loupeMag;
      const ly2 = mid + (v2 - currentTargetPt.y) * loupeMag;
      ctx.strokeStyle = idx === 9 ? "rgba(56, 189, 248, 0.85)" : "rgba(190, 242, 100, 0.85)";
      ctx.lineWidth = idx < 4 ? 1.8 : 1.3;
      ctx.beginPath();
      ctx.moveTo(lx1, ly1);
      ctx.lineTo(lx2, ly2);
      ctx.stroke();
    }
    ctx.restore();

    // Precision open-center crosshair inside loupe (does NOT block center pixel)
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(mid - 9, mid);
    ctx.moveTo(mid + 9, mid);
    ctx.lineTo(L, mid);
    ctx.moveTo(mid, 0);
    ctx.lineTo(mid, mid - 9);
    ctx.moveTo(mid, mid + 9);
    ctx.lineTo(mid, L);
    ctx.stroke();

    ctx.strokeStyle = "#bef264";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(mid, mid, 8, 0, Math.PI * 2);
    ctx.stroke();
  }, [currentTargetPt, videoWidth, videoHeight, liveH, loupeMag, frameTick, draggingKey, activeKey]);

  // Keyboard arrow fine-nudge
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!activeKey) return;
      const step = e.shiftKey ? 5 : 1;
      let dx = 0;
      let dy = 0;
      if (e.key === "ArrowLeft") dx = -step;
      else if (e.key === "ArrowRight") dx = step;
      else if (e.key === "ArrowUp") dy = -step;
      else if (e.key === "ArrowDown") dy = step;
      else return;

      e.preventDefault();
      if (mode === "outer" && activeKey in corners) {
        const cur = corners[activeKey as OuterKey];
        updateHandlePoint(activeKey, { x: cur.x + dx, y: cur.y + dy });
      } else if (mode === "visible4" && activeKey in visibleAnchors) {
        const cur = visibleAnchors[activeKey as VisibleKey];
        updateHandlePoint(activeKey, { x: cur.x + dx, y: cur.y + dy });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeKey, mode, corners, visibleAnchors, updateHandlePoint]);

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!draggingKey) return;
      const raw = clientToVideoPx(e.clientX, e.clientY);
      const next = {
        x: Math.max(
          -videoWidth * 0.85,
          Math.min(videoWidth * 1.85, raw.x - dragOffsetRef.current.dx)
        ),
        y: Math.max(
          -videoHeight * 0.5,
          Math.min(videoHeight * 1.85, raw.y - dragOffsetRef.current.dy)
        ),
      };
      updateHandlePoint(draggingKey, next);
    },
    [draggingKey, clientToVideoPx, videoWidth, videoHeight, updateHandlePoint]
  );

  const handleAuto = async () => {
    setBusy(true);
    try {
      const detected = await onAutoDetect();
      setCorners(detected.corners);
      setMode("outer");
    } finally {
      setBusy(false);
    }
  };

  const handleSave = async () => {
    setBusy(true);
    try {
      await onSave(effectiveCorners);
    } finally {
      setBusy(false);
    }
  };

  const polyPointsStage = (["far_left", "far_right", "near_right", "near_left"] as OuterKey[])
    .map((k) => {
      const p = vidToStagePx(effectiveCorners[k]);
      return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
    })
    .join(" ");

  const activeHandles =
    mode === "outer"
      ? (["far_left", "far_right", "near_right", "near_left"] as OuterKey[]).map((k) => ({
          key: k,
          pt: corners[k],
          meta: OUTER_META[k],
        }))
      : (["far_left", "far_right", "svc_near_right", "svc_near_left"] as VisibleKey[]).map(
          (k) => ({
            key: k,
            pt: visibleAnchors[k],
            meta: VISIBLE_META[k],
          })
        );

  const targetStage = currentTargetPt ? vidToStagePx(currentTargetPt) : null;

  const isOffScreen =
    currentTargetPt !== null &&
    (currentTargetPt.x < 0 ||
      currentTargetPt.x > videoWidth ||
      currentTargetPt.y < 0 ||
      currentTargetPt.y > videoHeight);

  const activeMetaLabel =
    activeHandles.find((h) => h.key === (draggingKey || activeKey))?.meta.label || "Corner";

  return (
    <div
      ref={stageRef}
      onPointerMove={handlePointerMove}
      onPointerUp={() => setDraggingKey(null)}
      onPointerLeave={() => setDraggingKey(null)}
      className="fixed inset-0 z-50 select-none overflow-hidden bg-[#04070f]/96 backdrop-blur-sm"
    >
      {/* Aspect-Locked Video Snapshot Centered in Overscan Stage */}
      <div
        ref={videoBoxRef}
        className="pointer-events-none absolute border-2 border-dashed border-sky-400/65 shadow-2xl"
        style={{
          left: `${metrics.vidLeft}px`,
          top: `${metrics.vidTop}px`,
          width: `${metrics.vidW}px`,
          height: `${metrics.vidH}px`,
        }}
      >
        <canvas ref={frameCanvasRef} className="block h-full w-full" />
        <span className="absolute left-2 top-2 rounded bg-slate-950/85 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-sky-300">
          Video Frame ({videoWidth}×{videoHeight}) • Drag outside border for cropped corners
        </span>
      </div>

      {/* 1:1 Screen-Pixel SVG: Zero Distortion ITF Homography Grid + Full Crosshair Guide Lines */}
      <svg
        viewBox={`0 0 ${metrics.stageW} ${metrics.stageH}`}
        className="pointer-events-none absolute inset-0 h-full w-full"
      >
        {/* Outer Doubles Polygon */}
        <polygon
          points={polyPointsStage}
          fill="rgba(190, 242, 100, 0.08)"
          stroke="#bef264"
          strokeWidth={2.5}
        />

        {/* Full Live ITF Court Lines (Singles, Service, Center T, Net) */}
        {COURT_WIREFRAME_3D.slice(4, 10).map(([p1, p2], idx) => {
          const [u1, v1] = groundToImageH(p1[0], p1[1], liveH);
          const [u2, v2] = groundToImageH(p2[0], p2[1], liveH);
          if (![u1, v1, u2, v2].every(Number.isFinite)) return null;
          const s1 = vidToStagePx({ x: u1, y: v1 });
          const s2 = vidToStagePx({ x: u2, y: v2 });
          return (
            <line
              key={idx}
              x1={s1.x}
              y1={s1.y}
              x2={s2.x}
              y2={s2.y}
              stroke={idx === 5 ? "#38bdf8" : "rgba(190, 242, 100, 0.78)"}
              strokeWidth={idx === 5 ? 2.6 : 1.8}
              strokeDasharray={idx === 5 ? "8 5" : undefined}
            />
          );
        })}

        {/* Leader lines connecting hollow target reticles to offset grab pills */}
        {activeHandles.map(({ key, pt, meta }) => {
          const s = vidToStagePx(pt);
          const isSel = (draggingKey || activeKey) === key;
          return (
            <line
              key={`leader-${key}`}
              x1={s.x}
              y1={s.y}
              x2={s.x + meta.offsetX}
              y2={s.y + meta.offsetY}
              stroke={isSel ? "#facc15" : meta.color}
              strokeWidth={1.3}
              strokeDasharray="3 3"
              opacity={0.75}
            />
          );
        })}

        {/* Full-Stage Horizontal & Vertical Crosshair Guide Lines (Garis Bantu) */}
        {targetStage && (
          <>
            <line
              x1={0}
              y1={targetStage.y}
              x2={metrics.stageW}
              y2={targetStage.y}
              stroke="rgba(250, 204, 21, 0.78)"
              strokeWidth={1.3}
              strokeDasharray="6 5"
            />
            <line
              x1={targetStage.x}
              y1={0}
              x2={targetStage.x}
              y2={metrics.stageH}
              stroke="rgba(250, 204, 21, 0.78)"
              strokeWidth={1.3}
              strokeDasharray="6 5"
            />
          </>
        )}
      </svg>

      {/* Non-Obstructing Hollow Reticles + Offset Grab Handles */}
      {activeHandles.map(({ key, pt, meta }) => {
        const pos = vidToStagePx(pt);
        const isSel = (draggingKey || activeKey) === key;
        return (
          <div
            key={key}
            style={{ left: `${pos.x}px`, top: `${pos.y}px` }}
            className="absolute -translate-x-1/2 -translate-y-1/2"
          >
            {/* Open-center hollow target reticle at EXACT corner coordinate */}
            <div
              onPointerDown={(e) => {
                e.stopPropagation();
                (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
                const raw = clientToVideoPx(e.clientX, e.clientY);
                dragOffsetRef.current = { dx: raw.x - pt.x, dy: raw.y - pt.y };
                setActiveKey(key);
                setDraggingKey(key);
              }}
              className="relative flex h-7 w-7 cursor-crosshair items-center justify-center rounded-full border-2 bg-transparent shadow"
              style={{
                borderColor: isSel ? "#facc15" : meta.color,
                boxShadow: isSel ? "0 0 0 3px rgba(250,204,21,0.32)" : undefined,
              }}
            >
              {/* Tiny 2px center dot inside open ring */}
              <div
                className="h-1 w-1 rounded-full"
                style={{ backgroundColor: isSel ? "#facc15" : meta.color }}
              />
            </div>

            {/* Offset Grab Pill so finger/cursor NEVER obscures target corner */}
            <div
              onPointerDown={(e) => {
                e.stopPropagation();
                (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
                const raw = clientToVideoPx(e.clientX, e.clientY);
                dragOffsetRef.current = { dx: raw.x - pt.x, dy: raw.y - pt.y };
                setActiveKey(key);
                setDraggingKey(key);
              }}
              style={{
                transform: `translate(${meta.offsetX}px, ${meta.offsetY}px)`,
                borderColor: isSel ? "#facc15" : meta.color,
              }}
              className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 cursor-grab whitespace-nowrap rounded-full border bg-slate-950/95 px-2.5 py-1 text-[10px] font-bold text-slate-100 shadow-xl active:cursor-grabbing"
            >
              <Crosshair className="mr-1 inline h-3 w-3" style={{ color: meta.color }} />
              {meta.label}
            </div>
          </div>
        );
      })}

      {/* Pixel-Exact 3x/5x Precision Magnifier Loupe (Top-Right) */}
      <div className="absolute right-4 top-4 flex flex-col items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950/95 p-2.5 shadow-2xl">
        <div className="flex w-full items-center justify-between gap-2 text-[10px] font-bold">
          <span className="text-amber-300">
            {loupeMag}× LOUPE • {activeMetaLabel.toUpperCase()}
          </span>
          <div className="flex items-center gap-1">
            {isOffScreen && (
              <span className="rounded bg-amber-500/20 px-1 py-0.5 text-[9px] text-amber-300">
                OFF
              </span>
            )}
            <button
              type="button"
              onClick={() => setLoupeMag((m) => (m === 3 ? 5 : 3))}
              className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[9px] text-slate-200 hover:bg-slate-800"
              title="Toggle 3x / 5x magnification"
            >
              {loupeMag === 3 ? "5×" : "3×"}
            </button>
          </div>
        </div>
        <canvas
          ref={loupeCanvasRef}
          className="h-40 w-40 rounded-lg border border-slate-700"
        />
        {currentTargetPt && (
          <div className="font-mono text-[10px] text-slate-300 tabular-nums">
            X:{currentTargetPt.x.toFixed(1)}px • Y:{currentTargetPt.y.toFixed(1)}px
          </div>
        )}
        <div className="text-[9px] text-slate-500">
          Arrow keys: 1px nudge (Shift: 5px)
        </div>
      </div>

      {/* Top-Left Mode & Zoom Controls */}
      <div className="absolute left-4 top-4 flex flex-wrap items-center gap-2 rounded-xl border border-slate-700 bg-slate-950/95 px-3 py-2 shadow-2xl">
        <div className="flex items-center rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-[11px] font-semibold">
          <button
            type="button"
            onClick={() => {
              setMode("outer");
              setActiveKey("near_left");
            }}
            className={`rounded-md px-2.5 py-1 transition ${
              mode === "outer" ? "bg-lime-400 text-slate-950" : "text-slate-300"
            }`}
          >
            Outer Doubles (Overscan)
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("visible4");
              setActiveKey("svc_near_left");
            }}
            className={`rounded-md px-2.5 py-1 transition ${
              mode === "visible4" ? "bg-amber-400 text-slate-950" : "text-slate-300"
            }`}
          >
            4 Visible Points (Far + Service)
          </button>
        </div>

        <div className="flex items-center gap-1.5 pl-2 text-xs text-slate-300">
          <ZoomOut className="h-3.5 w-3.5 text-slate-400" />
          <input
            type="range"
            min={0.5}
            max={1.0}
            step={0.04}
            value={zoom}
            onChange={(e) => setZoom(Number(e.target.value))}
            className="w-24 accent-lime-400"
          />
          <ZoomIn className="h-3.5 w-3.5 text-slate-400" />
          <span className="w-10 font-mono text-[11px] tabular-nums">
            {Math.round(zoom * 100)}%
          </span>
        </div>
      </div>

      {/* Bottom Floating Action Bar */}
      <div className="absolute bottom-4 left-1/2 flex -translate-x-1/2 items-center gap-2.5 rounded-xl border border-slate-700 bg-slate-950/95 px-4 py-2.5 shadow-2xl">
        <span className="hidden text-xs text-slate-300 md:inline">
          Sejajarkan garis dalam (Service/Singles/Net) dengan grid hijau •{" "}
          {ITF_COURT.HALF_DOUBLES_W_M * 2}m × {ITF_COURT.HALF_LENGTH_M * 2}m
        </span>
        <button
          type="button"
          disabled={busy}
          onClick={handleAuto}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-100 hover:bg-slate-700 disabled:opacity-50"
        >
          <Sparkles className="h-3.5 w-3.5 text-sky-400" />
          Auto-Detect
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={onCancel}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-300 hover:bg-slate-800"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Cancel
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={handleSave}
          className="inline-flex items-center gap-1.5 rounded-lg bg-lime-400 px-3.5 py-1.5 text-xs font-extrabold text-slate-950 hover:bg-lime-300 disabled:opacity-50"
        >
          <Check className="h-3.5 w-3.5" />
          {busy ? "Solving 3D..." : "Apply & Solve 3D"}
        </button>
      </div>
    </div>
  );
}
