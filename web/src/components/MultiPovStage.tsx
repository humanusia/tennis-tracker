"use client";

import React, { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import {
  COURT_WIREFRAME_3D,
  SHOT_COLORS,
  SPIN_LABELS,
  interpolateBallAtTime,
  interpolatePlayersAtTime,
  project3DToImage,
  sampleSubframeBallSpline,
} from "@/lib/courtMath";
import type {
  BallPoint,
  CourtCalibration,
  CourtCorners,
  MultiPovLayout,
  OverlayOptions,
  Project,
  ProjectAnalysis,
  ShotEvent,
  SpinType,
  WinnerPresentation,
  WinnerStyle,
} from "@/lib/types";
import { getWinnerCalloutLabel } from "@/lib/winnerKinematics";
import { CalibrationOverlay } from "./CalibrationOverlay";
import { SideViewCanvas } from "./SideViewCanvas";
import { TelemetryHud } from "./TelemetryHud";
import { TopViewCanvas } from "./TopViewCanvas";
import { CALLOUT_GRADIENTS, FRAGMENT_SHADER, VERTEX_SHADER } from "./WinnerMode3D";

function smoothstep01(edge0: number, edge1: number, x: number): number {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function hash01(seed: number): number {
  const v = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return v - Math.floor(v);
}

interface MultiPovStageProps {
  project: Project;
  analysis: ProjectAnalysis;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  layout: MultiPovLayout;
  overlays: OverlayOptions;
  currentTimeS: number;
  currentFrame: number;
  activeShot: ShotEvent | null;
  currentBall: BallPoint | null;
  calibrationMode: boolean;
  ballPinMode: boolean;
  winnerModeEnabled?: boolean;
  winnerPresentation?: WinnerPresentation;
  winnerStyle?: WinnerStyle;
  trimStartS?: number;
  trimEndS?: number;
  onAutoDetectCalibration: () => Promise<CourtCalibration>;
  onSaveCalibration: (corners: CourtCorners) => Promise<void>;
  onCancelCalibration: () => void;
  onPinBall: (frameIdx: number, u: number, v: number) => Promise<void>;
  onTimeUpdate: (t: number) => void;
  onPlayStateChange: (playing: boolean) => void;
}

export function MultiPovStage({
  project,
  analysis,
  videoRef,
  layout,
  overlays,
  currentTimeS,
  currentFrame,
  activeShot,
  currentBall,
  calibrationMode,
  ballPinMode,
  winnerModeEnabled = false,
  winnerPresentation = "replay_cut",
  winnerStyle = "spider_verse",
  trimStartS = 0,
  trimEndS,
  onAutoDetectCalibration,
  onSaveCalibration,
  onCancelCalibration,
  onPinBall,
  onTimeUpdate,
  onPlayStateChange,
}: MultiPovStageProps) {
  const arCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const glCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const glStateRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.OrthographicCamera;
    videoTex: THREE.VideoTexture;
    echoTex1: THREE.CanvasTexture;
    echoTex2: THREE.CanvasTexture;
    echoCanvas1: HTMLCanvasElement;
    echoCanvas2: HTMLCanvasElement;
    ring: Array<{ canvas: HTMLCanvasElement; vt: number; box: [number, number, number, number] }>;
    ringHead: number;
    ringCount: number;
    lastSnapVt: number;
    uniforms: Record<string, THREE.IUniform>;
  } | null>(null);

  // Compute active Mode 2 ("seamless_fx") window WITH Pre-Hit Anticipation Lead-In:
  // starts morphing 1.05s BEFORE the winner shot, reaching 100% FULL Animation FX 0.50s BEFORE contact!
  const seamlessFx = useMemo(() => {
    if (!winnerModeEnabled || winnerPresentation !== "seamless_fx" || calibrationMode) {
      return null;
    }
    const clipEnd = trimEndS ?? project.duration_s ?? 9999;
    let targets = analysis.shots.filter(
      (s) => s.is_winner && s.hit_time_s >= trimStartS - 0.25 && s.hit_time_s <= clipEnd + 0.05
    );
    if (targets.length === 0 && analysis.shots.length > 0) {
      const inClip = analysis.shots.filter(
        (s) => s.hit_time_s >= trimStartS - 0.25 && s.hit_time_s <= clipEnd + 0.05
      );
      if (inClip.length > 0) {
        targets = [inClip[inClip.length - 1]];
      }
    }

    for (const ws of targets) {
      const tInStart = Math.max(0, ws.hit_time_s - 1.05);
      const tFullStart = Math.max(tInStart, ws.hit_time_s - 0.50);
      const tHit = ws.hit_time_s;
      const tBounce =
        ws.bounce_time_s ??
        ws.hit_time_s + Math.max(0.28, (ws.end_time_s - ws.hit_time_s) * 0.65);
      let tHoldEnd = Math.max(ws.end_time_s + 0.65, ws.hit_time_s + 1.35);
      const nextShot = analysis.shots.find((s) => s.hit_time_s > ws.end_time_s + 0.16);
      if (nextShot) {
        tHoldEnd = Math.max(ws.end_time_s, Math.min(tHoldEnd, nextShot.hit_time_s - 0.42));
      }
      const tOutEnd = tHoldEnd + 0.40;

      if (currentTimeS < tInStart || currentTimeS > tOutEnd) continue;
      let fxBlend = 1.0;
      if (currentTimeS < tFullStart) {
        fxBlend = smoothstep01(tInStart, Math.max(tInStart + 0.04, tFullStart), currentTimeS);
      } else if (currentTimeS > tHoldEnd) {
        fxBlend = 1.0 - smoothstep01(tHoldEnd, tOutEnd, currentTimeS);
      }
      if (fxBlend <= 0.01) continue;

      const dtHit = currentTimeS - tHit;
      const anticipation =
        dtHit >= -0.52 && dtHit < 0 ? smoothstep01(-0.52, 0, dtHit) : 0;
      const impPulse = dtHit >= -0.02 && dtHit <= 0.34 ? Math.max(0, 1 - Math.max(0, dtHit) / 0.34) : 0;
      const shockPhase = dtHit >= 0 && dtHit <= 0.56 ? Math.min(1, dtHit / 0.56) : 0;
      const hitBall =
        interpolateBallAtTime(analysis.ball_track, tHit) ?? ws.trajectory_3d?.[0] ?? null;
      const W = project.width || 1280;
      const H = project.height || 720;
      const hitU = hitBall ? hitBall.u : W * 0.5;
      const hitV = hitBall ? hitBall.v : H * 0.5;

      const reveal =
        currentTimeS >= tFullStart
          ? 1
          : smoothstep01(tInStart, Math.max(tInStart + 0.04, tFullStart), currentTimeS);
      const odoFrac =
        currentTimeS >= tHit
          ? 1
          : 0.15 + 0.85 * smoothstep01(tInStart, Math.max(tInStart + 0.04, tHit), currentTimeS);
      const bounceReached = currentTimeS >= tBounce - 0.02;
      const bounceAge =
        currentTimeS >= tBounce - 0.02 && currentTimeS <= tBounce + 0.85
          ? Math.max(0, Math.min(1, (currentTimeS - tBounce) / 0.62))
          : -1;

      return {
        shot: ws,
        fxBlend,
        anticipation,
        impPulse,
        shockPhase,
        hitU,
        hitV,
        reveal,
        odoSpeedKmh: ws.speed_kmh * odoFrac,
        bounceReached,
        bounceAge,
      };
    }
    return null;
  }, [
    winnerModeEnabled,
    winnerPresentation,
    calibrationMode,
    analysis.shots,
    analysis.ball_track,
    currentTimeS,
    trimStartS,
    trimEndS,
    project.duration_s,
    project.width,
    project.height,
  ]);

  // Real-time 60fps WebGL2 Multi-Style Shader (Spider-Verse / Neon Broadcast / Esports Finisher)
  // + GPU Motion-Echo Afterimages directly on top of the live video during Mode 2 ("seamless_fx")!
  useEffect(() => {
    const glCanvas = glCanvasRef.current;
    const video = videoRef.current;
    if (!glCanvas || !video || !winnerModeEnabled || winnerPresentation !== "seamless_fx") {
      return;
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas: glCanvas,
        antialias: false,
        alpha: false,
        powerPreference: "high-performance",
      });
    } catch {
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const videoTex = new THREE.VideoTexture(video);
    videoTex.minFilter = THREE.LinearFilter;
    videoTex.magFilter = THREE.LinearFilter;
    videoTex.colorSpace = THREE.NoColorSpace;

    const ECHO_W = 480;
    const ECHO_H = 270;
    const makeCanvas = () => {
      const c = document.createElement("canvas");
      c.width = ECHO_W;
      c.height = ECHO_H;
      return c;
    };
    const echoCanvas1 = makeCanvas();
    const echoCanvas2 = makeCanvas();
    const echoTex1 = new THREE.CanvasTexture(echoCanvas1);
    const echoTex2 = new THREE.CanvasTexture(echoCanvas2);
    echoTex1.minFilter = THREE.LinearFilter;
    echoTex2.minFilter = THREE.LinearFilter;
    echoTex1.colorSpace = THREE.NoColorSpace;
    echoTex2.colorSpace = THREE.NoColorSpace;

    const ring = Array.from({ length: 6 }, () => ({
      canvas: makeCanvas(),
      vt: -99,
      box: [0.3, 0.2, 0.7, 0.8] as [number, number, number, number],
    }));

    const VW = project.width || 1280;
    const VH = project.height || 720;
    const uniforms: Record<string, THREE.IUniform> = {
      uVideo: { value: videoTex },
      uEcho1: { value: echoTex1 },
      uEcho2: { value: echoTex2 },
      uTexel: { value: new THREE.Vector2(1 / VW, 1 / VH) },
      uResolution: { value: new THREE.Vector2(VW, VH) },
      uCenter: { value: new THREE.Vector2(0.5, 0.5) },
      uZoom: { value: 1.0 },
      uFocusScreen: { value: new THREE.Vector2(0.5, 0.5) },
      uImpactScreen: { value: new THREE.Vector2(0.5, 0.5) },
      uPlayerBox: { value: new THREE.Vector4(0.35, 0.25, 0.65, 0.75) },
      uEcho1Box: { value: new THREE.Vector4(0.35, 0.25, 0.65, 0.75) },
      uEcho2Box: { value: new THREE.Vector4(0.35, 0.25, 0.65, 0.75) },
      uEchoStrength: { value: 0.0 },
      uImpactPulse: { value: 0.0 },
      uShockPhase: { value: 0.0 },
      uTime: { value: 0.0 },
      uStyle: { value: 0 },
    };

    const geom = new THREE.PlaneGeometry(2, 2);
    const mat = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms,
      depthTest: false,
      depthWrite: false,
    });
    scene.add(new THREE.Mesh(geom, mat));

    glStateRef.current = {
      renderer,
      scene,
      camera,
      videoTex,
      echoTex1,
      echoTex2,
      echoCanvas1,
      echoCanvas2,
      ring,
      ringHead: 0,
      ringCount: 0,
      lastSnapVt: -99,
      uniforms,
    };

    return () => {
      glStateRef.current = null;
      geom.dispose();
      mat.dispose();
      videoTex.dispose();
      echoTex1.dispose();
      echoTex2.dispose();
      renderer.dispose();
    };
  }, [winnerModeEnabled, winnerPresentation, videoRef, project.width, project.height, layout]);

  // Render live WebGL2 shader frame ONLY while inside the Seamless Winner FX window
  useEffect(() => {
    const state = glStateRef.current;
    const glCanvas = glCanvasRef.current;
    const video = videoRef.current;
    if (!state || !glCanvas || !video || !seamlessFx || seamlessFx.fxBlend <= 0.01) {
      return;
    }
    if (video.readyState < 2) return;

    const VW = project.width || 1280;
    const VH = project.height || 720;
    const rect = glCanvas.getBoundingClientRect();
    const cw = Math.max(160, Math.round(rect.width));
    const ch = Math.max(90, Math.round(rect.height));
    if (glCanvas.width !== cw || glCanvas.height !== ch) {
      state.renderer.setSize(cw, ch, false);
    }

    const playersNow = interpolatePlayersAtTime(analysis.player_tracks, currentTimeS);
    const hero = seamlessFx.shot.player === "near" ? playersNow.near : playersNow.far;
    const pBox: [number, number, number, number] = hero
      ? [
          Math.max(0, Math.min(1, hero.bbox[0] / VW)),
          Math.max(0, Math.min(1, hero.bbox[1] / VH)),
          Math.max(0, Math.min(1, hero.bbox[2] / VW)),
          Math.max(0, Math.min(1, hero.bbox[3] / VH)),
        ]
      : [
          Math.max(0, seamlessFx.hitU / VW - 0.12),
          Math.max(0, seamlessFx.hitV / VH - 0.18),
          Math.min(1, seamlessFx.hitU / VW + 0.12),
          Math.min(1, seamlessFx.hitV / VH + 0.18),
        ];

    // Snapshot video into 2-lag GPU Motion-Echo ring buffer every ~55ms
    if (Math.abs(currentTimeS - state.lastSnapVt) >= 0.055) {
      if (Math.abs(currentTimeS - state.lastSnapVt) > 0.65) {
        state.ringCount = 0;
      }
      try {
        const slot = state.ring[state.ringHead];
        const rCtx = slot.canvas.getContext("2d");
        if (rCtx) {
          rCtx.drawImage(video, 0, 0, slot.canvas.width, slot.canvas.height);
          slot.vt = currentTimeS;
          slot.box = pBox;
          state.lastSnapVt = currentTimeS;
          if (state.ringCount >= 2) {
            const i1 = (state.ringHead - 2 + state.ring.length) % state.ring.length;
            const e1 = state.echoCanvas1.getContext("2d");
            if (e1 && Math.abs(currentTimeS - state.ring[i1].vt) < 0.45) {
              e1.drawImage(state.ring[i1].canvas, 0, 0);
              state.echoTex1.needsUpdate = true;
              state.uniforms.uEcho1Box.value.set(...state.ring[i1].box);
            }
          }
          if (state.ringCount >= 4) {
            const i2 = (state.ringHead - 4 + state.ring.length) % state.ring.length;
            const e2 = state.echoCanvas2.getContext("2d");
            if (e2 && Math.abs(currentTimeS - state.ring[i2].vt) < 0.65) {
              e2.drawImage(state.ring[i2].canvas, 0, 0);
              state.echoTex2.needsUpdate = true;
              state.uniforms.uEcho2Box.value.set(...state.ring[i2].box);
            }
          }
          state.ringHead = (state.ringHead + 1) % state.ring.length;
          state.ringCount = Math.min(state.ring.length, state.ringCount + 1);
        }
      } catch {
        // ignore cross-origin canvas taint if ever encountered
      }
    }

    const focusX = 0.5 * (pBox[0] + pBox[2]);
    const focusY = 0.5 * (pBox[1] + pBox[3]);
    const styleInt =
      winnerStyle === "spider_verse" ? 0 : winnerStyle === "neon_broadcast" ? 1 : 2;
    const echoW =
      state.ringCount >= 2
        ? (0.35 + 0.65 * (1 - smoothstep01(0.12, 0.92, Math.abs(currentTimeS - (seamlessFx.shot.hit_time_s - 0.18))))) *
          seamlessFx.fxBlend
        : 0;

    state.uniforms.uResolution.value.set(cw, ch);
    state.uniforms.uFocusScreen.value.set(focusX, focusY);
    state.uniforms.uImpactScreen.value.set(seamlessFx.hitU / VW, seamlessFx.hitV / VH);
    state.uniforms.uPlayerBox.value.set(...pBox);
    state.uniforms.uEchoStrength.value = echoW;
    state.uniforms.uImpactPulse.value = seamlessFx.impPulse;
    state.uniforms.uShockPhase.value = seamlessFx.shockPhase;
    state.uniforms.uTime.value = currentTimeS;
    state.uniforms.uStyle.value = styleInt;
    state.videoTex.needsUpdate = true;
    state.renderer.render(state.scene, state.camera);
  }, [seamlessFx, currentTimeS, winnerStyle, analysis.player_tracks, project.width, project.height, videoRef]);

  // Draw AR overlay on top of the HTML5 <video> element
  useEffect(() => {
    const canvas = arCanvasRef.current;
    if (!canvas) return;
    const W = project.width || 1280;
    const H = project.height || 720;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, W, H);

    if (calibrationMode) return;

    const cal = analysis.calibration;
    const fxB = seamlessFx?.fxBlend ?? 0;

    // 0. Mode 2 ("seamless_fx") Style Atmosphere & Active Hitter Rim Aura
    if (seamlessFx && fxB > 0.01) {
      const playersNow = interpolatePlayersAtTime(analysis.player_tracks, currentTimeS);
      const hero = seamlessFx.shot.player === "near" ? playersNow.near : playersNow.far;
      const hx = hero ? 0.5 * (hero.bbox[0] + hero.bbox[2]) : seamlessFx.hitU;
      const hy = hero ? 0.5 * (hero.bbox[1] + hero.bbox[3]) : seamlessFx.hitV;
      const hr = hero
        ? Math.max(70, Math.hypot(hero.bbox[2] - hero.bbox[0], hero.bbox[3] - hero.bbox[1]) * 0.72)
        : 130;

      ctx.save();
      if (winnerStyle === "neon_broadcast") {
        // Midnight arena spotlight focusing on active winner hitter + glowing electric cyan/lime aura
        const spot = ctx.createRadialGradient(hx, hy, hr * 0.35, hx, hy, Math.max(W, H) * 0.78);
        spot.addColorStop(0, `rgba(34, 211, 238, ${(0.12 * fxB).toFixed(3)})`);
        spot.addColorStop(0.32, "rgba(8, 15, 32, 0)");
        spot.addColorStop(1, `rgba(4, 9, 22, ${(0.56 * fxB).toFixed(3)})`);
        ctx.fillStyle = spot;
        ctx.fillRect(0, 0, W, H);

        const aura = ctx.createRadialGradient(hx, hy, hr * 0.15, hx, hy, hr * 1.15);
        aura.addColorStop(0, `rgba(163, 246, 75, ${(0.22 * fxB).toFixed(3)})`);
        aura.addColorStop(0.55, `rgba(34, 211, 238, ${(0.16 * fxB).toFixed(3)})`);
        aura.addColorStop(1, "rgba(34, 211, 238, 0)");
        ctx.fillStyle = aura;
        ctx.beginPath();
        ctx.arc(hx, hy, hr * 1.15, 0, Math.PI * 2);
        ctx.fill();
      } else if (winnerStyle === "esports_finisher") {
        const vig = ctx.createRadialGradient(hx, hy, hr * 0.45, hx, hy, Math.max(W, H) * 0.8);
        vig.addColorStop(0, "rgba(255, 160, 36, 0)");
        vig.addColorStop(1, `rgba(10, 8, 18, ${(0.42 * fxB).toFixed(3)})`);
        ctx.fillStyle = vig;
        ctx.fillRect(0, 0, W, H);

        const fire = ctx.createRadialGradient(hx, hy, hr * 0.12, hx, hy, hr * 1.15);
        fire.addColorStop(0, `rgba(255, 200, 55, ${(0.26 * fxB).toFixed(3)})`);
        fire.addColorStop(0.55, `rgba(249, 115, 22, ${(0.18 * fxB).toFixed(3)})`);
        fire.addColorStop(1, "rgba(249, 115, 22, 0)");
        ctx.fillStyle = fire;
        ctx.beginPath();
        ctx.arc(hx, hy, hr * 1.15, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Spider-Verse comic cyan/magenta pop aura around hitter + outer comic frame vignette
        const pop = ctx.createRadialGradient(hx, hy, hr * 0.15, hx, hy, hr * 1.2);
        pop.addColorStop(0, `rgba(34, 211, 238, ${(0.22 * fxB).toFixed(3)})`);
        pop.addColorStop(0.6, `rgba(232, 121, 249, ${(0.14 * fxB).toFixed(3)})`);
        pop.addColorStop(1, "rgba(232, 121, 249, 0)");
        ctx.fillStyle = pop;
        ctx.beginPath();
        ctx.arc(hx, hy, hr * 1.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 1. AR Court Wireframe (upgrades to Glowing Laser Grid during Neon Broadcast Seamless FX!)
    if (overlays.show_ar_court || (seamlessFx && winnerStyle === "neon_broadcast")) {
      ctx.save();
      if (seamlessFx && winnerStyle === "neon_broadcast") {
        ctx.strokeStyle = `rgba(34, 211, 238, ${(0.35 + 0.35 * fxB).toFixed(3)})`;
        ctx.shadowColor = "#22d3ee";
        ctx.shadowBlur = 10 * fxB;
        ctx.lineWidth = 2 + 1.2 * fxB;
      } else {
        ctx.strokeStyle = "rgba(110, 231, 183, 0.35)";
        ctx.lineWidth = 2;
      }
      for (const [p1, p2] of COURT_WIREFRAME_3D) {
        const q1 = project3DToImage(p1, cal);
        const q2 = project3DToImage(p2, cal);
        if (!q1 || !q2) continue;
        ctx.beginPath();
        ctx.moveTo(q1[0], q1[1]);
        ctx.lineTo(q2[0], q2[1]);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 2. Player bounding boxes (60fps smooth)
    if (overlays.show_player_boxes) {
      const players = interpolatePlayersAtTime(analysis.player_tracks, currentTimeS);
      for (const [side, p] of [
        ["near", players.near],
        ["far", players.far],
      ] as const) {
        if (!p) continue;
        const [x1, y1, x2, y2] = p.bbox;
        ctx.strokeStyle = side === "near" ? "#38bdf8" : "#fb7185";
        ctx.lineWidth = 2.5;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.fillStyle = side === "near" ? "#38bdf8" : "#fb7185";
        ctx.font = "bold 12px system-ui, sans-serif";
        ctx.fillText(side.toUpperCase(), x1, Math.max(14, y1 - 5));
      }
    }

    // 3. Short, Thin, 60fps Sub-Frame Smooth Ball-Locked Centripetal Comet Trail (0.24s window, <=0.20s gap, zero head marker!)
    if (overlays.show_ball_trail) {
      const smoothPts = sampleSubframeBallSpline(analysis.ball_track, currentTimeS, {
        windowS: 0.24,
        maxGapS: 0.20,
        mode: "uv",
        maxJump2dPx: Math.max(260, W * 0.22),
        shots: analysis.shots,
        rallies: analysis.rallies,
        stepsPerSegment: 6,
      });

      const useYellow = (overlays.trail_color_mode ?? "yellow") === "yellow";
      const col = activeShot ? SHOT_COLORS[activeShot.shot_type] : "#bef264";

      if (smoothPts.length >= 2) {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        const total = Math.max(1, smoothPts.length - 1);
        const normalWeight = Math.max(0, 1 - fxB);
        if (normalWeight > 0.01) {
          for (let i = 1; i < smoothPts.length; i++) {
            const [x0, y0] = smoothPts[i - 1];
            const [x1, y1] = smoothPts[i];
            const frac = i / total;
            const taper = Math.pow(frac, 1.35);
            const alpha = taper * normalWeight;
            if (useYellow) {
              // Ultra-subtle tight glow (<= 3.4px)
              ctx.strokeStyle = "#c8e822";
              ctx.globalAlpha = 0.12 * alpha;
              ctx.lineWidth = 1.2 + 2.2 * taper;
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();

              // Crisp thin core tapered 0.8px -> 2.3px (zero head marker)
              ctx.strokeStyle = "#d8f42e";
              ctx.globalAlpha = (0.08 + 0.84 * taper) * normalWeight;
              ctx.lineWidth = 0.8 + 1.5 * taper;
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();
            } else {
              ctx.strokeStyle = col;
              ctx.globalAlpha = 0.11 * alpha;
              ctx.lineWidth = 1.2 + 2.2 * taper;
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();

              ctx.strokeStyle = col;
              ctx.globalAlpha = (0.10 + 0.84 * taper) * normalWeight;
              ctx.lineWidth = 0.8 + 1.5 * taper;
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();
            }
          }
        }

        // Mode 2 ("seamless_fx"): Blazing 3-Layer Energy Comet + Flying Sparks
        if (seamlessFx && fxB > 0.01) {
          const auraHex =
            winnerStyle === "spider_verse"
              ? "#f43f5e"
              : winnerStyle === "neon_broadcast"
              ? "#22d3ee"
              : "#f97316";
          const bodyHex =
            winnerStyle === "spider_verse"
              ? "#fde047"
              : winnerStyle === "neon_broadcast"
              ? "#bef264"
              : "#fbbf24";
          for (let i = 1; i < smoothPts.length; i++) {
            const [x0, y0] = smoothPts[i - 1];
            const [x1, y1] = smoothPts[i];
            const frac = i / total;
            const a = Math.pow(frac, 1.25);
            ctx.strokeStyle = auraHex;
            ctx.globalAlpha = 0.34 * a * fxB;
            ctx.lineWidth = 3.2 + 9.0 * a;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();

            ctx.strokeStyle = bodyHex;
            ctx.globalAlpha = (0.16 + 0.78 * a) * fxB;
            ctx.lineWidth = 1.2 + 3.8 * a;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();

            if (frac > 0.38) {
              ctx.strokeStyle = "#ffffff";
              ctx.globalAlpha = 0.85 * a * fxB;
              ctx.lineWidth = 0.7 + 1.5 * a;
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();
            }
          }

          const nSparks = currentTimeS >= seamlessFx.shot.hit_time_s ? 16 : 8;
          for (let s = 0; s < nSparks; s++) {
            const idxP = Math.max(
              0,
              Math.min(
                smoothPts.length - 1,
                Math.round((0.3 + 0.68 * hash01(s * 17.3 + currentFrame * 0.7)) * (smoothPts.length - 1))
              )
            );
            const [px, py] = smoothPts[idxP];
            const ph = ((currentTimeS * 2.4) + hash01(s * 31.1)) % 1.0;
            const ang = hash01(s * 53.7) * Math.PI * 2;
            const drift = ph * 18;
            ctx.fillStyle = s % 2 === 0 ? bodyHex : auraHex;
            ctx.globalAlpha = (1 - ph) * 0.85 * fxB;
            ctx.beginPath();
            ctx.arc(
              px + Math.cos(ang) * drift,
              py + Math.sin(ang) * drift + ph * ph * 8,
              Math.max(1.2, 3.2 * (1 - ph)),
              0,
              Math.PI * 2
            );
            ctx.fill();
          }
        }
        ctx.restore();
      }
    }

    // 5. Mode 2 ("seamless_fx"): Impact Shockwave + Manga Speed-Lines + Star/Lightning + 3D Bounce Pillar
    if (seamlessFx && fxB > 0.01) {
      const { hitU, hitV, impPulse, shockPhase, bounceAge, shot } = seamlessFx;
      ctx.save();
      if (shockPhase > 0.02 && shockPhase < 0.96) {
        ctx.strokeStyle = winnerStyle === "neon_broadcast" ? "#22d3ee" : "#fde047";
        ctx.globalAlpha = (1 - shockPhase) * 0.62 * fxB;
        ctx.lineWidth = Math.max(2, 5 * (1 - shockPhase));
        ctx.beginPath();
        ctx.arc(hitU, hitV, Math.max(8, shockPhase * Math.min(W, H) * 0.56), 0, Math.PI * 2);
        ctx.stroke();
      }

      if (impPulse > 0.05) {
        const exp = 1 - impPulse;
        const diag = Math.hypot(W, H) * 0.55;
        ctx.strokeStyle =
          winnerStyle === "neon_broadcast"
            ? "#bef264"
            : winnerStyle === "esports_finisher"
            ? "#fbbf24"
            : "#22d3ee";
        ctx.globalAlpha = impPulse * 0.55 * fxB;
        for (let r = 0; r < 28; r++) {
          const ang = (r / 28) * Math.PI * 2 + 0.11;
          const rIn = diag * (0.48 + 0.08 * hash01(r * 9.1));
          const rOut = diag * 1.15;
          ctx.lineWidth = r % 3 === 0 ? 2 : 1;
          ctx.beginPath();
          ctx.moveTo(hitU + Math.cos(ang) * rIn, hitV + Math.sin(ang) * rIn);
          ctx.lineTo(hitU + Math.cos(ang) * rOut, hitV + Math.sin(ang) * rOut);
          ctx.stroke();
        }

        if (winnerStyle === "esports_finisher") {
          for (let b = 0; b < 7; b++) {
            const baseA = (b / 7) * Math.PI * 2 + exp * 0.5;
            ctx.strokeStyle = b % 2 === 0 ? "#fde047" : "#fb7185";
            ctx.lineWidth = 2.2;
            ctx.globalAlpha = impPulse * 0.9 * fxB;
            ctx.beginPath();
            ctx.moveTo(hitU + Math.cos(baseA) * 6, hitV + Math.sin(baseA) * 6);
            for (let seg = 1; seg <= 4; seg++) {
              const rr = 9 + seg * (11 + 13 * exp);
              const jit = (hash01(b * 19 + seg * 7 + currentFrame) - 0.5) * 0.45;
              ctx.lineTo(hitU + Math.cos(baseA + jit) * rr, hitV + Math.sin(baseA + jit) * rr);
            }
            ctx.stroke();
          }
        } else {
          const nRays = winnerStyle === "spider_verse" ? 12 : 8;
          for (let k = 0; k < nRays; k++) {
            const ang = (k / nRays) * Math.PI * 2 + 0.2;
            const r0 = 7 + 14 * exp;
            const r1 = 22 + (k % 2 === 0 ? 38 : 26) * exp;
            ctx.strokeStyle =
              winnerStyle === "spider_verse" && k % 3 === 0 ? "#22d3ee" : "#fef08a";
            ctx.lineWidth = k % 2 === 0 ? 3 : 2;
            ctx.globalAlpha = impPulse * 0.88 * fxB;
            ctx.beginPath();
            ctx.moveTo(hitU + Math.cos(ang) * r0, hitV + Math.sin(ang) * r0);
            ctx.lineTo(hitU + Math.cos(ang) * r1, hitV + Math.sin(ang) * r1);
            ctx.stroke();
          }
        }

        ctx.fillStyle = "#ffffff";
        ctx.globalAlpha = impPulse * 0.85 * fxB;
        ctx.beginPath();
        ctx.arc(hitU, hitV, Math.max(5, 16 * impPulse), 0, Math.PI * 2);
        ctx.fill();
      }

      if (bounceAge >= 0 && shot.bounce_pos_m) {
        const bCenter = project3DToImage([shot.bounce_pos_m[0], shot.bounce_pos_m[1], 0], cal);
        if (bCenter) {
          const isIn = shot.in_bounds !== false;
          const bCol = !isIn
            ? "#ef4444"
            : winnerStyle === "neon_broadcast"
            ? "#22d3ee"
            : winnerStyle === "esports_finisher"
            ? "#fbbf24"
            : "#4ade80";
          for (const [rM, lw] of [
            [0.18 + 1.35 * bounceAge, 3],
            [0.1 + 0.9 * Math.max(0, bounceAge - 0.12), 2],
          ] as const) {
            ctx.strokeStyle = bCol;
            ctx.lineWidth = lw;
            ctx.globalAlpha = Math.max(0.22, 0.88 - 0.62 * bounceAge) * fxB;
            ctx.beginPath();
            for (let k = 0; k <= 28; k++) {
              const ang = (k / 28) * Math.PI * 2;
              const q = project3DToImage(
                [
                  shot.bounce_pos_m[0] + Math.cos(ang) * rM,
                  shot.bounce_pos_m[1] + Math.sin(ang) * rM,
                  0.01,
                ],
                cal
              );
              if (!q) continue;
              if (k === 0) ctx.moveTo(q[0], q[1]);
              else ctx.lineTo(q[0], q[1]);
            }
            ctx.stroke();
          }

          if (bounceAge < 0.45) {
            const pH = 50 + 54 * (1 - bounceAge);
            const grad = ctx.createLinearGradient(bCenter[0], bCenter[1], bCenter[0], bCenter[1] - pH);
            grad.addColorStop(0, bCol);
            grad.addColorStop(1, "rgba(255,255,255,0)");
            ctx.fillStyle = grad;
            ctx.globalAlpha = (1 - bounceAge / 0.45) * 0.72 * fxB;
            ctx.beginPath();
            ctx.moveTo(bCenter[0] - 7, bCenter[1]);
            ctx.lineTo(bCenter[0] + 7, bCenter[1]);
            ctx.lineTo(bCenter[0] + 2, bCenter[1] - pH);
            ctx.lineTo(bCenter[0] - 2, bCenter[1] - pH);
            ctx.closePath();
            ctx.fill();
          }
        }
      }
      ctx.restore();
    }
  }, [
    project.width,
    project.height,
    analysis,
    overlays,
    currentTimeS,
    currentFrame,
    activeShot,
    calibrationMode,
    seamlessFx,
    winnerStyle,
  ]);

  const handleVideoAreaClick = async (e: React.MouseEvent<HTMLDivElement>) => {
    if (!ballPinMode || calibrationMode) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const u = ((e.clientX - rect.left) / rect.width) * (project.width || 1280);
    const v = ((e.clientY - rect.top) / rect.height) * (project.height || 720);
    await onPinBall(currentFrame, u, v);
  };

  const shotsSoFar = analysis.shots.filter((s) => s.hit_frame <= currentFrame).length;

  // Map wire spin "slice" -> user-facing "BACKSPIN" for HUD display while keeping wire schema untouched
  const hudActiveShot = useMemo<ShotEvent | null>(() => {
    if (!activeShot) return null;
    if (activeShot.spin === "slice") {
      return { ...activeShot, spin: "backspin" as SpinType };
    }
    return activeShot;
  }, [activeShot]);

  // Live CSS filter & anchored micro-punch impact transform for Mode 2 ("seamless_fx")
  const seamlessVideoFilter = useMemo(() => {
    if (!seamlessFx) return undefined;
    const b = seamlessFx.fxBlend;
    if (winnerStyle === "spider_verse") {
      return `saturate(${(1 + 0.68 * b).toFixed(2)}) contrast(${(1 + 0.30 * b).toFixed(2)}) brightness(${(1 + 0.04 * b).toFixed(2)})`;
    }
    if (winnerStyle === "neon_broadcast") {
      return `saturate(${(1 + 0.22 * b).toFixed(2)}) contrast(${(1 + 0.36 * b).toFixed(2)}) brightness(${(1 - 0.24 * b).toFixed(2)})`;
    }
    return `saturate(${(1 + 0.48 * b).toFixed(2)}) contrast(${(1 + 0.42 * b).toFixed(2)}) brightness(${(1 + 0.02 * b).toFixed(2)})`;
  }, [seamlessFx, winnerStyle]);

  const seamlessTransformStyle = useMemo<React.CSSProperties | undefined>(() => {
    if (!seamlessFx || (seamlessFx.impPulse <= 0.01 && seamlessFx.anticipation <= 0.01)) {
      return undefined;
    }
    const W = project.width || 1280;
    const H = project.height || 720;
    const ox = Math.max(5, Math.min(95, (seamlessFx.hitU / W) * 100));
    const oy = Math.max(5, Math.min(95, (seamlessFx.hitV / H) * 100));
    const zoom =
      1 +
      0.036 * seamlessFx.anticipation +
      0.045 * Math.sin(seamlessFx.impPulse * Math.PI * 0.5);
    let sx = 0;
    let sy = 0;
    if (seamlessFx.impPulse > 0.01) {
      const step = (1 - seamlessFx.impPulse) * 8;
      const damp = Math.exp(-step * 0.38) * 5;
      sx = Math.sin(step * 2.4) * damp;
      sy = Math.cos(step * 1.95) * damp;
    }
    return {
      transformOrigin: `${ox.toFixed(1)}% ${oy.toFixed(1)}%`,
      transform: `scale(${zoom.toFixed(4)}) translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px)`,
    };
  }, [seamlessFx, project.width, project.height]);

  const seamlessCalloutGradient = seamlessFx
    ? CALLOUT_GRADIENTS[winnerStyle][seamlessFx.shot.shot_type] ||
      CALLOUT_GRADIENTS[winnerStyle].unknown
    : "";

  const videoStage = (
    <div
      onClick={handleVideoAreaClick}
      style={{
        aspectRatio: `${project.width || 16} / ${project.height || 9}`,
      }}
      className={`relative w-full overflow-hidden rounded-xl border bg-black transition-colors ${
        seamlessFx ? "border-amber-400/70" : "border-slate-800"
      } ${ballPinMode && !calibrationMode ? "cursor-crosshair ring-2 ring-lime-400/70" : ""}`}
    >
      <div className="relative h-full w-full" style={seamlessTransformStyle}>
        <video
          ref={videoRef}
          src={project.video_url}
          playsInline
          preload="auto"
          crossOrigin={
            project.video_url.startsWith("http") ? "anonymous" : undefined
          }
          onTimeUpdate={(e) => onTimeUpdate(e.currentTarget.currentTime)}
          onPlay={() => onPlayStateChange(true)}
          onPause={() => onPlayStateChange(false)}
          onEnded={() => onPlayStateChange(false)}
          style={seamlessVideoFilter ? { filter: seamlessVideoFilter } : undefined}
          className="h-full w-full object-contain"
        />
        {winnerModeEnabled && winnerPresentation === "seamless_fx" && (
          <canvas
            ref={glCanvasRef}
            style={{
              opacity: seamlessFx ? seamlessFx.fxBlend : 0,
            }}
            className="pointer-events-none absolute inset-0 h-full w-full"
          />
        )}
        <canvas
          ref={arCanvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full"
        />
      </div>
      {seamlessFx && (
        <div
          style={{
            opacity: seamlessFx.fxBlend,
            transform: `translateY(${((1 - seamlessFx.reveal) * -14).toFixed(1)}px) scale(${
              seamlessFx.impPulse > 0.35 ? 1.06 : 1
            })`,
          }}
          className={`pointer-events-none absolute top-3 z-10 flex flex-col items-center transition-transform duration-75 ${
            layout === "pip_overlay" && overlays.show_top_view
              ? "left-3 right-40"
              : "inset-x-3"
          }`}
        >
          <div
            className={`bg-gradient-to-r ${seamlessCalloutGradient} bg-clip-text text-center text-lg font-black uppercase tracking-tight text-transparent drop-shadow-[0_3px_10px_rgba(0,0,0,0.95)] sm:text-2xl`}
          >
            {getWinnerCalloutLabel(seamlessFx.shot)}
          </div>
          <div
            className={`mt-1 inline-flex items-center gap-2 rounded-full border bg-slate-950/90 px-3.5 py-0.5 shadow-xl ${
              seamlessFx.impPulse > 0.35 ? "border-amber-300" : "border-cyan-400/70"
            }`}
          >
            <span className="font-mono text-sm font-black text-lime-300 tabular-nums sm:text-base">
              {Math.round(seamlessFx.odoSpeedKmh)} km/h
            </span>
            {seamlessFx.shot.spin && seamlessFx.shot.spin !== "unknown" && (
              <span className="rounded border border-slate-700 bg-slate-900/90 px-1.5 py-0.5 text-[10px] font-extrabold tracking-wider text-sky-300">
                {SPIN_LABELS[seamlessFx.shot.spin]}
              </span>
            )}
            {seamlessFx.shot.in_bounds !== false && (
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-black tracking-wider ${
                  seamlessFx.bounceReached
                    ? "border border-emerald-400 bg-emerald-500/25 text-emerald-300"
                    : "border border-emerald-700 bg-emerald-950/70 text-emerald-500"
                }`}
              >
                IN
              </span>
            )}
          </div>
        </div>
      )}
      {ballPinMode && !calibrationMode && (
        <div className="pointer-events-none absolute left-3 top-3 rounded-lg border border-lime-400/60 bg-slate-950/90 px-2.5 py-1 text-[11px] font-semibold text-lime-300">
          Ball Pin Mode: Click on the ball in frame #{currentFrame} to correct 3D track
        </div>
      )}
      {calibrationMode && (
        <CalibrationOverlay
          videoWidth={project.width || 1280}
          videoHeight={project.height || 720}
          videoRef={videoRef}
          calibration={analysis.calibration}
          onAutoDetect={onAutoDetectCalibration}
          onSave={onSaveCalibration}
          onCancel={onCancelCalibration}
        />
      )}
    </div>
  );

  if (layout === "pip_overlay") {
    return (
      <div className="space-y-3">
        <div className="relative">
          {videoStage}
          {overlays.show_top_view && (
            <div className="pointer-events-none absolute right-3 top-3 hidden h-52 w-36 opacity-90 shadow-2xl md:block">
              <TopViewCanvas
                analysis={analysis}
                currentTimeS={currentTimeS}
                currentFrame={currentFrame}
                activeShot={activeShot}
                currentBall={currentBall}
                overlays={overlays}
              />
            </div>
          )}
          {overlays.show_side_view && (
            <div className="pointer-events-none absolute bottom-3 left-3 hidden h-32 w-64 opacity-90 shadow-2xl md:block">
              <SideViewCanvas
                analysis={analysis}
                currentTimeS={currentTimeS}
                activeShot={activeShot}
                currentBall={currentBall}
                overlays={overlays}
              />
            </div>
          )}
        </div>
        <TelemetryHud
          activeShot={hudActiveShot}
          currentBall={currentBall}
          currentTimeS={currentTimeS}
          shotsSoFar={shotsSoFar}
          overlays={overlays}
        />
      </div>
    );
  }

  if (layout === "dual_tactical") {
    return (
      <div className="space-y-3">
        {/* Keep hidden video element mounted for synced playback */}
        <div className="sr-only">{videoStage}</div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
          <div className="h-[380px] md:col-span-5">
            <TopViewCanvas
              analysis={analysis}
              currentTimeS={currentTimeS}
              currentFrame={currentFrame}
              activeShot={activeShot}
              currentBall={currentBall}
              overlays={overlays}
            />
          </div>
          <div className="h-[380px] md:col-span-7">
            <SideViewCanvas
              analysis={analysis}
              currentTimeS={currentTimeS}
              activeShot={activeShot}
              currentBall={currentBall}
              overlays={overlays}
            />
          </div>
        </div>
        <TelemetryHud
          activeShot={hudActiveShot}
          currentBall={currentBall}
          currentTimeS={currentTimeS}
          shotsSoFar={shotsSoFar}
          overlays={overlays}
        />
      </div>
    );
  }

  if (layout === "vertical_reel") {
    return (
      <div className="mx-auto max-w-[460px] space-y-2 rounded-2xl border border-slate-800 bg-[#0b1120] p-3 shadow-2xl">
        <div className="flex items-center justify-between px-1 text-[10px] font-bold uppercase tracking-wider text-slate-400">
          <span>9:16 Social Reel Preview</span>
          <span className="text-lime-300">Landscape Top + Side Sync</span>
        </div>
        {videoStage}
        <TelemetryHud
          activeShot={hudActiveShot}
          currentBall={currentBall}
          currentTimeS={currentTimeS}
          shotsSoFar={shotsSoFar}
          overlays={overlays}
        />
        <div className="flex flex-col gap-2">
          {overlays.show_top_view && (
            <div className="h-44 w-full">
              <TopViewCanvas
                analysis={analysis}
                currentTimeS={currentTimeS}
                currentFrame={currentFrame}
                activeShot={activeShot}
                currentBall={currentBall}
                overlays={overlays}
                landscape
              />
            </div>
          )}
          {overlays.show_side_view && (
            <div className="h-40 w-full">
              <SideViewCanvas
                analysis={analysis}
                currentTimeS={currentTimeS}
                activeShot={activeShot}
                currentBall={currentBall}
                overlays={overlays}
              />
            </div>
          )}
        </div>
      </div>
    );
  }

  // Default: broadcast_3panel or split_analytical
  const isSplit = layout === "split_analytical";
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        <div className={isSplit ? "lg:col-span-7" : "lg:col-span-8"}>
          {videoStage}
        </div>
        <div
          className={`flex flex-col gap-3 ${
            isSplit ? "lg:col-span-5" : "lg:col-span-4"
          }`}
        >
          {overlays.show_top_view && (
            <div className="h-56 flex-1 lg:min-h-[210px]">
              <TopViewCanvas
                analysis={analysis}
                currentTimeS={currentTimeS}
                currentFrame={currentFrame}
                activeShot={activeShot}
                currentBall={currentBall}
                overlays={overlays}
              />
            </div>
          )}
          {overlays.show_side_view && (
            <div className="h-44 flex-1 lg:min-h-[170px]">
              <SideViewCanvas
                analysis={analysis}
                currentTimeS={currentTimeS}
                activeShot={activeShot}
                currentBall={currentBall}
                overlays={overlays}
              />
            </div>
          )}
        </div>
      </div>
      <TelemetryHud
        activeShot={hudActiveShot}
        currentBall={currentBall}
        currentTimeS={currentTimeS}
        shotsSoFar={shotsSoFar}
        overlays={overlays}
      />
    </div>
  );
}
