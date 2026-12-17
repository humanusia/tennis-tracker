"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Flame, Pause, Play, RotateCcw, Sparkles, Trophy, Volume2, VolumeX, X, Zap } from "lucide-react";
import {
  COURT_WIREFRAME_3D,
  SHOT_COLORS,
  interpolateBallAtTime,
  interpolatePlayersAtTime,
  project3DToImage,
} from "@/lib/courtMath";
import type {
  Handedness,
  Project,
  ProjectAnalysis,
  ShotEvent,
  WinnerPresentation,
  WinnerStyle,
} from "@/lib/types";
import { getWinnerCalloutLabel } from "@/lib/winnerKinematics";

interface WinnerMode3DProps {
  project: Project;
  shot: ShotEvent;
  analysis: ProjectAnalysis;
  nearHandedness: Handedness;
  farHandedness: Handedness;
  autoTriggered?: boolean;
  styleMode?: WinnerStyle;
  onStyleModeChange?: (style: WinnerStyle) => void;
  onClose: () => void;
}

type CameraZoomMode = "dynamic" | "full";

export const WINNER_PRESENTATION_OPTIONS: Array<{
  id: WinnerPresentation;
  label: string;
  badge: string;
  desc: string;
}> = [
  {
    id: "replay_cut",
    label: "Cinematic Replay Scene",
    badge: "Mode 1 • Dedicated Replay",
    desc: "Scene replay slow-mo khusus setelah poin selesai dengan auto-zoom sinematik",
  },
  {
    id: "seamless_fx",
    label: "Seamless In-Video FX",
    badge: "Mode 2 • 1 Continuous Scene",
    desc: "Menyatu 1 scene di video utama tanpa cut — otomatis berubah jadi spesial efek saat winner shot",
  },
];

export const WINNER_STYLE_OPTIONS: Array<{
  id: WinnerStyle;
  label: string;
  badge: string;
  desc: string;
}> = [
  {
    id: "spider_verse",
    label: "Spider-Verse",
    badge: "Anime / Comic",
    desc: "Cel-art tegas, halftone komik, RGB split & manga speed-lines",
  },
  {
    id: "neon_broadcast",
    label: "Neon Broadcast",
    badge: "Nike / ESPN",
    desc: "Arena gelap dramatis, aura neon pemain & laser line lapangan",
  },
  {
    id: "esports_finisher",
    label: "Esports Finisher",
    badge: "High Energy",
    desc: "Kontras tinggi, petir/api energi di kontak raket & shockwave 3D",
  },
];

export const CALLOUT_GRADIENTS: Record<WinnerStyle, Record<string, string>> = {
  spider_verse: {
    forehand: "from-cyan-300 via-yellow-300 to-pink-400",
    backhand: "from-fuchsia-300 via-cyan-300 to-yellow-300",
    serve: "from-yellow-200 via-amber-300 to-rose-400",
    volley: "from-rose-300 via-yellow-300 to-cyan-300",
    overhead: "from-amber-200 via-orange-400 to-pink-400",
    slice: "from-emerald-300 via-cyan-300 to-yellow-300",
    unknown: "from-cyan-300 via-yellow-300 to-pink-400",
  },
  neon_broadcast: {
    forehand: "from-sky-300 via-cyan-200 to-lime-300",
    backhand: "from-violet-300 via-sky-300 to-emerald-300",
    serve: "from-lime-200 via-emerald-300 to-cyan-300",
    volley: "from-cyan-200 via-sky-300 to-lime-300",
    overhead: "from-amber-200 via-lime-300 to-cyan-300",
    slice: "from-emerald-200 via-teal-300 to-sky-300",
    unknown: "from-sky-300 via-cyan-200 to-lime-300",
  },
  esports_finisher: {
    forehand: "from-amber-200 via-orange-400 to-rose-500",
    backhand: "from-fuchsia-300 via-rose-400 to-amber-300",
    serve: "from-yellow-200 via-orange-400 to-red-500",
    volley: "from-amber-200 via-rose-400 to-fuchsia-400",
    overhead: "from-yellow-200 via-amber-400 to-red-500",
    slice: "from-amber-200 via-lime-300 to-orange-400",
    unknown: "from-amber-200 via-orange-400 to-rose-500",
  },
};

export const VERTEX_SHADER = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

// Multi-Style 60fps Video-to-Animation Fragment Shader with:
//   0 = Spider-Verse / Anime Impact (bold cel bands, rotated Ben-Day halftone dots, thick comic ink, RGB chromatic split, speed-lines)
//   1 = Neon Broadcast Pro (moody dark arena spotlight, glowing electric cyan/lime rim aura on player silhouette)
//   2 = Esports Finisher (HDR obsidian-gold contrast, fiery plasma rim energy, propagating radial refraction shockwave)
// Plus real-pixel GPU Swing Motion-Echo Afterimages (uEcho1, uEcho2) with zero rectangular box artifacts!
export const FRAGMENT_SHADER = `
precision highp float;

uniform sampler2D uVideo;
uniform sampler2D uEcho1;
uniform sampler2D uEcho2;
uniform vec2 uTexel;
uniform vec2 uResolution;
uniform vec2 uCenter;        // Top-down normalized camera center [0..1]
uniform float uZoom;         // Dynamic zoom >= 1.0
uniform vec2 uFocusScreen;   // Top-down spotlight center on screen [0..1]
uniform vec2 uImpactScreen;  // Top-down impact point on screen [0..1]
uniform vec4 uPlayerBox;     // Active hitter bbox in source normalized [x1, y1, x2, y2]
uniform vec4 uEcho1Box;      // Echo 1 hitter bbox in source normalized [x1, y1, x2, y2]
uniform vec4 uEcho2Box;      // Echo 2 hitter bbox in source normalized [x1, y1, x2, y2]
uniform float uEchoStrength; // [0..1] motion-echo visibility
uniform float uImpactPulse;  // [0..1] peak at racket-ball contact
uniform float uShockPhase;   // [0..1] expanding shockwave phase after impact
uniform float uTime;
uniform int uStyle;          // 0 = spider_verse, 1 = neon_broadcast, 2 = esports_finisher

varying vec2 vUv;

float luma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 sampleSrc(vec2 tdUv) {
  vec2 c = clamp(tdUv, vec2(0.001), vec2(0.999));
  return texture2D(uVideo, vec2(c.x, 1.0 - c.y)).rgb;
}

vec3 sampleEcho1(vec2 tdUv) {
  vec2 c = clamp(tdUv, vec2(0.001), vec2(0.999));
  return texture2D(uEcho1, vec2(c.x, 1.0 - c.y)).rgb;
}

vec3 sampleEcho2(vec2 tdUv) {
  vec2 c = clamp(tdUv, vec2(0.001), vec2(0.999));
  return texture2D(uEcho2, vec2(c.x, 1.0 - c.y)).rgb;
}

float boxFeather(vec2 uv, vec4 b, float pad) {
  vec2 center = 0.5 * (b.xy + b.zw);
  vec2 halfSz = max(vec2(0.02), 0.5 * (b.zw - b.xy) + vec2(pad));
  vec2 d = (uv - center) / halfSz;
  float r = length(d);
  return 1.0 - smoothstep(0.62, 1.05, r);
}

vec3 bilateralSmooth(vec2 uv, vec2 stepPx, float rangeSigma) {
  vec3 c0 = sampleSrc(uv);
  vec3 acc = c0 * 2.0;
  float wSum = 2.0;

  vec2 offs[8];
  offs[0] = vec2( 1.0,  0.0);
  offs[1] = vec2(-1.0,  0.0);
  offs[2] = vec2( 0.0,  1.0);
  offs[3] = vec2( 0.0, -1.0);
  offs[4] = vec2( 1.0,  1.0);
  offs[5] = vec2(-1.0,  1.0);
  offs[6] = vec2( 1.0, -1.0);
  offs[7] = vec2(-1.0, -1.0);

  for (int i = 0; i < 8; i++) {
    vec3 ci = sampleSrc(uv + offs[i] * stepPx);
    vec3 d = ci - c0;
    float w = exp(-dot(d, d) / max(0.001, rangeSigma)) * (i < 4 ? 1.0 : 0.72);
    acc += ci * w;
    wSum += w;
  }
  return acc / wSum;
}

float sobelEdge(vec2 uv, vec2 t) {
  float tl = luma(sampleSrc(uv + vec2(-t.x, -t.y)));
  float tc = luma(sampleSrc(uv + vec2( 0.0, -t.y)));
  float tr = luma(sampleSrc(uv + vec2( t.x, -t.y)));
  float ml = luma(sampleSrc(uv + vec2(-t.x,  0.0)));
  float mr = luma(sampleSrc(uv + vec2( t.x,  0.0)));
  float bl = luma(sampleSrc(uv + vec2(-t.x,  t.y)));
  float bc = luma(sampleSrc(uv + vec2( 0.0,  t.y)));
  float br = luma(sampleSrc(uv + vec2( t.x,  t.y)));
  float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
  float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
  return sqrt(gx * gx + gy * gy);
}

vec3 adjustSat(vec3 c, float sat) {
  float y = luma(c);
  return mix(vec3(y), c, sat);
}

void main() {
  vec2 screenTd = vec2(vUv.x, 1.0 - vUv.y);

  // Expanding refraction shockwave distortion radiating from racket-ball contact!
  vec2 aspectVec = vec2(uResolution.x / max(1.0, uResolution.y), 1.0);
  vec2 deltaImp = (screenTd - uImpactScreen) * aspectVec;
  float distImp = length(deltaImp);
  float shockRing = 0.0;
  vec2 shockOffset = vec2(0.0);
  if (uShockPhase > 0.005 && uShockPhase < 0.99) {
    float radius = uShockPhase * 0.78;
    float band = exp(-pow((distImp - radius) / 0.038, 2.0)) * (1.0 - uShockPhase);
    shockRing = band;
    vec2 dir = distImp > 0.001 ? normalize(screenTd - uImpactScreen) : vec2(0.0);
    shockOffset = dir * band * 0.014;
  }

  vec2 srcTd = uCenter + (screenTd + shockOffset - vec2(0.5)) / max(1.0, uZoom);
  vec2 texStep = uTexel * mix(1.5, 1.05, clamp((uZoom - 1.0) / 1.4, 0.0, 1.0));

  vec3 raw = sampleSrc(srcTd);
  vec3 smoothCol = bilateralSmooth(srcTd, texStep * 1.6, 0.038);
  float edge = sobelEdge(srcTd, texStep);
  float playerMask = boxFeather(srcTd, uPlayerBox, 0.045);

  vec3 col = raw;

  if (uStyle == 0) {
    // === VERSION 1: SPIDER-VERSE / ANIME IMPACT ===
    // Chromatic RGB split pulsing around contact & outer comic edges
    float chromaAmt = (0.0022 + 0.0075 * uImpactPulse) / max(1.0, uZoom * 0.65);
    vec2 chromaDir = normalize(screenTd - uImpactScreen + vec2(0.0001));
    float rCh = sampleSrc(srcTd + chromaDir * chromaAmt).r;
    float bCh = sampleSrc(srcTd - chromaDir * chromaAmt).b;
    vec3 baseRgb = mix(smoothCol, vec3(rCh, smoothCol.g, bCh), 0.42 + 0.48 * uImpactPulse);

    // Bold 4.5-band comic cel shading + high vibrancy
    float lum = luma(baseRgb);
    float levels = 4.5;
    float qFloor = floor(lum * levels) / levels;
    float qFrac = fract(lum * levels);
    float qCel = qFloor + smoothstep(0.28, 0.72, qFrac) / levels;
    vec3 cel = baseRgb * (mix(lum, qCel, 0.78) / max(0.035, lum));
    cel = adjustSat(cel, 1.48);
    cel = pow(clamp(cel, 0.0, 1.0), vec3(0.92));

    // Authentic 45-degree rotated Ben-Day Comic Halftone Dots in shadows & midtones!
    vec2 pxCoord = screenTd * uResolution;
    float s45 = 0.7071;
    vec2 rotPx = vec2(pxCoord.x * s45 - pxCoord.y * s45, pxCoord.x * s45 + pxCoord.y * s45);
    float dotFreq = 0.92;
    float dotWave = 0.5 + 0.25 * sin(rotPx.x * dotFreq) + 0.25 * cos(rotPx.y * dotFreq);
    float shadowWeight = (1.0 - smoothstep(0.22, 0.74, lum));
    float halftone = smoothstep(dotWave - 0.15, dotWave + 0.15, 0.55 - shadowWeight * 0.35);
    cel *= mix(0.76, 1.04, halftone);
    // Subtle cyan/magenta comic offset tint in deep shadows
    cel += vec3(-0.02, 0.03, 0.08) * shadowWeight * (1.0 - halftone) * 0.55;

    // Pop vibrant rim accent on active player edges + thick dark comic ink contours
    float cyanRim = smoothstep(0.16, 0.38, sobelEdge(srcTd + vec2(texStep.x * 1.5, 0.0), texStep)) * playerMask;
    cel = mix(cel, vec3(0.15, 0.92, 1.0), cyanRim * 0.42);

    float ink = smoothstep(0.13, 0.34, edge);
    col = mix(cel, vec3(0.03, 0.04, 0.08), ink * 0.88);
  } else if (uStyle == 1) {
    // === VERSION 2: NEON BROADCAST PRO (NIKE / ESPN) ===
    // Darkened dramatic midnight-navy arena outside the spotlighted hitter & ball
    vec2 dFocus = (screenTd - uFocusScreen) * vec2(1.2, 1.0);
    float spot = 1.0 - smoothstep(0.16, 0.72, length(dFocus));

    vec3 arenaDark = adjustSat(smoothCol, 0.58) * vec3(0.32, 0.40, 0.56);
    vec3 heroLit = clamp(adjustSat(raw, 1.28) * 1.14, 0.0, 1.0);
    float heroWeight = clamp(max(spot * 0.88, playerMask * 0.95), 0.0, 1.0);
    vec3 stage = mix(arenaDark, heroLit, heroWeight);

    // Preserve vivid optic-yellow tennis ball anywhere on court!
    float yExcess = 0.5 * (raw.r + raw.g) - raw.b;
    float ballMask = smoothstep(0.16, 0.34, yExcess) * smoothstep(0.50, 0.80, raw.g);
    stage = mix(stage, clamp(raw * 1.30, 0.0, 1.0), ballMask);

    // Electric Cyan + Neon Lime Rim-Light Aura wrapping the real player's body & racket!
    float rimWide = smoothstep(0.09, 0.30, sobelEdge(srcTd, texStep * 1.8));
    float rimSharp = smoothstep(0.16, 0.40, edge);
    vec3 neonColor = mix(vec3(0.14, 0.82, 0.98), vec3(0.75, 0.96, 0.24), 0.5 + 0.5 * sin(screenTd.y * 8.0 + uTime * 4.0));
    stage += neonColor * rimWide * playerMask * (0.65 + 0.50 * uImpactPulse);
    stage += vec3(0.85, 0.98, 1.0) * rimSharp * playerMask * 0.38;

    col = stage;
  } else {
    // === VERSION 3: ESPORTS FINISHER (HIGH-CONTRAST PLASMA / INFERNO) ===
    vec3 detail = raw - smoothCol;
    vec3 crisp = clamp(raw + detail * 0.85, 0.0, 1.0);
    // High-contrast obsidian S-curve + fiery warm-gold / deep-indigo split toning
    vec3 sCurve = crisp * crisp * (3.0 - 2.0 * crisp);
    vec3 graded = mix(crisp, sCurve, 0.52);
    graded = adjustSat(graded, 1.30);
    float lum = luma(graded);
    graded += mix(vec3(-0.02, -0.02, 0.05), vec3(0.08, 0.03, -0.02), smoothstep(0.25, 0.82, lum));

    // Dim stadium periphery so fiery FX pop
    vec2 dFocus = (screenTd - uFocusScreen) * vec2(1.15, 1.0);
    graded *= 1.0 - smoothstep(0.24, 0.88, length(dFocus)) * 0.46;

    // Blazing Golden-Orange / Electric Crimson Plasma Aura on player silhouette!
    float plasmaEdge = smoothstep(0.11, 0.34, edge);
    vec3 fireCol = mix(vec3(1.0, 0.32, 0.12), vec3(1.0, 0.86, 0.22), smoothstep(0.15, 0.42, edge));
    graded += fireCol * plasmaEdge * playerMask * (0.72 + 0.75 * uImpactPulse);

    col = graded;
  }

  // === REAL HUMAN SWING MOTION-ECHO / AFTERIMAGE (Zero rectangular box!) ===
  if (uEchoStrength > 0.02) {
    vec3 e1 = sampleEcho1(srcTd);
    vec3 e2 = sampleEcho2(srcTd);
    float m1 = boxFeather(srcTd, uEcho1Box, 0.05);
    float m2 = boxFeather(srcTd, uEcho2Box, 0.05);

    // Only moving limbs/racket/torso that have moved away from their historical pixels light up!
    float diff1 = length(e1 - raw);
    float diff2 = length(e2 - raw);
    // Suppress where current solid player body sits so echoes trail BEHIND the player
    float currSolid = smoothstep(0.22, 0.45, edge) * playerMask;
    float g1 = smoothstep(0.13, 0.30, diff1) * m1 * (1.0 - currSolid * 0.65) * uEchoStrength;
    float g2 = smoothstep(0.14, 0.32, diff2) * m2 * (1.0 - g1 * 0.5) * uEchoStrength;

    vec3 cEcho1 = uStyle == 0
      ? vec3(0.14, 0.90, 0.98)   // Spider-Verse Cyan Ghost
      : (uStyle == 1 ? vec3(0.22, 0.78, 0.98) : vec3(1.0, 0.65, 0.14)); // Neon Cyan / Esports Gold
    vec3 cEcho2 = uStyle == 0
      ? vec3(0.98, 0.22, 0.56)   // Spider-Verse Magenta Ghost
      : (uStyle == 1 ? vec3(0.68, 0.95, 0.22) : vec3(0.96, 0.20, 0.38)); // Neon Lime / Esports Crimson

    float e1Lum = 0.45 + 0.75 * luma(e1);
    float e2Lum = 0.45 + 0.75 * luma(e2);
    col = mix(col, cEcho2 * e2Lum, clamp(g2 * 0.46, 0.0, 0.52));
    col = mix(col, cEcho1 * e1Lum, clamp(g1 * 0.58, 0.0, 0.65));
  }

  // === IMPACT SHOCKWAVE RING & ANIME MANGA SPEED-LINES ===
  if (shockRing > 0.01) {
    vec3 ringCol = uStyle == 0
      ? vec3(0.98, 0.92, 0.25)
      : (uStyle == 1 ? vec3(0.28, 0.95, 0.98) : vec3(1.0, 0.62, 0.16));
    col += ringCol * shockRing * 0.55;
  }

  if (uImpactPulse > 0.01) {
    vec2 fromImp = screenTd - uImpactScreen;
    float ang = atan(fromImp.y, fromImp.x);
    float rad = length(fromImp * aspectVec);
    float spikes = pow(abs(sin(ang * 28.0 + uTime * 6.0)), 7.0);
    float outerMask = smoothstep(0.20, 0.62, rad);
    vec3 rayCol = uStyle == 0
      ? vec3(1.0, 0.96, 0.32)
      : (uStyle == 1 ? vec3(0.35, 0.96, 0.88) : vec3(1.0, 0.72, 0.20));
    col += rayCol * spikes * outerMask * uImpactPulse * 0.48;
    // Brief punch exposure flash right on string impact
    col *= 1.0 + uImpactPulse * 0.16;
  }

  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Deterministic pseudo-random in [0, 1) for zero-flicker particle trails
function hash01(seed: number): number {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

export function WinnerMode3D({
  project,
  shot,
  analysis,
  autoTriggered = false,
  styleMode: controlledStyle,
  onStyleModeChange,
  onClose,
}: WinnerMode3DProps) {
  const glCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);

  const [internalStyle, setInternalStyle] = useState<WinnerStyle>(
    controlledStyle || "spider_verse"
  );
  const styleMode = controlledStyle ?? internalStyle;
  const setStyleMode = (s: WinnerStyle) => {
    setInternalStyle(s);
    onStyleModeChange?.(s);
  };

  const [zoomMode, setZoomMode] = useState<CameraZoomMode>("dynamic");
  const [playing, setPlaying] = useState(true);
  const [audioMuted, setAudioMuted] = useState(false);
  const [speedMult, setSpeedMult] = useState(1.0);
  const [progress, setProgress] = useState(0);
  const [displaySpeedKmh, setDisplaySpeedKmh] = useState(0);
  const [titleReveal, setTitleReveal] = useState(0);
  const [impactActive, setImpactActive] = useState(false);
  const [bounceReached, setBounceReached] = useState(false);
  const [videoReady, setVideoReady] = useState(false);

  const styleRef = useRef<WinnerStyle>(styleMode);
  const zoomModeRef = useRef<CameraZoomMode>("dynamic");
  const playingRef = useRef(true);
  const speedMultRef = useRef(1.0);

  useEffect(() => {
    styleRef.current = styleMode;
  }, [styleMode]);
  useEffect(() => {
    zoomModeRef.current = zoomMode;
  }, [zoomMode]);
  const playVideoSafe = (v: HTMLVideoElement) => {
    v.play().catch(() => {
      if (!v.muted) {
        v.muted = true;
        setAudioMuted(true);
        v.play().catch(() => {});
      }
    });
  };

  useEffect(() => {
    playingRef.current = playing;
    const v = videoElRef.current;
    if (!v) return;
    if (playing) {
      playVideoSafe(v);
    } else {
      v.pause();
    }
  }, [playing]);
  useEffect(() => {
    speedMultRef.current = speedMult;
  }, [speedMult]);

  // Exact real winner clip window
  const clipTiming = useMemo(() => {
    const dur = Math.max(project.duration_s || 0, shot.end_time_s + 0.5);
    const tStart = Math.max(0, shot.hit_time_s - 0.85);
    const tImpact = shot.hit_time_s;
    const tBounce =
      shot.bounce_time_s ??
      shot.hit_time_s + Math.max(0.35, (shot.end_time_s - shot.hit_time_s) * 0.65);
    const tEnd = Math.min(
      dur,
      Math.max(shot.end_time_s + 0.48, shot.hit_time_s + 1.38)
    );
    const span = Math.max(0.25, tEnd - tStart);
    return {
      tStart,
      tImpact,
      tBounce,
      tEnd,
      span,
      impactNorm: clamp((tImpact - tStart) / span, 0.05, 0.92),
      bounceNorm: clamp((tBounce - tStart) / span, 0.12, 0.98),
    };
  }, [project.duration_s, shot]);

  // Precompute exact impact, bounce & 3D ground bounce coords
  const anchors = useMemo(() => {
    const VW = project.width || 1280;
    const VH = project.height || 720;

    const ballAtHit =
      interpolateBallAtTime(analysis.ball_track, shot.hit_time_s) ||
      shot.trajectory_3d[0] ||
      null;
    const hitU = ballAtHit ? ballAtHit.u : VW * 0.5;
    const hitV = ballAtHit ? ballAtHit.v : VH * 0.5;

    let hitterFallback = interpolatePlayersAtTime(
      analysis.player_tracks,
      shot.hit_time_s
    )[shot.player];
    if (!hitterFallback) {
      const sameSide = analysis.player_tracks.filter((p) => p.side === shot.player);
      if (sameSide.length > 0) {
        hitterFallback = sameSide.reduce((best, p) =>
          Math.abs(p.timestamp_s - shot.hit_time_s) <
          Math.abs(best.timestamp_s - shot.hit_time_s)
            ? p
            : best
        );
      }
    }

    let bncU = hitU;
    let bncV = hitV;
    let bounceWorldXY: [number, number] | null = shot.bounce_pos_m
      ? [shot.bounce_pos_m[0], shot.bounce_pos_m[1]]
      : null;

    if (shot.bounce_pos_m) {
      const proj = project3DToImage(
        [shot.bounce_pos_m[0], shot.bounce_pos_m[1], 0],
        analysis.calibration
      );
      if (proj) {
        bncU = clamp(proj[0], 20, VW - 20);
        bncV = clamp(proj[1], 20, VH - 20);
      }
    } else if (shot.bounce_time_s != null) {
      const bPt = interpolateBallAtTime(analysis.ball_track, shot.bounce_time_s);
      if (bPt) {
        bncU = bPt.u;
        bncV = bPt.v;
        bounceWorldXY = [bPt.x_m, bPt.y_m];
      }
    } else if (shot.trajectory_3d.length > 0) {
      const last = shot.trajectory_3d[shot.trajectory_3d.length - 1];
      bncU = last.u;
      bncV = last.v;
      bounceWorldXY = [last.x_m, last.y_m];
    }

    return {
      VW,
      VH,
      hitU,
      hitV,
      hitNormX: clamp(hitU / VW, 0.08, 0.92),
      hitNormY: clamp(hitV / VH, 0.08, 0.92),
      bncU,
      bncV,
      bncNormX: clamp(bncU / VW, 0.08, 0.92),
      bncNormY: clamp(bncV / VH, 0.08, 0.92),
      bounceWorldXY,
      hitterFallback,
    };
  }, [project.width, project.height, analysis, shot]);

  // Escape & Spacebar shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.code === "Space") {
        e.preventDefault();
        setPlaying((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // Main WebGL2 Multi-Style Shader + Motion-Echo Ring Buffer + Hit-Stop + 2D FX Loop
  useEffect(() => {
    const glCanvas = glCanvasRef.current;
    const hudCanvas = hudCanvasRef.current;
    const video = videoElRef.current;
    if (!glCanvas || !hudCanvas || !video) return;

    const {
      VW,
      VH,
      hitU,
      hitV,
      hitNormX,
      hitNormY,
      bncU,
      bncV,
      bncNormX,
      bncNormY,
      bounceWorldXY,
      hitterFallback,
    } = anchors;
    const { tStart, tImpact, tBounce, tEnd, span } = clipTiming;

    const renderer = new THREE.WebGLRenderer({
      canvas: glCanvas,
      antialias: false,
      alpha: false,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    const videoTexture = new THREE.VideoTexture(video);
    videoTexture.minFilter = THREE.LinearFilter;
    videoTexture.magFilter = THREE.LinearFilter;
    videoTexture.format = THREE.RGBAFormat;
    videoTexture.colorSpace = THREE.NoColorSpace;

    // Lightweight 480x270 offscreen canvases for 2-step GPU Swing Motion-Echo Afterimages
    const ECHO_W = 480;
    const ECHO_H = 270;
    const makeEchoCanvas = () => {
      const c = document.createElement("canvas");
      c.width = ECHO_W;
      c.height = ECHO_H;
      return c;
    };
    const echoCanvas1 = makeEchoCanvas();
    const echoCanvas2 = makeEchoCanvas();
    const echoTex1 = new THREE.CanvasTexture(echoCanvas1);
    const echoTex2 = new THREE.CanvasTexture(echoCanvas2);
    echoTex1.minFilter = THREE.LinearFilter;
    echoTex2.minFilter = THREE.LinearFilter;
    echoTex1.colorSpace = THREE.NoColorSpace;
    echoTex2.colorSpace = THREE.NoColorSpace;

    interface RingEntry {
      canvas: HTMLCanvasElement;
      vt: number;
      box: [number, number, number, number];
    }
    const RING_SIZE = 6;
    const ring: RingEntry[] = Array.from({ length: RING_SIZE }, () => ({
      canvas: makeEchoCanvas(),
      vt: -99,
      box: [0.3, 0.2, 0.7, 0.8],
    }));
    let ringHead = 0;
    let ringCount = 0;
    let lastEchoSnapVt = -99;
    let echoReadable = true;

    const getPlayerNormBox = (vt: number): [number, number, number, number] => {
      const p =
        interpolatePlayersAtTime(analysis.player_tracks, vt)[shot.player] ||
        hitterFallback;
      if (!p) {
        return [
          clamp(hitNormX - 0.14, 0, 1),
          clamp(hitNormY - 0.22, 0, 1),
          clamp(hitNormX + 0.14, 0, 1),
          clamp(hitNormY + 0.22, 0, 1),
        ];
      }
      const [x1, y1, x2, y2] = p.bbox;
      const bw = Math.max(28, x2 - x1);
      const bh = Math.max(48, y2 - y1);
      // Generous padding around player to include full outstretched tennis racket swing!
      return [
        clamp((x1 - bw * 0.65) / VW, 0, 1),
        clamp((y1 - bh * 0.35) / VH, 0, 1),
        clamp((x2 + bw * 0.65) / VW, 0, 1),
        clamp((y2 + bh * 0.18) / VH, 0, 1),
      ];
    };

    const uniforms = {
      uVideo: { value: videoTexture },
      uEcho1: { value: echoTex1 },
      uEcho2: { value: echoTex2 },
      uTexel: { value: new THREE.Vector2(1 / VW, 1 / VH) },
      uResolution: { value: new THREE.Vector2(VW, VH) },
      uCenter: { value: new THREE.Vector2(0.5, 0.5) },
      uZoom: { value: 1.0 },
      uFocusScreen: { value: new THREE.Vector2(0.5, 0.5) },
      uImpactScreen: { value: new THREE.Vector2(0.5, 0.5) },
      uPlayerBox: { value: new THREE.Vector4(0.3, 0.2, 0.7, 0.8) },
      uEcho1Box: { value: new THREE.Vector4(0.3, 0.2, 0.7, 0.8) },
      uEcho2Box: { value: new THREE.Vector4(0.3, 0.2, 0.7, 0.8) },
      uEchoStrength: { value: 0.0 },
      uImpactPulse: { value: 0.0 },
      uShockPhase: { value: 0.0 },
      uTime: { value: 0.0 },
      uStyle: { value: 0 },
    };

    const material = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
    });

    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    scene.add(quad);

    const syncCanvasSize = () => {
      const rect = glCanvas.getBoundingClientRect();
      const w = Math.max(320, Math.round(rect.width));
      const h = Math.max(180, Math.round(rect.height));
      renderer.setSize(w, h, false);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      uniforms.uResolution.value.set(w * dpr, h * dpr);
      const hw = Math.round(w * dpr);
      const hh = Math.round(h * dpr);
      if (hudCanvas.width !== hw || hudCanvas.height !== hh) {
        hudCanvas.width = hw;
        hudCanvas.height = hh;
      }
    };
    syncCanvasSize();
    const ro = new ResizeObserver(syncCanvasSize);
    ro.observe(glCanvas);

    // Hit-Stop Freeze-Frame & Shockwave state
    let hitStopRemainingS = 0.0;
    let hitStopFiredThisCycle = false;
    let shockAgeS = -1.0;
    let prevVt = tStart;

    const resetCycleState = () => {
      hitStopRemainingS = 0.0;
      hitStopFiredThisCycle = false;
      shockAgeS = -1.0;
      ringCount = 0;
      lastEchoSnapVt = -99;
    };

    const startClip = () => {
      resetCycleState();
      try {
        video.currentTime = tStart;
      } catch {
        // ignore seek before ready
      }
      prevVt = tStart;
      video.playbackRate = clamp(0.46 * speedMultRef.current, 0.14, 1.8);
      if (playingRef.current) {
        playVideoSafe(video);
      }
      setVideoReady(true);
    };

    if (video.readyState >= 1) {
      startClip();
    } else {
      video.addEventListener("loadedmetadata", startClip, { once: true });
      video.addEventListener("canplay", () => setVideoReady(true), { once: true });
    }

    let camZoom = 1.14;
    let camCx = hitNormX;
    let camCy = hitNormY;
    let curRate = 0.46;
    let elapsedWallS = 0;
    let lastNow = performance.now();
    let lastUiSync = 0;
    let rafId = 0;

    const computeCameraTarget = (vt: number) => {
      const pLive =
        interpolatePlayersAtTime(analysis.player_tracks, vt)[shot.player] ||
        hitterFallback;
      let hxN = hitNormX;
      let hyN = hitNormY;
      if (pLive) {
        const [x1, y1, x2, y2] = pLive.bbox;
        const bh = Math.max(24, y2 - y1);
        hxN = clamp((0.5 * (x1 + x2)) / VW, 0.08, 0.92);
        hyN = clamp((y1 + bh * 0.45) / VH, 0.08, 0.92);
      }

      const liveBall = interpolateBallAtTime(analysis.ball_track, vt);
      const bxN = liveBall ? clamp(liveBall.u / VW, 0.06, 0.94) : bncNormX;
      const byN = liveBall ? clamp(liveBall.v / VH, 0.06, 0.94) : bncNormY;

      if (zoomModeRef.current === "full") {
        const focus = vt <= tImpact + 0.14 ? { x: hxN, y: hyN } : { x: bxN, y: byN };
        return { zoom: 1.0, cx: 0.5, cy: 0.5, focusX: focus.x, focusY: focus.y };
      }

      const peakZoom = shot.player === "far" ? 2.38 : 1.94;
      const dtImp = vt - tImpact;

      let zoom = 1.15;
      let tx = hxN;
      let ty = hyN;

      if (dtImp < 0) {
        const u = smoothstep(tStart, tImpact, vt);
        zoom = 1.12 + (peakZoom - 1.12) * u;
        const pull = smoothstep(tImpact - 0.20, tImpact, vt) * 0.36;
        tx = hxN * (1 - pull) + hitNormX * pull;
        ty = hyN * (1 - pull) + hitNormY * pull;
      } else if (dtImp <= 0.22) {
        const u = smoothstep(0, 0.22, dtImp);
        zoom = peakZoom + 0.22 * Math.sin(u * Math.PI);
        tx = hxN * 0.52 + hitNormX * 0.48;
        ty = hyN * 0.52 + hitNormY * 0.48;
      } else {
        const u = smoothstep(tImpact + 0.22, tEnd, vt);
        zoom = peakZoom * (1 - u) + 1.24 * u;
        const ballTrackW = smoothstep(tImpact + 0.18, tImpact + 0.52, vt);
        const bounceSettle = smoothstep(tBounce - 0.05, tEnd, vt);
        const midX = bxN * (1 - bounceSettle) + bncNormX * bounceSettle;
        const midY = byN * (1 - bounceSettle) + bncNormY * bounceSettle;
        tx = (hxN * 0.52 + hitNormX * 0.48) * (1 - ballTrackW) + midX * ballTrackW;
        ty = (hyN * 0.52 + hitNormY * 0.48) * (1 - ballTrackW) + midY * ballTrackW;
      }

      const halfSpan = 0.5 / Math.max(1.0, zoom);
      return {
        zoom,
        cx: clamp(tx, halfSpan, 1 - halfSpan),
        cy: clamp(ty, halfSpan, 1 - halfSpan),
        focusX: tx,
        focusY: ty,
      };
    };

    const drawCinematicHud = (
      vt: number,
      zoom: number,
      cx: number,
      cy: number,
      impactPulse: number,
      shockPhase: number
    ) => {
      const ctx = hudCanvas.getContext("2d");
      if (!ctx) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = hudCanvas.width / dpr;
      const H = hudCanvas.height / dpr;
      const curStyle = styleRef.current;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, W, H);

      const srcToScreen = (u: number, v: number): [number, number] => [
        ((u / VW - cx) * zoom + 0.5) * W,
        ((v / VH - cy) * zoom + 0.5) * H,
      ];

      // 1. Stylized AR Court Wireframe (Laser Glow in Neon Broadcast, subtle in Spider-Verse/Esports)
      ctx.save();
      const bounceGlow = vt >= tBounce - 0.03 ? Math.max(0, 1 - (vt - tBounce) / 0.5) : 0;
      if (curStyle === "neon_broadcast") {
        // Dual-pass glowing laser court lines
        ctx.lineCap = "round";
        for (const [p1, p2] of COURT_WIREFRAME_3D) {
          const q1 = project3DToImage(p1, analysis.calibration);
          const q2 = project3DToImage(p2, analysis.calibration);
          if (!q1 || !q2) continue;
          const [x1, y1] = srcToScreen(q1[0], q1[1]);
          const [x2, y2] = srcToScreen(q2[0], q2[1]);

          ctx.strokeStyle = `rgba(34, 211, 238, ${0.24 + 0.25 * bounceGlow})`;
          ctx.lineWidth = 4.5;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();

          ctx.strokeStyle = `rgba(186, 230, 253, ${0.52 + 0.30 * bounceGlow})`;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
      } else {
        ctx.strokeStyle =
          curStyle === "esports_finisher"
            ? `rgba(251, 191, 36, ${0.18 + 0.22 * bounceGlow})`
            : "rgba(110, 231, 183, 0.20)";
        ctx.lineWidth = 1.4;
        for (const [p1, p2] of COURT_WIREFRAME_3D) {
          const q1 = project3DToImage(p1, analysis.calibration);
          const q2 = project3DToImage(p2, analysis.calibration);
          if (!q1 || !q2) continue;
          const [x1, y1] = srcToScreen(q1[0], q1[1]);
          const [x2, y2] = srcToScreen(q2[0], q2[1]);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
      }
      ctx.restore();

      // 2. BLAZING MULTI-LAYER WINNER COMET TRAIL + FLYING ENERGY PARTICLES (zero static ball dot!)
      const trailWindowS = 0.78;
      const rawTrail = analysis.ball_track.filter(
        (b) => b.timestamp_s >= Math.max(tStart, vt - trailWindowS) && b.timestamp_s <= vt + 0.012
      );
      const chain: Array<{ u: number; v: number; timestamp_s: number }> = [];
      for (const b of rawTrail) {
        if (chain.length > 0 && b.timestamp_s - chain[chain.length - 1].timestamp_s > 0.5) {
          chain.length = 0;
        }
        chain.push({ u: b.u, v: b.v, timestamp_s: b.timestamp_s });
      }
      const liveBall = interpolateBallAtTime(analysis.ball_track, vt);
      if (liveBall && chain.length > 0) {
        const last = chain[chain.length - 1];
        if (liveBall.timestamp_s > last.timestamp_s + 0.001 && liveBall.timestamp_s - last.timestamp_s <= 0.5) {
          chain.push({ u: liveBall.u, v: liveBall.v, timestamp_s: liveBall.timestamp_s });
        }
      }

      if (chain.length >= 2) {
        const screenPts = chain.map((p) => srcToScreen(p.u, p.v));
        const n = screenPts.length;
        const isKink = new Array<boolean>(n).fill(false);
        for (let i = 1; i < n - 1; i++) {
          const v1x = screenPts[i][0] - screenPts[i - 1][0];
          const v1y = screenPts[i][1] - screenPts[i - 1][1];
          const v2x = screenPts[i + 1][0] - screenPts[i][0];
          const v2y = screenPts[i + 1][1] - screenPts[i][1];
          const s1 = Math.hypot(v1x, v1y);
          const s2 = Math.hypot(v2x, v2y);
          if (s1 > 1.5 && s2 > 1.5) {
            const cosA = clamp((v1x * v2x + v1y * v2y) / (s1 * s2), -1, 1);
            if (Math.acos(cosA) > 0.62) isKink[i] = true;
          }
        }

        const smoothPts: Array<[number, number]> = [];
        const steps = 6;
        for (let i = 0; i < n - 1; i++) {
          const p1 = screenPts[i];
          const p2 = screenPts[i + 1];
          const p0 = i === 0 || isKink[i] ? p1 : screenPts[i - 1];
          const p3 = i + 1 === n - 1 || isKink[i + 1] ? p2 : screenPts[i + 2];
          for (let s = 0; s < steps; s++) {
            const t = s / steps;
            const t2 = t * t;
            const t3 = t2 * t;
            const x =
              0.5 *
              (2 * p1[0] +
                (-p0[0] + p2[0]) * t +
                (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
            const y =
              0.5 *
              (2 * p1[1] +
                (-p0[1] + p2[1]) * t +
                (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
            smoothPts.push([x, y]);
          }
        }
        smoothPts.push(screenPts[n - 1]);

        const auraCol =
          curStyle === "spider_verse"
            ? "#f43f5e"
            : curStyle === "neon_broadcast"
              ? "#22d3ee"
              : "#f97316";
        const bodyCol =
          curStyle === "spider_verse"
            ? "#facc15"
            : curStyle === "neon_broadcast"
              ? "#bef264"
              : "#fbbf24";
        const coreCol = "#fffff0";

        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        const total = Math.max(1, smoothPts.length - 1);
        const wScale = Math.sqrt(zoom);
        const postHitBoost = vt >= tImpact ? 1.25 : 0.92;

        for (let i = 1; i < smoothPts.length; i++) {
          const frac = i / total;
          const alpha = Math.pow(frac, 1.3);
          const [x0, y0] = smoothPts[i - 1];
          const [x1, y1] = smoothPts[i];

          // Layer 1: Wide blazing energy plasma aura
          ctx.strokeStyle = auraCol;
          ctx.globalAlpha = 0.24 * alpha * postHitBoost;
          ctx.lineWidth = (3.2 + 8.5 * alpha) * wScale * postHitBoost;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();

          // Layer 2: Vivid tennis-energy body
          ctx.strokeStyle = bodyCol;
          ctx.globalAlpha = 0.15 + 0.82 * alpha;
          ctx.lineWidth = (1.1 + 3.8 * alpha) * wScale * postHitBoost;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();

          // Layer 3: White-hot razor filament core near comet head
          if (frac > 0.35) {
            ctx.strokeStyle = coreCol;
            ctx.globalAlpha = 0.78 * ((frac - 0.35) / 0.65);
            ctx.lineWidth = (0.5 + 1.5 * alpha) * wScale;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
          }
        }

        // Deterministic flying energy sparks / embers drifting off the blazing comet!
        const sparkCount = vt >= tImpact ? 22 : 10;
        for (let s = 0; s < sparkCount; s++) {
          const idx = Math.floor(
            clamp(0.25 + 0.72 * hash01(s * 17.3 + Math.floor(vt * 14) * 0.7), 0, 0.98) *
              (smoothPts.length - 1)
          );
          const [px, py] = smoothPts[idx];
          const phase = (vt * 3.8 + hash01(s * 31.1)) % 1.0;
          const ang = hash01(s * 53.7) * Math.PI * 2;
          const drift = phase * 18 * wScale;
          const sx = px + Math.cos(ang) * drift;
          const sy = py + Math.sin(ang) * drift + phase * phase * 9;
          const r = (1.2 + 2.2 * (1 - phase)) * wScale;
          ctx.globalAlpha = (1 - phase) * 0.82;
          ctx.fillStyle = s % 2 === 0 ? bodyCol : auraCol;
          ctx.beginPath();
          ctx.arc(sx, sy, r, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // 3. RACKET-BALL IMPACT EXPLOSION (Manga Star / Neon Target / Crackling Esports Lightning!)
      if (impactPulse > 0.02 || (shockPhase > 0.01 && shockPhase < 0.85)) {
        const [ix, iy] = srcToScreen(hitU, hitV);
        const burst = Math.max(impactPulse, 1 - shockPhase * 1.18);
        if (burst > 0.02) {
          const expand = 1.0 - burst;
          ctx.save();
          ctx.translate(ix, iy);

          // Glowing contact core flash
          const flashR = (26 + 38 * expand) * Math.sqrt(zoom);
          const grad = ctx.createRadialGradient(0, 0, 1, 0, 0, flashR);
          if (curStyle === "spider_verse") {
            grad.addColorStop(0, `rgba(255, 255, 240, ${0.95 * burst})`);
            grad.addColorStop(0.4, `rgba(250, 204, 21, ${0.65 * burst})`);
            grad.addColorStop(0.75, `rgba(244, 63, 94, ${0.35 * burst})`);
            grad.addColorStop(1, "rgba(34, 211, 238, 0)");
          } else if (curStyle === "neon_broadcast") {
            grad.addColorStop(0, `rgba(255, 255, 255, ${0.92 * burst})`);
            grad.addColorStop(0.45, `rgba(56, 189, 248, ${0.60 * burst})`);
            grad.addColorStop(1, "rgba(190, 242, 100, 0)");
          } else {
            grad.addColorStop(0, `rgba(255, 255, 230, ${0.96 * burst})`);
            grad.addColorStop(0.4, `rgba(251, 191, 36, ${0.72 * burst})`);
            grad.addColorStop(0.75, `rgba(249, 115, 22, ${0.42 * burst})`);
            grad.addColorStop(1, "rgba(239, 68, 68, 0)");
          }
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(0, 0, flashR, 0, Math.PI * 2);
          ctx.fill();

          if (curStyle === "esports_finisher") {
            // Crackling jagged plasma lightning bolts around contact!
            for (let b = 0; b < 7; b++) {
              const baseAng = (b / 7) * Math.PI * 2 + expand * 0.6;
              ctx.strokeStyle =
                b % 2 === 0
                  ? `rgba(254, 240, 138, ${0.95 * burst})`
                  : `rgba(251, 113, 133, ${0.88 * burst})`;
              ctx.lineWidth = (2.4 - b * 0.15) * burst;
              ctx.beginPath();
              let lx = Math.cos(baseAng) * 6 * zoom;
              let ly = Math.sin(baseAng) * 6 * zoom;
              ctx.moveTo(lx, ly);
              for (let seg = 1; seg <= 4; seg++) {
                const rad = (8 + seg * (9 + 11 * expand)) * Math.sqrt(zoom);
                const jitter = (hash01(b * 19 + seg * 7 + Math.floor(elapsedWallS * 30)) - 0.5) * 0.42;
                lx = Math.cos(baseAng + jitter) * rad;
                ly = Math.sin(baseAng + jitter) * rad;
                ctx.lineTo(lx, ly);
              }
              ctx.stroke();
            }
          } else {
            // 12 crisp radial comic / neon burst spikes + flying impact sparks
            const nRays = curStyle === "spider_verse" ? 12 : 8;
            for (let k = 0; k < nRays; k++) {
              const ang = (k / nRays) * Math.PI * 2 + 0.18;
              const r0 = (7 + 14 * expand) * Math.sqrt(zoom);
              const r1 = (20 + (k % 2 === 0 ? 38 : 24) * expand) * Math.sqrt(zoom);
              ctx.strokeStyle =
                curStyle === "spider_verse"
                  ? k % 3 === 0
                    ? `rgba(34, 211, 238, ${0.92 * burst})`
                    : `rgba(254, 240, 138, ${0.95 * burst})`
                  : `rgba(186, 230, 253, ${0.9 * burst})`;
              ctx.lineWidth = (k % 2 === 0 ? 2.6 : 1.5) * burst;
              ctx.lineCap = "round";
              ctx.beginPath();
              ctx.moveTo(Math.cos(ang) * r0, Math.sin(ang) * r0);
              ctx.lineTo(Math.cos(ang) * r1, Math.sin(ang) * r1);
              ctx.stroke();
            }
          }
          ctx.restore();
        }
      }

      // 4. 3D PERSPECTIVE COURT BOUNCE SHOCKWAVE + ENERGY BEACON + IN CALLOUT
      if (vt >= tBounce - 0.02) {
        const [bx, by] = srcToScreen(bncU, bncV);
        const age = clamp((vt - tBounce) / 0.65, 0, 1);
        const isIn = shot.in_bounds !== false;
        const mainRgb = isIn
          ? curStyle === "neon_broadcast"
            ? "56, 189, 248"
            : curStyle === "esports_finisher"
              ? "250, 204, 21"
              : "74, 222, 128"
          : "239, 68, 68";
        const accentRgb = isIn ? "34, 197, 94" : "239, 68, 68";

        ctx.save();
        // True 3D court-plane projected shockwave rings!
        const drawCourtRing = (radiusM: number, alpha: number, lw: number, rgb: string) => {
          if (bounceWorldXY) {
            ctx.strokeStyle = `rgba(${rgb}, ${alpha})`;
            ctx.lineWidth = lw;
            ctx.beginPath();
            let started = false;
            for (let k = 0; k <= 28; k++) {
              const ang = (k / 28) * Math.PI * 2;
              const p = project3DToImage(
                [
                  bounceWorldXY[0] + Math.cos(ang) * radiusM,
                  bounceWorldXY[1] + Math.sin(ang) * radiusM,
                  0.01,
                ],
                analysis.calibration
              );
              if (!p) continue;
              const [sx, sy] = srcToScreen(p[0], p[1]);
              if (!started) {
                ctx.moveTo(sx, sy);
                started = true;
              } else {
                ctx.lineTo(sx, sy);
              }
            }
            if (started) ctx.stroke();
          } else {
            const rx = radiusM * 26 * Math.sqrt(zoom);
            ctx.strokeStyle = `rgba(${rgb}, ${alpha})`;
            ctx.lineWidth = lw;
            ctx.beginPath();
            ctx.ellipse(bx, by, rx, rx * 0.42, 0, 0, Math.PI * 2);
            ctx.stroke();
          }
        };

        // Primary & secondary expanding shockwave waves on the court floor
        drawCourtRing(0.18 + 1.35 * age, Math.max(0.15, 0.95 - 0.8 * age), 2.8, mainRgb);
        if (age > 0.14) {
          const age2 = (age - 0.14) / 0.86;
          drawCourtRing(0.12 + 0.95 * age2, Math.max(0.1, 0.78 - 0.7 * age2), 1.8, accentRgb);
        }

        // Vertical light pillar flash right as ball impacts floor
        if (age < 0.42) {
          const pAlpha = (1 - age / 0.42) * 0.55;
          const pH = (45 + 55 * (1 - age)) * Math.sqrt(zoom);
          const pGrad = ctx.createLinearGradient(bx, by, bx, by - pH);
          pGrad.addColorStop(0, `rgba(${mainRgb}, ${pAlpha})`);
          pGrad.addColorStop(1, `rgba(${mainRgb}, 0)`);
          ctx.fillStyle = pGrad;
          ctx.beginPath();
          ctx.moveTo(bx - 7 * Math.sqrt(zoom), by);
          ctx.lineTo(bx + 7 * Math.sqrt(zoom), by);
          ctx.lineTo(bx + 2, by - pH);
          ctx.lineTo(bx - 2, by - pH);
          ctx.closePath();
          ctx.fill();
        }

        // Glowing landing spot core
        ctx.fillStyle = `rgba(${accentRgb}, 0.95)`;
        ctx.beginPath();
        ctx.ellipse(bx, by, 5.5, 2.6, 0, 0, Math.PI * 2);
        ctx.fill();

        // Crisp court-side IN/OUT tag
        const tag = isIn ? "IN ✓" : "OUT";
        ctx.font = "900 11px system-ui, sans-serif";
        const tw = ctx.measureText(tag).width;
        const tx = bx + 18 * Math.sqrt(zoom);
        const ty = by - 12;
        ctx.fillStyle = "rgba(8, 13, 24, 0.90)";
        ctx.strokeStyle = `rgba(${accentRgb}, 0.95)`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.roundRect(tx - 6, ty - 10, tw + 12, 17, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = isIn ? "#4ade80" : "#f87171";
        ctx.fillText(tag, tx, ty + 2);
        ctx.restore();
      }

      ctx.restore();
    };

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
      lastNow = now;
      elapsedWallS += dt;

      let vt = video.currentTime;
      if (!Number.isFinite(vt) || vt < tStart - 0.15) {
        vt = tStart;
      }

      // Detect wrap-around or manual seek before tImpact
      if (vt < prevVt - 0.25 || vt < tImpact - 0.12) {
        hitStopFiredThisCycle = false;
      }

      // Trigger authentic 0.28s Impact Freeze-Frame Hit-Stop right when video crosses racket contact!
      if (
        playingRef.current &&
        !hitStopFiredThisCycle &&
        prevVt < tImpact + 0.02 &&
        vt >= tImpact - 0.015
      ) {
        hitStopFiredThisCycle = true;
        hitStopRemainingS = 0.28 / Math.max(0.65, speedMultRef.current);
        shockAgeS = 0.0;
        video.pause();
      }
      prevVt = vt;

      if (hitStopRemainingS > 0) {
        hitStopRemainingS -= dt;
        if (hitStopRemainingS <= 0 && playingRef.current) {
          hitStopRemainingS = 0;
          playVideoSafe(video);
        }
      } else if (playingRef.current && video.readyState >= 2) {
        if (vt >= tEnd - 0.015) {
          resetCycleState();
          video.currentTime = tStart;
          vt = tStart;
          prevVt = tStart;
          if (video.paused) playVideoSafe(video);
        } else if (video.paused) {
          playVideoSafe(video);
        }

        const distImp = Math.abs(vt - tImpact);
        const slowWeight = 1.0 - smoothstep(0.03, 0.26, distImp);
        const baseRate = 0.52 * (1.0 - slowWeight) + 0.22 * slowWeight;
        const targetRate = clamp(baseRate * speedMultRef.current, 0.14, 1.8);
        curRate += (targetRate - curRate) * Math.min(1, dt * 10);
        if (Math.abs(video.playbackRate - curRate) > 0.015) {
          try {
            video.playbackRate = curRate;
          } catch {
            // ignore platform rate clamp
          }
        }
      }

      if (shockAgeS >= 0) {
        shockAgeS += dt;
      }

      // Snapshot video into Motion-Echo ring buffer every ~55ms of video time
      if (
        echoReadable &&
        video.readyState >= 2 &&
        hitStopRemainingS <= 0 &&
        Math.abs(vt - lastEchoSnapVt) >= 0.055
      ) {
        try {
          const slot = ring[ringHead];
          const rCtx = slot.canvas.getContext("2d");
          if (rCtx) {
            rCtx.drawImage(video, 0, 0, ECHO_W, ECHO_H);
            slot.vt = vt;
            slot.box = getPlayerNormBox(vt);
            lastEchoSnapVt = vt;

            // Copy lag -2 (~0.11s) and lag -4 (~0.22s) into GPU echo textures
            if (ringCount >= 2) {
              const idx1 = (ringHead - 2 + RING_SIZE) % RING_SIZE;
              const e1Ctx = echoCanvas1.getContext("2d");
              if (e1Ctx && Math.abs(vt - ring[idx1].vt) < 0.45) {
                e1Ctx.drawImage(ring[idx1].canvas, 0, 0);
                echoTex1.needsUpdate = true;
                uniforms.uEcho1Box.value.set(...ring[idx1].box);
              }
            }
            if (ringCount >= 4) {
              const idx2 = (ringHead - 4 + RING_SIZE) % RING_SIZE;
              const e2Ctx = echoCanvas2.getContext("2d");
              if (e2Ctx && Math.abs(vt - ring[idx2].vt) < 0.70) {
                e2Ctx.drawImage(ring[idx2].canvas, 0, 0);
                echoTex2.needsUpdate = true;
                uniforms.uEcho2Box.value.set(...ring[idx2].box);
              }
            }
            ringHead = (ringHead + 1) % RING_SIZE;
            ringCount = Math.min(RING_SIZE, ringCount + 1);
          }
        } catch {
          echoReadable = false;
        }
      }

      // Steadicam camera + Impact Camera Shake Micro-Punch!
      const target = computeCameraTarget(vt);
      const camLerp = 1.0 - Math.exp(-dt * 8.5);
      camZoom += (target.zoom - camZoom) * camLerp;
      camCx += (target.cx - camCx) * camLerp;
      camCy += (target.cy - camCy) * camLerp;

      let shakeX = 0;
      let shakeY = 0;
      if (shockAgeS >= 0 && shockAgeS < 0.28) {
        const damp = Math.exp(-shockAgeS * 14.0) * 0.011;
        shakeX = Math.sin(elapsedWallS * 68.0) * damp;
        shakeY = Math.cos(elapsedWallS * 54.0) * damp;
      }
      const halfSpan = 0.5 / Math.max(1.0, camZoom);
      const finalCx = clamp(camCx + shakeX, halfSpan, 1 - halfSpan);
      const finalCy = clamp(camCy + shakeY, halfSpan, 1 - halfSpan);

      const focusScreenX = clamp((target.focusX - finalCx) * camZoom + 0.5, 0.1, 0.9);
      const focusScreenY = clamp((target.focusY - finalCy) * camZoom + 0.5, 0.1, 0.9);
      const impScreenX = clamp((hitNormX - finalCx) * camZoom + 0.5, 0.05, 0.95);
      const impScreenY = clamp((hitNormY - finalCy) * camZoom + 0.5, 0.05, 0.95);

      const shockPhase = shockAgeS >= 0 ? clamp(shockAgeS / 0.52, 0, 1) : 0.0;
      const impactPulse =
        hitStopRemainingS > 0
          ? 0.85 + 0.15 * Math.sin(elapsedWallS * 25.0)
          : shockAgeS >= 0 && shockAgeS < 0.30
            ? Math.max(0, 1 - shockAgeS / 0.30)
            : 0.0;

      // Motion-Echo peaks during the swing buildup & impact follow-through!
      const swingWindow =
        1.0 - smoothstep(0.05, 0.72, Math.abs(vt - (tImpact - 0.08)));
      const echoStrength =
        echoReadable && ringCount >= 2 ? clamp(0.35 + 0.65 * swingWindow, 0, 1) : 0.0;

      const curBox = getPlayerNormBox(vt);
      uniforms.uCenter.value.set(finalCx, finalCy);
      uniforms.uZoom.value = camZoom;
      uniforms.uFocusScreen.value.set(focusScreenX, focusScreenY);
      uniforms.uImpactScreen.value.set(impScreenX, impScreenY);
      uniforms.uPlayerBox.value.set(...curBox);
      uniforms.uEchoStrength.value = echoStrength;
      uniforms.uImpactPulse.value = impactPulse;
      uniforms.uShockPhase.value = shockPhase;
      uniforms.uTime.value = elapsedWallS;
      uniforms.uStyle.value =
        styleRef.current === "spider_verse"
          ? 0
          : styleRef.current === "neon_broadcast"
            ? 1
            : 2;

      if (video.readyState >= 2) {
        videoTexture.needsUpdate = true;
        renderer.render(scene, camera);
      }

      drawCinematicHud(vt, camZoom, finalCx, finalCy, impactPulse, shockPhase);

      if (now - lastUiSync > 32) {
        lastUiSync = now;
        const normP = clamp((vt - tStart) / span, 0, 1);
        setProgress(normP);

        // Kinetic title entrance + Rolling Speed Odometer (0 -> top speed across impact!)
        const reveal = smoothstep(tStart + 0.05, Math.min(tImpact, tStart + 0.38), vt);
        setTitleReveal(reveal);

        const odoFrac = smoothstep(
          Math.max(tStart, tImpact - 0.42),
          tImpact + 0.06,
          vt
        );
        setDisplaySpeedKmh(Math.round(shot.speed_kmh * odoFrac));
        setImpactActive(hitStopRemainingS > 0 || (shockAgeS >= 0 && shockAgeS < 0.25));
        setBounceReached(vt >= tBounce - 0.02);
      }
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      video.pause();
      videoTexture.dispose();
      echoTex1.dispose();
      echoTex2.dispose();
      quad.geometry.dispose();
      material.dispose();
      renderer.dispose();
    };
  }, [anchors, clipTiming, analysis, shot]);

  const handleScrub = (p: number) => {
    const v = videoElRef.current;
    if (!v) return;
    const targetT = clipTiming.tStart + clamp(p, 0, 1) * clipTiming.span;
    v.currentTime = targetT;
    setProgress(p);
    setTitleReveal(1);
    setDisplaySpeedKmh(Math.round(shot.speed_kmh));
    setBounceReached(targetT >= clipTiming.tBounce - 0.02);
  };

  const handleRestart = () => {
    const v = videoElRef.current;
    if (v) {
      v.currentTime = clipTiming.tStart;
      v.play().catch(() => {});
    }
    setProgress(0);
    setDisplaySpeedKmh(0);
    setPlaying(true);
  };

  const calloutLabel = getWinnerCalloutLabel(shot);
  const styleGradients =
    CALLOUT_GRADIENTS[styleMode] || CALLOUT_GRADIENTS.spider_verse;
  const titleGradient =
    styleGradients[shot.shot_type] || styleGradients.unknown;
  const shotCol = SHOT_COLORS[shot.shot_type] || "#38bdf8";

  const pillBorderCol =
    styleMode === "spider_verse"
      ? "#22d3ee"
      : styleMode === "neon_broadcast"
        ? "#bef264"
        : "#f59e0b";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/92 p-3 backdrop-blur-md md:p-5">
      <div className="relative flex h-[92vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-[#070b14] shadow-[0_0_80px_rgba(0,0,0,0.8)]">
        {/* Top Studio Bar with 3 Instant Winner Style Versions */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-[#0b1220] px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/50 bg-amber-400/15 px-2.5 py-1 text-[11px] font-extrabold uppercase tracking-wider text-amber-300">
              <Trophy className="h-3.5 w-3.5" />
              Winner Scene
            </span>
            {autoTriggered && (
              <span className="rounded bg-lime-400/15 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-lime-300">
                Auto Point Finisher
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* 3 Selectable Cinematic Versions */}
            <div className="flex items-center rounded-xl border border-slate-700/90 bg-slate-950 p-0.5 text-[11px] font-bold">
              {WINNER_STYLE_OPTIONS.map((opt) => {
                const active = styleMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setStyleMode(opt.id)}
                    title={opt.desc}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 transition ${
                      active
                        ? opt.id === "spider_verse"
                          ? "bg-gradient-to-r from-cyan-400 to-pink-400 text-slate-950 shadow"
                          : opt.id === "neon_broadcast"
                            ? "bg-gradient-to-r from-sky-400 to-lime-400 text-slate-950 shadow"
                            : "bg-gradient-to-r from-amber-400 to-rose-500 text-slate-950 shadow"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {opt.id === "spider_verse" ? (
                      <Sparkles className="h-3 w-3" />
                    ) : opt.id === "neon_broadcast" ? (
                      <Zap className="h-3 w-3" />
                    ) : (
                      <Flame className="h-3 w-3" />
                    )}
                    <span>{opt.label}</span>
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() =>
                setZoomMode((z) => (z === "dynamic" ? "full" : "dynamic"))
              }
              className={`rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
                zoomMode === "dynamic"
                  ? "border-sky-400/60 bg-sky-500/15 text-sky-300"
                  : "border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
              }`}
            >
              {zoomMode === "dynamic" ? "Cam: Auto-Zoom" : "Cam: Full Court"}
            </button>

            <button
              type="button"
              onClick={() => {
                setAudioMuted((m) => {
                  const next = !m;
                  if (videoElRef.current) videoElRef.current.muted = next;
                  return next;
                });
              }}
              className={`inline-flex h-8 w-8 items-center justify-center rounded-lg border transition ${
                !audioMuted
                  ? "border-lime-400/60 bg-lime-400/15 text-lime-300"
                  : "border-slate-700 bg-slate-900 text-slate-400 hover:text-white"
              }`}
              title={audioMuted ? "Unmute Audio" : "Mute Audio"}
              aria-label={audioMuted ? "Unmute Audio" : "Mute Audio"}
            >
              {audioMuted ? (
                <VolumeX className="h-4 w-4" />
              ) : (
                <Volume2 className="h-4 w-4" />
              )}
            </button>

            <button
              type="button"
              onClick={onClose}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800 hover:text-white"
              aria-label="Close Winner Replay"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Hidden source <video> (keeps original audio unmuted by default!) */}
        <video
          ref={videoElRef}
          src={project.video_url}
          muted={audioMuted}
          playsInline
          preload="auto"
          crossOrigin={
            project.video_url.startsWith("http") ? "anonymous" : undefined
          }
          className="pointer-events-none fixed -left-[9999px] top-0 h-1 w-1 opacity-0"
        />

        {/* Main Stylized Viewport */}
        <div className="relative flex flex-1 items-center justify-center overflow-hidden bg-[#050811]">
          <div
            className="relative h-full max-h-full max-w-full overflow-hidden shadow-2xl"
            style={{
              aspectRatio: `${anchors.VW} / ${anchors.VH}`,
            }}
          >
            <canvas ref={glCanvasRef} className="block h-full w-full" />
            <canvas
              ref={hudCanvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full"
            />

            {/* Kinetic Broadcast Typography + Rolling Speed Odometer */}
            <div
              className="pointer-events-none absolute inset-x-0 top-4 z-10 flex flex-col items-center px-4 text-center transition-all duration-150"
              style={{
                opacity: Math.max(0.15, titleReveal),
                transform: `translateY(${(1 - titleReveal) * -18}px) scale(${
                  impactActive ? 1.09 : 0.94 + 0.06 * titleReveal
                })`,
              }}
            >
              <div
                className={`bg-gradient-to-r ${titleGradient} bg-clip-text text-2xl font-black uppercase italic tracking-tight text-transparent drop-shadow-[0_4px_18px_rgba(0,0,0,0.95)] sm:text-4xl`}
              >
                {calloutLabel}
              </div>

              <div
                className="mt-2 inline-flex items-center gap-2.5 rounded-full border-2 bg-slate-950/90 px-4 py-1 shadow-[0_0_24px_rgba(0,0,0,0.75)] backdrop-blur"
                style={{
                  borderColor: impactActive ? "#fde047" : pillBorderCol || shotCol,
                }}
              >
                <span className="font-mono text-base font-black text-lime-300 tabular-nums sm:text-xl">
                  {displaySpeedKmh} km/h
                </span>
                {shot.in_bounds !== false && (
                  <span
                    className={`rounded-md border px-1.5 py-0.5 text-[10px] font-black uppercase tracking-wider transition-transform duration-200 ${
                      bounceReached
                        ? "scale-110 border-emerald-400 bg-emerald-500/30 text-emerald-200 shadow-[0_0_12px_rgba(52,211,153,0.6)]"
                        : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300/80"
                    }`}
                  >
                    IN
                  </span>
                )}
              </div>
            </div>

            {!videoReady && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-950/60 text-xs font-semibold text-slate-300">
                Loading cinematic winner scene...
              </div>
            )}
          </div>
        </div>

        {/* Bottom Transport & Speed Bar */}
        <div className="border-t border-slate-800/90 bg-[#0b1220] px-4 py-3">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => setPlaying((p) => !p)}
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-lime-400 text-slate-950 hover:bg-lime-300"
              aria-label={playing ? "Pause" : "Play"}
            >
              {playing ? (
                <Pause className="h-4 w-4 fill-current" />
              ) : (
                <Play className="h-4 w-4 fill-current" />
              )}
            </button>

            <button
              type="button"
              onClick={handleRestart}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 text-xs font-bold text-slate-200 hover:bg-slate-800"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Replay
            </button>

            <div className="relative flex flex-1 items-center py-2">
              <div className="relative h-2 w-full rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-lime-400 to-amber-400"
                  style={{ width: `${progress * 100}%` }}
                />
                <div
                  className="pointer-events-none absolute top-1/2 h-4 w-1 -translate-y-1/2 rounded-full bg-amber-300 shadow-[0_0_8px_#fcd34d]"
                  style={{ left: `${clipTiming.impactNorm * 100}%` }}
                  title="Impact Hit-Stop"
                />
                <div
                  className="pointer-events-none absolute top-1/2 h-3.5 w-1 -translate-y-1/2 rounded-full bg-emerald-400"
                  style={{ left: `${clipTiming.bounceNorm * 100}%` }}
                  title="3D Bounce Shockwave"
                />
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.002}
                value={progress}
                onChange={(e) => {
                  setPlaying(false);
                  handleScrub(parseFloat(e.target.value));
                }}
                className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
                aria-label="Winner Replay Timeline"
              />
            </div>

            <div className="flex items-center rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-[11px] font-bold">
              {[
                { v: 0.65, label: "Ultra Slow" },
                { v: 1.0, label: "Cinematic" },
                { v: 1.5, label: "Fast" },
              ].map((sp) => (
                <button
                  key={sp.label}
                  type="button"
                  onClick={() => setSpeedMult(sp.v)}
                  className={`rounded-md px-2 py-1 transition ${
                    Math.abs(speedMult - sp.v) < 0.05
                      ? "bg-slate-800 text-lime-300"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {sp.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
