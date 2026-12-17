import { project3DToImage } from "./courtMath";
import type {
  CourtCalibration,
  Handedness,
  PlayerTrackFrame,
  ShotEvent,
} from "./types";

export const IMPACT_PHASE = 0.42;

export type Vec3 = [number, number, number];

export type JointName =
  | "pelvis"
  | "spine"
  | "chest"
  | "neck"
  | "head"
  | "l_shoulder"
  | "l_elbow"
  | "l_wrist"
  | "r_shoulder"
  | "r_elbow"
  | "r_wrist"
  | "l_hip"
  | "l_knee"
  | "l_ankle"
  | "r_hip"
  | "r_knee"
  | "r_ankle";

export const BONE_CONNECTIONS: Array<[JointName, JointName]> = [
  ["pelvis", "spine"],
  ["spine", "chest"],
  ["chest", "neck"],
  ["neck", "head"],
  ["chest", "l_shoulder"],
  ["l_shoulder", "l_elbow"],
  ["l_elbow", "l_wrist"],
  ["chest", "r_shoulder"],
  ["r_shoulder", "r_elbow"],
  ["r_elbow", "r_wrist"],
  ["pelvis", "l_hip"],
  ["l_hip", "l_knee"],
  ["l_knee", "l_ankle"],
  ["pelvis", "r_hip"],
  ["r_hip", "r_knee"],
  ["r_knee", "r_ankle"],
];

export interface MannequinPose3D {
  joints: Record<JointName, Vec3>;
  racket_butt: Vec3;
  racket_throat: Vec3;
  racket_throat_left: Vec3;
  racket_throat_right: Vec3;
  racket_hoop: Vec3[];
  racket_dir: Vec3;
  racket_hoop_u: Vec3;
  sweetspot: Vec3;
  dominant_side: "r" | "l";
  facing_dir_y: 1 | -1;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(t: number): number {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

function easeOutCubic(t: number): number {
  const x = clamp(t, 0, 1);
  return 1 - Math.pow(1 - x, 3);
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function len(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function norm(a: Vec3): Vec3 {
  const n = len(a);
  return n < 1e-8 ? [0, 1, 0] : [a[0] / n, a[1] / n, a[2] / n];
}

function lerpVec(a: Vec3, b: Vec3, t: number): Vec3 {
  const u = clamp(t, 0, 1);
  return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
}

function solveArmIK(
  shoulder: Vec3,
  targetWrist: Vec3,
  upperLen: number,
  lowerLen: number,
  bendHint: Vec3
): [Vec3, Vec3] {
  const diff = sub(targetWrist, shoulder);
  let d = len(diff);
  const maxReach = upperLen + lowerLen - 0.012;
  const minReach = Math.abs(upperLen - lowerLen) + 0.04;
  let dirV: Vec3;
  if (d < 1e-6) {
    dirV = [0, 1, 0];
    d = minReach;
  } else {
    dirV = scale(diff, 1 / d);
    d = clamp(d, minReach, maxReach);
  }
  const wrist = add(shoulder, scale(dirV, d));
  const cosA = clamp(
    (upperLen * upperLen + d * d - lowerLen * lowerLen) / (2 * upperLen * d),
    -0.999,
    0.999
  );
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));

  let perp = sub(bendHint, scale(dirV, dot(bendHint, dirV)));
  if (len(perp) < 1e-5) {
    perp = cross(dirV, [0, 0, 1]);
    if (len(perp) < 1e-5) perp = [1, 0, 0];
  }
  perp = norm(perp);

  const elbow = add(
    shoulder,
    scale(add(scale(dirV, cosA), scale(perp, sinA)), upperLen)
  );
  return [elbow, wrist];
}

export function getWinnerCalloutLabel(shot: ShotEvent): string {
  if (shot.shot_type === "serve") return "ACE / SERVE WINNER!";
  if (shot.shot_type === "overhead") return "SMASH WINNER!";
  if (shot.shot_type === "volley") return "VOLLEY WINNER!";
  if (shot.shot_type === "backhand") return "BACKHAND WINNER!";
  if (shot.shot_type === "slice") {
    if (shot.bounce_pos_m && Math.abs(shot.bounce_pos_m[1]) <= 5.2 && shot.speed_kmh < 78) {
      return "DROPSHOT WINNER!";
    }
    return "SLICE WINNER!";
  }
  if (shot.shot_type === "forehand") {
    if (shot.bounce_pos_m && Math.abs(shot.bounce_pos_m[1]) <= 4.6 && shot.speed_kmh < 68) {
      return "DROPSHOT WINNER!";
    }
    return "FOREHAND WINNER!";
  }
  return "POINT WINNER!";
}

/**
 * Guarantee the contact point lies on the hitter's actual side of the net
 * (near => Y <= -0.6m, far => Y >= +0.6m) so the mannequin NEVER faces away from the net.
 */
export function resolveEffectiveHitPos(
  shot: ShotEvent,
  playerTracks: PlayerTrackFrame[]
): Vec3 {
  const [hx, hy, rawHz] = shot.hit_pos_m;
  const hz = clamp(rawHz, 0.35, 3.2);

  const onCorrectSide =
    (shot.player === "near" && hy <= -0.6) || (shot.player === "far" && hy >= 0.6);
  if (onCorrectSide) {
    return [clamp(hx, -6.2, 6.2), clamp(hy, -13.2, 13.2), hz];
  }

  let best: PlayerTrackFrame | null = null;
  let bestD = 999;
  for (const t of playerTracks) {
    if (t.side !== shot.player) continue;
    const df = Math.abs(t.frame_idx - shot.hit_frame);
    if (df <= 15 && df < bestD) {
      bestD = df;
      best = t;
    }
  }
  if (
    best &&
    ((shot.player === "near" && best.foot_y_m <= -0.8) ||
      (shot.player === "far" && best.foot_y_m >= 0.8))
  ) {
    return [clamp(best.foot_x_m, -5.8, 5.8), clamp(best.foot_y_m, -12.8, 12.8), hz];
  }

  const defaultY =
    shot.shot_type === "volley"
      ? shot.player === "near"
        ? -3.4
        : 3.4
      : shot.shot_type === "serve"
      ? shot.player === "near"
        ? -11.8
        : 11.8
      : shot.player === "near"
      ? -10.5
      : 10.5;
  return [clamp(hx, -5.2, 5.2), defaultY, hz];
}

export function resolvePlayerAnchorXY(
  shot: ShotEvent,
  playerTracks: PlayerTrackFrame[],
  handedness: Handedness
): [number, number] {
  const [hx, hy] = resolveEffectiveHitPos(shot, playerTracks);
  const dirY = hy <= 0 ? 1 : -1;
  const domSign = handedness === "right" ? 1 : -1;

  let best: PlayerTrackFrame | null = null;
  let bestD = 999;
  for (const t of playerTracks) {
    if (t.side !== shot.player) continue;
    const df = Math.abs(t.frame_idx - shot.hit_frame);
    if (df <= 12 && df < bestD) {
      bestD = df;
      best = t;
    }
  }
  const sameHalf =
    best !== null &&
    ((dirY > 0 && best.foot_y_m <= -0.9) || (dirY < 0 && best.foot_y_m >= 0.9));
  if (best && sameHalf && Math.hypot(best.foot_x_m - hx, best.foot_y_m - hy) <= 2.8) {
    return [clamp(best.foot_x_m, -6.2, 6.2), best.foot_y_m];
  }

  let lat = -0.56 * dirY * domSign;
  let yOff = -0.34 * dirY;
  if (shot.shot_type === "serve" || shot.shot_type === "overhead") {
    lat = -0.14 * dirY * domSign;
    yOff = -0.22 * dirY;
  } else if (shot.shot_type === "backhand") {
    lat = 0.56 * dirY * domSign;
  }
  const idealX = clamp(hx + lat, -6.2, 6.2);
  const idealY =
    dirY > 0 ? clamp(hy + yOff, -13.5, -1.0) : clamp(hy + yOff, 1.0, 13.5);
  return [idealX, idealY];
}

interface SmoothedRealPoseSample {
  footX: number;
  footY: number;
  hipDx: number;
  hipZ: number;
  shoulderMidDx: number;
  shoulderZ: number;
  shoulderWidthM: number;
  shoulderSignedDx: number; // r_shoulder_x - l_shoulder_x in meters
  lWristDx: number;
  lWristZ: number;
  lWristConf: number;
  rWristDx: number;
  rWristZ: number;
  rWristConf: number;
  lElbowDx: number;
  lElbowZ: number;
  rElbowDx: number;
  rElbowZ: number;
  lAnkleDx: number;
  lAnkleZ: number;
  rAnkleDx: number;
  rAnkleZ: number;
  lKneeDx: number;
  lKneeZ: number;
  rKneeDx: number;
  rKneeZ: number;
  hasKps: boolean;
}

function sampleRealPlayerMotion(
  shot: ShotEvent,
  playerTracks: PlayerTrackFrame[] | undefined,
  calibration: CourtCalibration | undefined,
  phase: number,
  fallbackFootXY: [number, number]
): SmoothedRealPoseSample | null {
  if (!playerTracks || playerTracks.length === 0) return null;

  const preFrames = 14;
  const postFrames = 16;
  const targetFrame =
    phase <= IMPACT_PHASE
      ? shot.hit_frame - (1 - phase / IMPACT_PHASE) * preFrames
      : shot.hit_frame + ((phase - IMPACT_PHASE) / (1 - IMPACT_PHASE)) * postFrames;

  const win = playerTracks.filter(
    (t) =>
      t.side === shot.player &&
      t.frame_idx >= shot.hit_frame - 20 &&
      t.frame_idx <= shot.hit_frame + 22
  );
  if (win.length < 3) return null;

  const dirY = fallbackFootXY[1] <= 0 ? 1 : -1;
  const sigma = 2.2;

  let wFoot = 0;
  let footX = 0;
  let footY = 0;

  let wKp = 0;
  let hipDx = 0;
  let hipZ = 0;
  let shMidDx = 0;
  let shZ = 0;
  let shW = 0;
  let shSignedDx = 0;

  let wLW = 0, lWristDx = 0, lWristZ = 0;
  let wRW = 0, rWristDx = 0, rWristZ = 0;
  let wLE = 0, lElbowDx = 0, lElbowZ = 0;
  let wRE = 0, rElbowDx = 0, rElbowZ = 0;
  let wLA = 0, lAnkleDx = 0, lAnkleZ = 0;
  let wRA = 0, rAnkleDx = 0, rAnkleZ = 0;
  let wLK = 0, lKneeDx = 0, lKneeZ = 0;
  let wRK = 0, rKneeDx = 0, rKneeZ = 0;

  for (const t of win) {
    const df = t.frame_idx - targetFrame;
    if (Math.abs(df) > 7.5) continue;
    const sameHalf =
      (dirY > 0 && t.foot_y_m <= -0.8) || (dirY < 0 && t.foot_y_m >= 0.8);
    if (!sameHalf) continue;

    const w = Math.exp(-0.5 * (df / sigma) * (df / sigma));
    footX += w * t.foot_x_m;
    footY += w * t.foot_y_m;
    wFoot += w;

    const kps = t.pose_keypoints;
    if (!kps) continue;

    const [bx1, by1, bx2, by2] = t.bbox;
    const bh = Math.max(40, by2 - by1);

    // Camera-calibrated pixels-per-meter at the player's actual 3D court depth!
    // Preserves real lunges/crouches instead of stretching crouched bboxes back to 1.75m.
    let pxPerM = bh / 1.72;
    if (calibration) {
      const p0 = project3DToImage([t.foot_x_m, t.foot_y_m, 0.0], calibration);
      const p1 = project3DToImage([t.foot_x_m, t.foot_y_m, 1.75], calibration);
      if (p0 && p1) {
        const span = Math.abs(p0[1] - p1[1]);
        if (span >= 35 && span <= 480) {
          pxPerM = span / 1.75;
        }
      }
    }
    pxPerM = clamp(pxPerM, 26, 320);

    const la = kps.l_ankle;
    const ra = kps.r_ankle;
    const goodAnk = [la, ra].filter((a): a is [number, number, number] => Boolean(a && a[2] >= 0.22));
    const ancU =
      goodAnk.length > 0
        ? goodAnk.reduce((s, a) => s + a[0], 0) / goodAnk.length
        : 0.5 * (bx1 + bx2);
    const ancV =
      goodAnk.length > 0 ? Math.max(...goodAnk.map((a) => a[1])) : by2;

    const lift = (kp?: [number, number, number]): [number, number, number] | null => {
      if (!kp || kp[2] < 0.22) return null;
      const dx = clamp((kp[0] - ancU) / pxPerM, -1.15, 1.15);
      const z = clamp((ancV - kp[1]) / pxPerM, 0.03, 2.55);
      return [dx, z, kp[2]];
    };

    const ls = lift(kps.l_shoulder);
    const rs = lift(kps.r_shoulder);
    const lh = lift(kps.l_hip);
    const rh = lift(kps.r_hip);
    if (ls && rs && lh && rh) {
      wKp += w;
      hipDx += w * 0.5 * (lh[0] + rh[0]);
      hipZ += w * clamp(0.5 * (lh[1] + rh[1]), 0.52, 1.15);
      shMidDx += w * 0.5 * (ls[0] + rs[0]);
      shZ += w * clamp(0.5 * (ls[1] + rs[1]), 0.92, 1.68);
      shW += w * Math.abs(rs[0] - ls[0]);
      shSignedDx += w * (rs[0] - ls[0]);
    }

    const lw = lift(kps.l_wrist);
    if (lw) {
      const ww = w * lw[2];
      lWristDx += ww * lw[0];
      lWristZ += ww * lw[1];
      wLW += ww;
    }
    const rw = lift(kps.r_wrist);
    if (rw) {
      const ww = w * rw[2];
      rWristDx += ww * rw[0];
      rWristZ += ww * rw[1];
      wRW += ww;
    }
    const le = lift(kps.l_elbow);
    if (le) {
      const ww = w * le[2];
      lElbowDx += ww * le[0];
      lElbowZ += ww * le[1];
      wLE += ww;
    }
    const re = lift(kps.r_elbow);
    if (re) {
      const ww = w * re[2];
      rElbowDx += ww * re[0];
      rElbowZ += ww * re[1];
      wRE += ww;
    }
    const laL = lift(la);
    if (laL) {
      const ww = w * laL[2];
      lAnkleDx += ww * laL[0];
      lAnkleZ += ww * laL[1];
      wLA += ww;
    }
    const raL = lift(ra);
    if (raL) {
      const ww = w * raL[2];
      rAnkleDx += ww * raL[0];
      rAnkleZ += ww * raL[1];
      wRA += ww;
    }
    const lk = lift(kps.l_knee);
    if (lk) {
      const ww = w * lk[2];
      lKneeDx += ww * lk[0];
      lKneeZ += ww * lk[1];
      wLK += ww;
    }
    const rk = lift(kps.r_knee);
    if (rk) {
      const ww = w * rk[2];
      rKneeDx += ww * rk[0];
      rKneeZ += ww * rk[1];
      wRK += ww;
    }
  }

  if (wFoot < 1e-4) return null;

  return {
    footX: clamp(footX / wFoot, -6.4, 6.4),
    footY:
      dirY > 0
        ? clamp(footY / wFoot, -13.6, -1.0)
        : clamp(footY / wFoot, 1.0, 13.6),
    hipDx: wKp > 1e-4 ? hipDx / wKp : 0,
    hipZ: wKp > 1e-4 ? hipZ / wKp : 0.86,
    shoulderMidDx: wKp > 1e-4 ? shMidDx / wKp : 0,
    shoulderZ: wKp > 1e-4 ? shZ / wKp : 1.36,
    shoulderWidthM: wKp > 1e-4 ? shW / wKp : 0.36,
    shoulderSignedDx: wKp > 1e-4 ? shSignedDx / wKp : 0.36 * dirY,
    lWristDx: wLW > 1e-4 ? lWristDx / wLW : -0.25,
    lWristZ: wLW > 1e-4 ? lWristZ / wLW : 1.0,
    lWristConf: wLW / Math.max(wFoot, 1e-4),
    rWristDx: wRW > 1e-4 ? rWristDx / wRW : 0.25,
    rWristZ: wRW > 1e-4 ? rWristZ / wRW : 1.0,
    rWristConf: wRW / Math.max(wFoot, 1e-4),
    lElbowDx: wLE > 1e-4 ? lElbowDx / wLE : -0.22,
    lElbowZ: wLE > 1e-4 ? lElbowZ / wLE : 1.12,
    rElbowDx: wRE > 1e-4 ? rElbowDx / wRE : 0.22,
    rElbowZ: wRE > 1e-4 ? rElbowZ / wRE : 1.12,
    lAnkleDx: wLA > 1e-4 ? lAnkleDx / wLA : -0.18,
    lAnkleZ: wLA > 1e-4 ? lAnkleZ / wLA : 0.05,
    rAnkleDx: wRA > 1e-4 ? rAnkleDx / wRA : 0.18,
    rAnkleZ: wRA > 1e-4 ? rAnkleZ / wRA : 0.05,
    lKneeDx: wLK > 1e-4 ? lKneeDx / wLK : -0.16,
    lKneeZ: wLK > 1e-4 ? lKneeZ / wLK : 0.45,
    rKneeDx: wRK > 1e-4 ? rKneeDx / wRK : 0.16,
    rKneeZ: wRK > 1e-4 ? rKneeZ / wRK : 0.45,
    hasKps: wKp >= 0.15,
  };
}

export function computeMannequinPose(
  shot: ShotEvent,
  footXY: [number, number],
  handedness: Handedness,
  phase: number,
  playerTracks?: PlayerTrackFrame[],
  calibration?: CourtCalibration
): MannequinPose3D {
  const p = clamp(phase, 0, 1);
  const [anchorX, anchorY] = footXY;

  // INVARIANT: ALWAYS face the net (Y=0) from whichever court half the mannequin stands on!
  const dirY: 1 | -1 = anchorY <= 0 ? 1 : -1;
  const fwd: Vec3 = [0, dirY, 0];
  const rightVec: Vec3 = [dirY, 0, 0];
  const upVec: Vec3 = [0, 0, 1];

  const domIsRight = handedness === "right";
  const domSide: "r" | "l" = domIsRight ? "r" : "l";
  const domSign = domIsRight ? 1 : -1;

  // Sample real video motion capture (YOLOv8n-Pose 13 keypoints + real court footwork!)
  const realSample = sampleRealPlayerMotion(
    shot,
    playerTracks,
    calibration,
    p,
    footXY
  );
  const realAtImpact = sampleRealPlayerMotion(
    shot,
    playerTracks,
    calibration,
    IMPACT_PHASE,
    footXY
  );

  // Use real smooth court sprint/slide footwork when available!
  const baseX = realSample ? realSample.footX : anchorX;
  const baseY = realSample ? realSample.footY : anchorY;

  // Auto-detect whether a slice/dropshot/volley was struck on the BACKHAND or FOREHAND side!
  const [rawHx, rawHy, rawHz] = shot.hit_pos_m;
  const impactFootX = realAtImpact ? realAtImpact.footX : anchorX;
  const impactFootY = realAtImpact ? realAtImpact.footY : anchorY;
  const hitLatRelDom = (rawHx - impactFootX) * dirY * domSign;

  const isServe = shot.shot_type === "serve" || shot.shot_type === "overhead";
  const isSlice = shot.shot_type === "slice";
  const isVolley = shot.shot_type === "volley";
  const isDropshot =
    isSlice &&
    shot.bounce_pos_m !== null &&
    shot.bounce_pos_m !== undefined &&
    Math.abs(shot.bounce_pos_m[1]) <= 5.2 &&
    shot.speed_kmh < 78;

  // If the ball was struck clearly on the player's non-dominant side (e.g. Alcaraz sliding
  // to his LEFT for a backhand dropshot!), mirror the stroke naturally onto the backhand side!
  const isBhSide =
    shot.shot_type === "backhand" ||
    (!isServe && hitLatRelDom < -0.25);

  // Detect whether real video shows a 2-handed grip at contact
  const twoHandedBh =
    shot.shot_type === "backhand" ||
    (isBhSide &&
      realAtImpact !== null &&
      realAtImpact.hasKps &&
      realAtImpact.lWristConf > 0.3 &&
      realAtImpact.rWristConf > 0.3 &&
      Math.hypot(
        realAtImpact.lWristDx - realAtImpact.rWristDx,
        realAtImpact.lWristZ - realAtImpact.rWristZ
      ) < 0.28);

  // Outgoing shot direction vector (used to aim racket strings squarely toward the target!)
  let outDir: Vec3 = [0, dirY, 0.18];
  if (shot.bounce_pos_m && shot.bounce_pos_m[1] * dirY > 0.2) {
    outDir = norm([
      shot.bounce_pos_m[0] - rawHx,
      shot.bounce_pos_m[1] - rawHy,
      isDropshot ? 0.35 : isServe ? -0.12 : 0.16,
    ]);
  }

  // Realistic contact point guaranteed within natural reach of the player's impact stance
  const sameHalfHit = (dirY > 0 && rawHy <= -0.5) || (dirY < 0 && rawHy >= 0.5);
  let hitPt: Vec3;
  if (sameHalfHit && Math.hypot(rawHx - impactFootX, rawHy - impactFootY) <= 1.55) {
    const zMin = isDropshot || isSlice ? 0.58 : 0.55;
    const zMax = isServe ? 3.05 : 1.75;
    hitPt = [rawHx, rawHy, clamp(rawHz < 0.45 ? 0.78 : rawHz, zMin, zMax)];
  } else {
    const latHit = (isBhSide ? -0.58 : isServe ? 0.14 : 0.58) * domSign;
    const fwdHit = isServe ? 0.32 : isDropshot ? 0.54 : 0.48;
    const zHit = isServe
      ? 2.48
      : isDropshot
      ? 0.78
      : isVolley
      ? 1.15
      : clamp(rawHz, 0.75, 1.32);
    hitPt = add(
      add(
        add([impactFootX, impactFootY, 0], scale(rightVec, latHit)),
        scale(fwd, fwdHit)
      ),
      scale(upVec, zHit)
    );
  }

  // 1. Athletic Lower-Body Weight Transfer & Real Pelvis Height (captures real lunges/crouches!)
  const stepT =
    p <= 0.22
      ? 0.25 * smoothstep(p / 0.22)
      : p <= 0.55
      ? 0.25 + 0.75 * smoothstep((p - 0.22) / 0.33)
      : 1.0;

  let jumpZ = 0;
  if (isServe && p >= 0.24 && p <= 0.66) {
    const peakJump = Math.min(0.36, Math.max(0.14, hitPt[2] - 2.05));
    jumpZ = peakJump * Math.sin(((p - 0.24) / 0.42) * Math.PI);
  } else if (!isVolley && !isDropshot && shot.speed_kmh >= 105 && p >= 0.34 && p <= 0.54) {
    jumpZ = 0.06 * Math.sin(((p - 0.34) / 0.20) * Math.PI);
  }

  let procCrouch = 0.10;
  if (p < 0.28) procCrouch = 0.07 + 0.12 * smoothstep(p / 0.28);
  else if (p <= IMPACT_PHASE)
    procCrouch = 0.19 - 0.11 * smoothstep((p - 0.28) / (IMPACT_PHASE - 0.28));
  else if (p <= 0.75)
    procCrouch = 0.08 + 0.04 * smoothstep((p - IMPACT_PHASE) / (0.75 - IMPACT_PHASE));

  // Blend real YOLOv8-Pose hip crouch & lateral lunge smoothly with anatomical floor/ceiling
  const pelvisX = realSample?.hasKps
    ? baseX + clamp(realSample.hipDx, -0.35, 0.35)
    : baseX + fwd[0] * (0.24 * stepT);
  const pelvisY = realSample
    ? baseY + fwd[1] * (0.10 * stepT)
    : baseY + fwd[1] * (0.24 * stepT);
  const pelvisZ = realSample?.hasKps
    ? clamp(0.65 * realSample.hipZ + 0.35 * (0.91 - procCrouch) + jumpZ, 0.58, 1.18)
    : 0.91 - procCrouch + jumpZ;

  const pelvis: Vec3 = [pelvisX, pelvisY, pelvisZ];

  // 2. Smooth Athletic Hip-Shoulder Rotation (X-Factor Coil -> Uncoil -> Follow-Through)
  const coilDir = isBhSide ? -domSign : domSign;
  const maxCoil = isVolley ? 0.48 : isDropshot ? 0.68 : isServe ? 1.02 : 1.08;
  const followYaw = isVolley ? -0.25 : isDropshot ? -0.22 : isServe ? -0.62 : -0.74;

  let hipYaw = 0;
  let shoulderYaw = 0;
  if (p <= 0.24) {
    const u = smoothstep(p / 0.24);
    shoulderYaw = coilDir * (0.25 + (maxCoil - 0.25) * u);
    hipYaw = coilDir * (0.16 + (maxCoil * 0.55 - 0.16) * u);
  } else if (p <= IMPACT_PHASE) {
    const u = smoothstep((p - 0.24) / (IMPACT_PHASE - 0.24));
    const uHip = easeOutCubic(Math.min(1, (p - 0.22) / (IMPACT_PHASE - 0.22)));
    hipYaw = coilDir * (maxCoil * 0.55 * (1 - uHip) - 0.08 * uHip);
    shoulderYaw = coilDir * (maxCoil * (1 - u) + 0.08 * u);
  } else if (p <= 0.78) {
    const u = smoothstep((p - IMPACT_PHASE) / (0.78 - IMPACT_PHASE));
    hipYaw = coilDir * (-0.08 * (1 - u) + followYaw * 0.42 * u);
    shoulderYaw = coilDir * (0.08 * (1 - u) + followYaw * u);
  } else {
    const u = smoothstep((p - 0.78) / 0.22);
    hipYaw = coilDir * (followYaw * 0.42 * (1 - 0.35 * u));
    shoulderYaw = coilDir * (followYaw * (1 - 0.30 * u));
  }

  // Real lateral torso lean from YOLOv8-Pose (captures running lunge lean toward the ball!)
  let latLean = 0;
  if (realSample?.hasKps) {
    latLean = clamp((realSample.shoulderMidDx - realSample.hipDx) * 1.15, -0.34, 0.34);
  }
  let tiltFwd = isDropshot ? 0.24 : 0.15 + 0.05 * Math.sin(Math.min(1, p / 0.6) * Math.PI);
  if (isServe) {
    if (p <= 0.28) tiltFwd = -0.20 * smoothstep(p / 0.28);
    else if (p <= 0.58) tiltFwd = -0.20 + 0.42 * smoothstep((p - 0.28) / 0.30);
    else tiltFwd = 0.22 - 0.08 * smoothstep((p - 0.58) / 0.42);
  }

  const hipFwd = norm(add(scale(fwd, Math.cos(hipYaw)), scale(rightVec, Math.sin(hipYaw))));
  const hipRight = norm(cross(hipFwd, upVec));

  const torsoFwd = norm(
    add(scale(fwd, Math.cos(shoulderYaw)), scale(rightVec, Math.sin(shoulderYaw)))
  );
  const torsoRight = norm(cross(torsoFwd, upVec));
  // Combine natural forward athletic lean + real lateral lunge tilt!
  const torsoUp = norm(
    add(add(upVec, scale(fwd, tiltFwd)), [latLean, 0, 0])
  );

  // Heroic 8-head Body-kun proportions matching packages/subject.jpg
  const spine = add(pelvis, scale(torsoUp, 0.22));
  const chest = add(spine, scale(torsoUp, 0.24));
  const neck = add(chest, scale(torsoUp, 0.12));
  const head = add(neck, scale(torsoUp, 0.15));

  const rShoulder = add(chest, scale(torsoRight, 0.195));
  const lShoulder = sub(chest, scale(torsoRight, 0.195));

  // 3. Authentic Footwork (driven by real YOLOv8-Pose ankle spread + grounded stride!)
  const lHip = sub(pelvis, scale(hipRight, 0.105));
  const rHip = add(pelvis, scale(hipRight, 0.105));
  const backHeelLift = isServe ? 0 : 0.06 * smoothstep(Math.max(0, p - 0.36) / 0.32);

  let lAnkleTarget: Vec3;
  let rAnkleTarget: Vec3;

  if (realSample?.hasKps) {
    // Use real lateral stance width (captures wide sliding lunges!) + grounded athletic stride depth
    const spreadL = clamp(realSample.lAnkleDx, -0.58, 0.58);
    const spreadR = clamp(realSample.rAnkleDx, -0.58, 0.58);
    const strideFwd = isBhSide ? 0.22 : 0.18;
    const lDepth = (domIsRight && !isBhSide) || (!domIsRight && isBhSide)
      ? strideFwd + 0.12 * stepT
      : -strideFwd * 0.85;
    const rDepth = (domIsRight && !isBhSide) || (!domIsRight && isBhSide)
      ? -strideFwd * 0.85
      : strideFwd + 0.12 * stepT;
    lAnkleTarget = [
      baseX + spreadL,
      baseY + dirY * lDepth,
      0.04 + clamp(realSample.lAnkleZ - 0.04, 0, 0.14) + jumpZ * 0.85,
    ];
    rAnkleTarget = [
      baseX + spreadR,
      baseY + dirY * rDepth,
      0.04 + clamp(realSample.rAnkleZ - 0.04, 0, 0.14) + jumpZ * 0.85,
    ];
  } else {
    let frontFoot: Vec3;
    let backFoot: Vec3;
    if (isServe) {
      frontFoot = add(
        sub([baseX, baseY, 0.04 + jumpZ * 0.85], scale(rightVec, domSign * 0.16)),
        scale(fwd, 0.24 + 0.20 * stepT)
      );
      backFoot = add(
        add([baseX, baseY, 0.04 + jumpZ * 0.95], scale(rightVec, domSign * 0.20)),
        scale(fwd, -(0.20 - 0.16 * stepT))
      );
      if (p > 0.55) {
        backFoot = [backFoot[0], backFoot[1], backFoot[2] + 0.16 * smoothstep((p - 0.55) / 0.25)];
      }
    } else if (isBhSide) {
      frontFoot = add(
        add([baseX, baseY, 0.04 + jumpZ * 0.8], scale(rightVec, domSign * 0.14)),
        scale(fwd, 0.20 + 0.22 * stepT)
      );
      backFoot = add(
        sub([baseX, baseY, 0.04 + backHeelLift + jumpZ * 0.8], scale(rightVec, domSign * 0.26)),
        scale(fwd, -0.20)
      );
    } else {
      frontFoot = add(
        sub([baseX, baseY, 0.04 + jumpZ * 0.8], scale(rightVec, domSign * 0.24)),
        scale(fwd, 0.16 + 0.20 * stepT)
      );
      backFoot = add(
        add([baseX, baseY, 0.04 + backHeelLift + jumpZ * 0.8], scale(rightVec, domSign * 0.28)),
        scale(fwd, -0.16)
      );
    }
    [rAnkleTarget, lAnkleTarget] =
      (domIsRight && !isBhSide) || (!domIsRight && isBhSide)
        ? [backFoot, frontFoot]
        : [frontFoot, backFoot];
  }

  // Always bend knees naturally forward toward the net / real knee direction
  const lKneeHint = norm(add(fwd, scale(hipRight, -0.14)));
  const rKneeHint = norm(add(fwd, scale(hipRight, 0.14)));
  const [lKnee, lAnkle] = solveArmIK(lHip, lAnkleTarget, 0.44, 0.43, lKneeHint);
  const [rKnee, rAnkle] = solveArmIK(rHip, rAnkleTarget, 0.44, 0.43, rKneeHint);

  // 4. Dominant Racket Arm (Blends REAL YOLOv8-Pose wrist + smooth stroke arc + exact impact lock!)
  const domShoulder = domIsRight ? rShoulder : lShoulder;
  const nonShoulder = domIsRight ? lShoulder : rShoulder;
  const sideMult = isBhSide ? -domSign : domSign;

  let impactRacketDir: Vec3;
  if (isServe) {
    impactRacketDir = norm(
      add(add(scale(upVec, 0.90), scale(fwd, 0.36)), scale(rightVec, domSign * 0.14))
    );
  } else if (isDropshot || isSlice) {
    impactRacketDir = norm(
      add(add(scale(rightVec, sideMult * 0.72), scale(fwd, 0.56)), scale(upVec, 0.12))
    );
  } else if (isVolley) {
    impactRacketDir = norm(
      add(add(scale(rightVec, sideMult * 0.62), scale(fwd, 0.52)), scale(upVec, 0.44))
    );
  } else {
    impactRacketDir = norm(
      add(add(scale(rightVec, sideMult * 0.84), scale(fwd, 0.42)), scale(upVec, 0.16))
    );
  }

  const toHit = sub(hitPt, domShoulder);
  const distHit = len(toHit);
  const reachHit =
    distHit > 0.94 ? add(domShoulder, scale(toHit, 0.94 / distHit)) : hitPt;
  const impactWrist = sub(reachHit, scale(impactRacketDir, 0.42));

  // Procedural clean tennis stroke keyframes (respecting true forehand vs backhand side!)
  let prepWrist: Vec3;
  let prepRDir: Vec3;
  let dropWrist: Vec3;
  let dropRDir: Vec3;
  let followWrist: Vec3;
  let followRDir: Vec3;

  if (isServe) {
    prepWrist = add(
      add(domShoulder, scale(rightVec, domSign * 0.28)),
      add(scale(fwd, -0.16), scale(upVec, 0.28))
    );
    prepRDir = norm(
      add(add(scale(upVec, 0.80), scale(fwd, -0.35)), scale(rightVec, domSign * 0.28))
    );
    dropWrist = add(
      add(domShoulder, scale(rightVec, domSign * 0.14)),
      add(scale(fwd, -0.22), scale(upVec, 0.22))
    );
    dropRDir = norm(
      add(add(scale(upVec, -0.82), scale(fwd, -0.40)), scale(rightVec, domSign * 0.15))
    );
    followWrist = add(
      add(domShoulder, scale(rightVec, -domSign * 0.24)),
      add(scale(fwd, 0.28), scale(upVec, -0.22))
    );
    followRDir = norm(
      add(add(scale(rightVec, -domSign * 0.48), scale(fwd, 0.34)), scale(upVec, -0.76))
    );
  } else if (isDropshot || isSlice) {
    // Authentic delicate slice / dropshot: high shoulder prep -> smooth carving under-cut -> soft forward touch!
    prepWrist = add(
      add(domShoulder, scale(rightVec, sideMult * 0.34)),
      add(scale(fwd, -0.18), scale(upVec, 0.20))
    );
    prepRDir = norm(
      add(add(scale(rightVec, sideMult * 0.45), scale(fwd, -0.40)), scale(upVec, 0.74))
    );
    dropWrist = add(
      add(domShoulder, scale(rightVec, sideMult * 0.40)),
      add(scale(fwd, 0.04), scale(upVec, 0.04))
    );
    dropRDir = norm(
      add(add(scale(rightVec, sideMult * 0.65), scale(fwd, 0.20)), scale(upVec, 0.42))
    );
    followWrist = add(
      add(domShoulder, scale(rightVec, sideMult * 0.12)),
      add(scale(fwd, 0.46), scale(upVec, -0.02))
    );
    followRDir = norm(
      add(add(scale(rightVec, sideMult * 0.20), scale(fwd, 0.86)), scale(upVec, 0.34))
    );
  } else if (isBhSide) {
    prepWrist = add(
      add(domShoulder, scale(rightVec, -domSign * 0.32)),
      add(scale(fwd, -0.32), scale(upVec, 0.04))
    );
    prepRDir = norm(
      add(add(scale(rightVec, -domSign * 0.42), scale(fwd, -0.78)), scale(upVec, 0.26))
    );
    dropWrist = add(
      add(domShoulder, scale(rightVec, -domSign * 0.35)),
      add(scale(fwd, -0.22), scale(upVec, -0.18))
    );
    dropRDir = norm(
      add(add(scale(rightVec, -domSign * 0.56), scale(fwd, -0.62)), scale(upVec, -0.32))
    );
    followWrist = add(
      add(domShoulder, scale(rightVec, domSign * 0.26)),
      add(scale(fwd, 0.28), scale(upVec, 0.30))
    );
    followRDir = norm(
      add(add(scale(rightVec, domSign * 0.60), scale(fwd, 0.26)), scale(upVec, 0.72))
    );
  } else if (isVolley) {
    prepWrist = add(
      add(domShoulder, scale(rightVec, sideMult * 0.34)),
      add(scale(fwd, 0.14), scale(upVec, 0.14))
    );
    prepRDir = norm(
      add(add(scale(rightVec, sideMult * 0.38), scale(fwd, 0.42)), scale(upVec, 0.82))
    );
    dropWrist = prepWrist;
    dropRDir = prepRDir;
    followWrist = add(
      add(domShoulder, scale(rightVec, sideMult * 0.14)),
      add(scale(fwd, 0.46), scale(upVec, 0.04))
    );
    followRDir = norm(
      add(add(scale(rightVec, sideMult * 0.24), scale(fwd, 0.76)), scale(upVec, 0.55))
    );
  } else {
    prepWrist = add(
      add(domShoulder, scale(rightVec, domSign * 0.36)),
      add(scale(fwd, -0.30), scale(upVec, 0.14))
    );
    prepRDir = norm(
      add(add(scale(rightVec, domSign * 0.36), scale(fwd, -0.66)), scale(upVec, 0.60))
    );
    dropWrist = add(
      add(domShoulder, scale(rightVec, domSign * 0.42)),
      add(scale(fwd, -0.22), scale(upVec, -0.20))
    );
    dropRDir = norm(
      add(add(scale(rightVec, domSign * 0.52), scale(fwd, -0.66)), scale(upVec, -0.38))
    );
    followWrist = add(
      add(domShoulder, scale(rightVec, -domSign * 0.28)),
      add(scale(fwd, 0.26), scale(upVec, 0.28))
    );
    followRDir = norm(
      add(add(scale(rightVec, -domSign * 0.64), scale(fwd, 0.20)), scale(upVec, 0.68))
    );
  }

  let procWrist: Vec3;
  let racketDir: Vec3;
  if (p <= 0.20) {
    const u = smoothstep(p / 0.20);
    const startW = add(
      add(domShoulder, scale(rightVec, sideMult * 0.22)),
      add(scale(fwd, 0.22), scale(upVec, -0.06))
    );
    const startR = norm(add(scale(fwd, 0.74), scale(upVec, 0.64)));
    procWrist = lerpVec(startW, prepWrist, u);
    racketDir = norm(lerpVec(startR, prepRDir, u));
  } else if (p <= 0.31) {
    const u = smoothstep((p - 0.20) / 0.11);
    procWrist = lerpVec(prepWrist, dropWrist, u);
    racketDir = norm(lerpVec(prepRDir, dropRDir, u));
  } else if (p <= IMPACT_PHASE) {
    const u = smoothstep((p - 0.31) / (IMPACT_PHASE - 0.31));
    procWrist = lerpVec(dropWrist, impactWrist, u);
    racketDir = norm(lerpVec(dropRDir, impactRacketDir, u));
  } else if (p <= 0.80) {
    const u = easeOutCubic((p - IMPACT_PHASE) / (0.80 - IMPACT_PHASE));
    procWrist = lerpVec(impactWrist, followWrist, u);
    racketDir = norm(lerpVec(impactRacketDir, followRDir, u));
  } else {
    const u = smoothstep((p - 0.80) / 0.20);
    procWrist = lerpVec(followWrist, sub(followWrist, scale(upVec, 0.04)), u);
    racketDir = followRDir;
  }

  // Retarget real tracked dominant wrist (lateral X + height Z) while locking cleanly to ball at impact!
  let domWristTarget = procWrist;
  const domConf = realSample ? (domIsRight ? realSample.rWristConf : realSample.lWristConf) : 0;
  if (realSample?.hasKps && domConf >= 0.25) {
    const realDomDx = domIsRight ? realSample.rWristDx : realSample.lWristDx;
    const realDomZ = domIsRight ? realSample.rWristZ : realSample.lWristZ;
    const impactLock = Math.exp(-Math.pow((p - IMPACT_PHASE) / 0.12, 2));
    const realWeight = 0.62 * (1 - 0.65 * impactLock);
    domWristTarget = [
      procWrist[0] * (1 - realWeight) + (baseX + realDomDx) * realWeight,
      procWrist[1],
      procWrist[2] * (1 - realWeight) + clamp(realDomZ, 0.42, 2.35) * realWeight,
    ];
  }

  const domBend = norm(
    sub(sub(scale(rightVec, domSign * 0.48), scale(upVec, 0.58)), scale(fwd, 0.20))
  );
  const [domElbow, domWrist] = solveArmIK(domShoulder, domWristTarget, 0.29, 0.27, domBend);

  // 5. Non-Dominant Arm (2-Handed Grip OR Real YOLOv8-Pose Counterbalance/Toss Arm!)
  let nonTarget: Vec3;
  if (isServe) {
    if (p <= 0.32) {
      const tossU = smoothstep(p / 0.28);
      nonTarget = add(nonShoulder, add(scale(fwd, 0.28 * tossU), scale(upVec, 0.48 * tossU)));
    } else {
      const tuckU = smoothstep((p - 0.32) / 0.24);
      const tossTop = add(nonShoulder, add(scale(fwd, 0.28), scale(upVec, 0.48)));
      const tuckPos = add(chest, add(scale(fwd, 0.18), scale(upVec, -0.16)));
      nonTarget = lerpVec(tossTop, tuckPos, tuckU);
    }
  } else if (twoHandedBh) {
    nonTarget = add(domWrist, scale(racketDir, 0.105));
  } else {
    const trackPt = add(
      add(nonShoulder, scale(rightVec, sideMult * 0.20)),
      add(scale(fwd, 0.30), scale(upVec, 0.04))
    );
    const tuckPt = add(
      sub(nonShoulder, scale(rightVec, sideMult * 0.28)),
      add(scale(fwd, 0.12), scale(upVec, -0.14))
    );
    const procNon = p <= 0.28 ? trackPt : lerpVec(trackPt, tuckPt, smoothstep((p - 0.28) / 0.26));

    const nonConf = realSample ? (domIsRight ? realSample.lWristConf : realSample.rWristConf) : 0;
    if (realSample?.hasKps && nonConf >= 0.25) {
      const realNonDx = domIsRight ? realSample.lWristDx : realSample.rWristDx;
      const realNonZ = domIsRight ? realSample.lWristZ : realSample.rWristZ;
      nonTarget = [
        procNon[0] * 0.35 + (baseX + realNonDx) * 0.65,
        procNon[1],
        procNon[2] * 0.35 + clamp(realNonZ, 0.42, 2.05) * 0.65,
      ];
    } else {
      nonTarget = procNon;
    }
  }

  const nonBend = norm(
    sub(sub(scale(rightVec, -domSign * 0.52), scale(upVec, 0.54)), scale(fwd, 0.18))
  );
  const [nonElbow, nonWrist] = solveArmIK(nonShoulder, nonTarget, 0.29, 0.27, nonBend);

  const [rElbow, rWrist, lElbow, lWrist] = domIsRight
    ? [domElbow, domWrist, nonElbow, nonWrist]
    : [nonElbow, nonWrist, domElbow, domWrist];

  // 6. Realistic Pro Tennis Racket Geometry (Butt Cap -> Grip -> Y-Throat -> Oval Hoop)
  const racketButt = sub(domWrist, scale(racketDir, 0.045));
  const racketThroat = add(racketButt, scale(racketDir, 0.21));
  const hoopCenter = add(racketButt, scale(racketDir, 0.515));

  // Orient string bed normal cleanly toward the outgoing shot trajectory at contact!
  let hoopU = cross(racketDir, outDir);
  if (len(hoopU) < 0.15) {
    hoopU = cross(racketDir, upVec);
    if (len(hoopU) < 0.15) hoopU = cross(racketDir, rightVec);
  }
  hoopU = norm(hoopU);

  const rxH = 0.16;
  const ryH = 0.12;
  const racketHoop: Vec3[] = [];
  for (let k = 0; k < 16; k++) {
    const ang = (2 * Math.PI * k) / 16;
    const pt = add(
      add(hoopCenter, scale(racketDir, rxH * Math.cos(ang))),
      scale(hoopU, ryH * Math.sin(ang))
    );
    racketHoop.push(pt);
  }

  const throatBase = add(racketButt, scale(racketDir, 0.37));
  const racketThroatLeft = add(throatBase, scale(hoopU, -0.072));
  const racketThroatRight = add(throatBase, scale(hoopU, 0.072));

  return {
    joints: {
      pelvis,
      spine,
      chest,
      neck,
      head,
      l_shoulder: lShoulder,
      l_elbow: lElbow,
      l_wrist: lWrist,
      r_shoulder: rShoulder,
      r_elbow: rElbow,
      r_wrist: rWrist,
      l_hip: lHip,
      l_knee: lKnee,
      l_ankle: lAnkle,
      r_hip: rHip,
      r_knee: rKnee,
      r_ankle: rAnkle,
    },
    racket_butt: racketButt,
    racket_throat: racketThroat,
    racket_throat_left: racketThroatLeft,
    racket_throat_right: racketThroatRight,
    racket_hoop: racketHoop,
    racket_dir: racketDir,
    racket_hoop_u: hoopU,
    sweetspot: hoopCenter,
    dominant_side: domSide,
    facing_dir_y: dirY,
  };
}

export function evalWinnerBallPos(
  shot: ShotEvent,
  phase: number,
  sweetspotPos: Vec3,
  playerTracks: PlayerTrackFrame[] = []
): { pos: Vec3; trail: Vec3[] } {
  const p = clamp(phase, 0, 1);
  const [hx, hy, hz] = resolveEffectiveHitPos(shot, playerTracks);
  const dirY = hy <= 0 ? 1 : -1;

  const incomingStart: Vec3 = [
    clamp(hx * 0.45, -4.5, 4.5),
    hy + dirY * 6.5,
    Math.max(1.1, hz + 0.7),
  ];

  const hasValidTraj =
    shot.trajectory_3d.length >= 2 &&
    shot.trajectory_3d.every((pt) => Math.abs(pt.y_m) <= 15.5);

  const sampleShot = (u01: number): Vec3 => {
    const u = clamp(u01, 0, 1);
    if (hasValidTraj) {
      const traj = shot.trajectory_3d;
      const fIdx = u * (traj.length - 1);
      const i0 = Math.min(traj.length - 1, Math.floor(fIdx));
      const i1 = Math.min(traj.length - 1, i0 + 1);
      const a = fIdx - i0;
      return [
        traj[i0].x_m + a * (traj[i1].x_m - traj[i0].x_m),
        traj[i0].y_m + a * (traj[i1].y_m - traj[i0].y_m),
        Math.max(0.04, traj[i0].z_m + a * (traj[i1].z_m - traj[i0].z_m)),
      ];
    }
    const bx = shot.bounce_pos_m ? shot.bounce_pos_m[0] : clamp(-hx * 0.6, -3.5, 3.5);
    const by =
      shot.bounce_pos_m && shot.bounce_pos_m[1] * dirY > 0.2
        ? shot.bounce_pos_m[1]
        : dirY * 8.5;
    const x = hx + (bx - hx) * u;
    const y = hy + (by - hy) * u;
    const arcZ =
      hz * (1 - u) + Math.max(1.3, shot.peak_height_m) * 4 * u * (1 - u) * 0.45;
    return [x, y, Math.max(0.04, arcZ)];
  };

  const evalAt = (ph: number): Vec3 => {
    if (ph < IMPACT_PHASE) {
      const u = clamp(ph / IMPACT_PHASE, 0, 1);
      const pos = lerpVec(incomingStart, sweetspotPos, u);
      const arch = 0.55 * Math.sin(u * Math.PI);
      return [pos[0], pos[1], Math.max(0.08, pos[2] + arch)];
    }
    const u = (ph - IMPACT_PHASE) / (1 - IMPACT_PHASE);
    const outPt = sampleShot(u);
    if (u < 0.12) {
      return lerpVec(sweetspotPos, outPt, smoothstep(u / 0.12));
    }
    return outPt;
  };

  const pos = evalAt(p);
  const trail: Vec3[] = [];
  const nTrail = 18;
  for (let k = nTrail; k >= 0; k--) {
    const tp = Math.max(0, p - k * 0.013);
    trail.push(evalAt(tp));
  }
  return { pos, trail };
}
