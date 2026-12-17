import type {
  BallPoint,
  CourtCalibration,
  CourtCorners,
  CourtPoint2D,
  PlayerTrackFrame,
  RallySegment,
  ShotEvent,
  ShotType,
  SpinType,
} from "./types";

export const ITF_COURT = {
  HALF_LENGTH_M: 11.885,
  HALF_DOUBLES_W_M: 5.485,
  HALF_SINGLES_W_M: 4.115,
  SERVICE_DIST_M: 6.4,
  NET_CENTER_M: 0.914,
  NET_POST_M: 1.07,
  NET_POST_X_M: 6.399,
};

export const SHOT_COLORS: Record<ShotType, string> = {
  serve: "#f59e0b",
  forehand: "#38bdf8",
  backhand: "#a78bfa",
  volley: "#fb7185",
  overhead: "#fb923c",
  slice: "#34d399",
  unknown: "#94a3b8",
};

export const SHOT_LABELS: Record<ShotType, string> = {
  serve: "SERVE",
  forehand: "FOREHAND",
  backhand: "BACKHAND",
  volley: "VOLLEY",
  overhead: "OVERHEAD",
  slice: "SLICE",
  unknown: "UNKNOWN",
};

/** User-facing HUD spin badges (maps wire value "slice" -> "BACKSPIN"). */
export const SPIN_LABELS: Record<SpinType, string> = {
  topspin: "TOPSPIN",
  flat: "FLAT",
  slice: "BACKSPIN",
  kick: "KICK",
  unknown: "UNKNOWN",
};

/** User-facing select dropdown labels (preserves wire value "slice"). */
export const SPIN_SELECT_LABELS: Record<SpinType, string> = {
  topspin: "Topspin",
  flat: "Flat",
  slice: "Backspin (Slice)",
  kick: "Kick",
  unknown: "Unknown",
};

export function formatSpinLabel(spin?: SpinType | null): string {
  if (!spin) return "UNKNOWN";
  return SPIN_LABELS[spin] || spin.toUpperCase();
}

/** 32-degree kink threshold in radians for racket hits & court bounces. */
export const CENTRIPETAL_KINK_RAD = (32 * Math.PI) / 180;

/**
 * Solve a 2D projective homography matrix H (3x3) mapping srcPts -> dstPts
 * from 4 point correspondences via Gaussian elimination with partial pivoting.
 */
export function computeHomography4Pt(
  srcPts: [CourtPoint2D, CourtPoint2D, CourtPoint2D, CourtPoint2D],
  dstPts: [CourtPoint2D, CourtPoint2D, CourtPoint2D, CourtPoint2D]
): number[][] | null {
  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const { x, y } = srcPts[i];
    const { x: u, y: v } = dstPts[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  // Solve 8x8 A * h = b
  const n = 8;
  const M = A.map((row, idx) => [...row, b[idx]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) {
        pivot = r;
      }
    }
    if (Math.abs(M[pivot][col]) < 1e-10) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const div = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const h = M.map((row) => row[n]);
  return [
    [h[0], h[1], h[2]],
    [h[3], h[4], h[5]],
    [h[6], h[7], 1],
  ];
}

/**
 * Derive all 4 outer doubles baseline corners (including off-screen cropped corners)
 * from 4 visible inner court anchors: Far-Left doubles, Far-Right doubles,
 * Near Service-Right, and Near Service-Left.
 */
export function computeOuterCornersFromVisibleAnchors(
  farLeft: CourtPoint2D,
  farRight: CourtPoint2D,
  svcNearRight: CourtPoint2D,
  svcNearLeft: CourtPoint2D
): CourtCorners | null {
  const srcWorld: [CourtPoint2D, CourtPoint2D, CourtPoint2D, CourtPoint2D] = [
    { x: -ITF_COURT.HALF_DOUBLES_W_M, y: ITF_COURT.HALF_LENGTH_M },
    { x: ITF_COURT.HALF_DOUBLES_W_M, y: ITF_COURT.HALF_LENGTH_M },
    { x: ITF_COURT.HALF_SINGLES_W_M, y: -ITF_COURT.SERVICE_DIST_M },
    { x: -ITF_COURT.HALF_SINGLES_W_M, y: -ITF_COURT.SERVICE_DIST_M },
  ];
  const dstImg: [CourtPoint2D, CourtPoint2D, CourtPoint2D, CourtPoint2D] = [
    farLeft,
    farRight,
    svcNearRight,
    svcNearLeft,
  ];
  const H = computeHomography4Pt(srcWorld, dstImg);
  if (!H) return null;
  const nr = groundToImageH(ITF_COURT.HALF_DOUBLES_W_M, -ITF_COURT.HALF_LENGTH_M, H);
  const nl = groundToImageH(-ITF_COURT.HALF_DOUBLES_W_M, -ITF_COURT.HALF_LENGTH_M, H);
  if (
    !Number.isFinite(nr[0]) ||
    !Number.isFinite(nr[1]) ||
    !Number.isFinite(nl[0]) ||
    !Number.isFinite(nl[1])
  ) {
    return null;
  }
  return {
    far_left: farLeft,
    far_right: farRight,
    near_right: { x: nr[0], y: nr[1] },
    near_left: { x: nl[0], y: nl[1] },
    service_near_right: svcNearRight,
    service_near_left: svcNearLeft,
  };
}

/**
 * Project a 3D court point (X, Y, Z) onto 2D image coordinates (u, v)
 * using calibrated pinhole intrinsics K and Rodrigues rotation rvec/tvec.
 */
export function project3DToImage(
  pt: [number, number, number],
  cal: CourtCalibration
): [number, number] | null {
  const [rx, ry, rz] = cal.rvec;
  const theta = Math.hypot(rx, ry, rz);
  let R: number[][];
  if (theta < 1e-9) {
    R = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
  } else {
    const kx = rx / theta;
    const ky = ry / theta;
    const kz = rz / theta;
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    const v = 1 - c;
    R = [
      [kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s],
      [ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s],
      [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
    ];
  }

  const [tx, ty, tz] = cal.tvec;
  const [X, Y, Z] = pt;
  const xc = R[0][0] * X + R[0][1] * Y + R[0][2] * Z + tx;
  const yc = R[1][0] * X + R[1][1] * Y + R[1][2] * Z + ty;
  const zc = R[2][0] * X + R[2][1] * Y + R[2][2] * Z + tz;
  if (zc <= 0.05) return null;

  const { fx, fy, cx, cy } = cal.camera_intrinsics;
  return [fx * (xc / zc) + cx, fy * (yc / zc) + cy];
}

export const COURT_WIREFRAME_3D: Array<[[number, number, number], [number, number, number]]> = [
  [[-ITF_COURT.HALF_DOUBLES_W_M, -ITF_COURT.HALF_LENGTH_M, 0], [-ITF_COURT.HALF_DOUBLES_W_M, ITF_COURT.HALF_LENGTH_M, 0]],
  [[ITF_COURT.HALF_DOUBLES_W_M, -ITF_COURT.HALF_LENGTH_M, 0], [ITF_COURT.HALF_DOUBLES_W_M, ITF_COURT.HALF_LENGTH_M, 0]],
  [[-ITF_COURT.HALF_DOUBLES_W_M, -ITF_COURT.HALF_LENGTH_M, 0], [ITF_COURT.HALF_DOUBLES_W_M, -ITF_COURT.HALF_LENGTH_M, 0]],
  [[-ITF_COURT.HALF_DOUBLES_W_M, ITF_COURT.HALF_LENGTH_M, 0], [ITF_COURT.HALF_DOUBLES_W_M, ITF_COURT.HALF_LENGTH_M, 0]],
  [[-ITF_COURT.HALF_SINGLES_W_M, -ITF_COURT.HALF_LENGTH_M, 0], [-ITF_COURT.HALF_SINGLES_W_M, ITF_COURT.HALF_LENGTH_M, 0]],
  [[ITF_COURT.HALF_SINGLES_W_M, -ITF_COURT.HALF_LENGTH_M, 0], [ITF_COURT.HALF_SINGLES_W_M, ITF_COURT.HALF_LENGTH_M, 0]],
  [[-ITF_COURT.HALF_SINGLES_W_M, -ITF_COURT.SERVICE_DIST_M, 0], [ITF_COURT.HALF_SINGLES_W_M, -ITF_COURT.SERVICE_DIST_M, 0]],
  [[-ITF_COURT.HALF_SINGLES_W_M, ITF_COURT.SERVICE_DIST_M, 0], [ITF_COURT.HALF_SINGLES_W_M, ITF_COURT.SERVICE_DIST_M, 0]],
  [[0, -ITF_COURT.SERVICE_DIST_M, 0], [0, ITF_COURT.SERVICE_DIST_M, 0]],
  [[-ITF_COURT.NET_POST_X_M, 0, 0], [ITF_COURT.NET_POST_X_M, 0, 0]],
  [[-ITF_COURT.NET_POST_X_M, 0, ITF_COURT.NET_POST_M], [0, 0, ITF_COURT.NET_CENTER_M]],
  [[0, 0, ITF_COURT.NET_CENTER_M], [ITF_COURT.NET_POST_X_M, 0, ITF_COURT.NET_POST_M]],
];

/** Project a ground point (X, Y) using 3x3 H_court_to_img */
export function groundToImageH(
  x: number,
  y: number,
  H: number[][]
): [number, number] {
  const px = H[0][0] * x + H[0][1] * y + H[0][2];
  const py = H[1][0] * x + H[1][1] * y + H[1][2];
  const pw = H[2][0] * x + H[2][1] * y + H[2][2] || 1e-9;
  return [px / pw, py / pw];
}

/** Find active shot at fractional frame or timestamp. */
export function findActiveShotAtTime(
  shots: ShotEvent[],
  currentTimeS: number
): ShotEvent | null {
  for (let i = shots.length - 1; i >= 0; i--) {
    const s = shots[i];
    if (currentTimeS >= s.hit_time_s - 0.02 && currentTimeS <= s.end_time_s + 0.02) {
      return s;
    }
  }
  const past = shots.filter((s) => s.hit_time_s <= currentTimeS);
  if (past.length > 0) {
    const last = past[past.length - 1];
    if (currentTimeS - last.end_time_s <= 1.5) return last;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Zero-Overshoot Centripetal Catmull-Rom (alpha = 0.5) & Sub-Frame Engine
// ---------------------------------------------------------------------------

function turnAngle2D(
  dx1: number,
  dy1: number,
  dx2: number,
  dy2: number,
  minLen = 1e-4
): number {
  const s1 = Math.hypot(dx1, dy1);
  const s2 = Math.hypot(dx2, dy2);
  if (s1 <= minLen || s2 <= minLen) return 0;
  const cosA = Math.max(-1, Math.min(1, (dx1 * dx2 + dy1 * dy2) / (s1 * s2)));
  return Math.acos(cosA);
}

/**
 * Compute Hermite endpoint tangents [m1x, m1y, m2x, m2y] for segment P1 -> P2
 * under Centripetal Catmull-Rom (alpha = 0.5, Yuksel-Schaefer-Keyser cusp/loop-free).
 * Passing p0 = null or p3 = null clamps that endpoint at a physical kink (hit/bounce).
 */
function computeCentripetalTangents2D(
  p0: [number, number] | null,
  p1: [number, number],
  p2: [number, number],
  p3: [number, number] | null,
  monotoneX = false,
  monotoneY = false
): [number, number, number, number] {
  const dx12 = p2[0] - p1[0];
  const dy12 = p2[1] - p1[1];
  const dist12 = Math.hypot(dx12, dy12);
  if (dist12 < 1e-6) return [0, 0, 0, 0];
  const d12 = Math.sqrt(dist12); // alpha = 0.5

  let m1x = dx12;
  let m1y = dy12;
  if (p0) {
    const dx01 = p1[0] - p0[0];
    const dy01 = p1[1] - p0[1];
    const dist01 = Math.hypot(dx01, dy01);
    if (dist01 >= 1e-6) {
      const d01 = Math.sqrt(dist01);
      const denom = d01 + d12;
      const w01 = (d12 * d12) / (d01 * denom);
      const w12 = d01 / denom;
      m1x = w01 * dx01 + w12 * dx12;
      m1y = w01 * dy01 + w12 * dy12;
    }
  }

  let m2x = dx12;
  let m2y = dy12;
  if (p3) {
    const dx23 = p3[0] - p2[0];
    const dy23 = p3[1] - p2[1];
    const dist23 = Math.hypot(dx23, dy23);
    if (dist23 >= 1e-6) {
      const d23 = Math.sqrt(dist23);
      const denom = d12 + d23;
      const w12 = d23 / denom;
      const w23 = (d12 * d12) / (d23 * denom);
      m2x = w12 * dx12 + w23 * dx23;
      m2y = w12 * dy12 + w23 * dy23;
    }
  }

  if (monotoneX) {
    if (Math.abs(dx12) < 1e-6) {
      m1x = 0;
      m2x = 0;
    } else {
      if (m1x * dx12 < 0) m1x = 0;
      if (m2x * dx12 < 0) m2x = 0;
      const maxSlope = 3 * Math.abs(dx12);
      if (Math.abs(m1x) > maxSlope) m1x = Math.sign(m1x) * maxSlope;
      if (Math.abs(m2x) > maxSlope) m2x = Math.sign(m2x) * maxSlope;
    }
  }

  if (monotoneY) {
    if (Math.abs(dy12) < 1e-6) {
      m1y = 0;
      m2y = 0;
    } else {
      if (m1y * dy12 < 0) m1y = 0;
      if (m2y * dy12 < 0) m2y = 0;
      const maxSlope = 3 * Math.abs(dy12);
      if (Math.abs(m1y) > maxSlope) m1y = Math.sign(m1y) * maxSlope;
      if (Math.abs(m2y) > maxSlope) m2y = Math.sign(m2y) * maxSlope;
    }
  }

  return [m1x, m1y, m2x, m2y];
}

function evalHermite2D(
  p1: [number, number],
  p2: [number, number],
  m1x: number,
  m1y: number,
  m2x: number,
  m2y: number,
  t: number,
  minY?: number
): [number, number] {
  const s = Math.max(0, Math.min(1, t));
  const s2 = s * s;
  const s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = s3 - 2 * s2 + s;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = s3 - s2;
  const x = h00 * p1[0] + h10 * m1x + h01 * p2[0] + h11 * m2x;
  let y = h00 * p1[1] + h10 * m1y + h01 * p2[1] + h11 * m2y;
  if (minY !== undefined && y < minY) y = minY;
  return [x, y];
}

function buildShotKinkFrameSet(shots?: ShotEvent[]): Set<number> | null {
  if (!shots || shots.length === 0) return null;
  const set = new Set<number>();
  for (let i = 0; i < shots.length; i++) {
    const s = shots[i];
    set.add(s.hit_frame);
    if (s.bounce_frame != null) set.add(s.bounce_frame);
  }
  return set;
}

function resolveRallyBoundsAtTime(
  currentTimeS: number,
  rallies?: RallySegment[],
  shots?: ShotEvent[]
): { allowed: boolean; minTimeS: number; maxTimeS: number } {
  if (!rallies || rallies.length === 0) {
    return { allowed: true, minTimeS: -1e9, maxTimeS: 1e9 };
  }
  for (let i = 0; i < rallies.length; i++) {
    const r = rallies[i];
    if (currentTimeS >= r.start_time_s - 0.10 && currentTimeS <= r.end_time_s + 0.28) {
      return {
        allowed: true,
        minTimeS: r.start_time_s - 0.06,
        maxTimeS: r.end_time_s + 0.28,
      };
    }
  }
  if (shots && shots.length > 0) {
    for (let i = 0; i < shots.length; i++) {
      const s = shots[i];
      if (currentTimeS >= s.hit_time_s - 0.08 && currentTimeS <= s.end_time_s + 0.20) {
        return {
          allowed: true,
          minTimeS: s.hit_time_s - 0.08,
          maxTimeS: s.end_time_s + 0.20,
        };
      }
    }
  }
  return { allowed: false, minTimeS: 0, maxTimeS: 0 };
}

function isBallKnotKink(
  p0: BallPoint,
  p1: BallPoint,
  p2: BallPoint,
  mode: "uv" | "top_xy" | "side_yz",
  kinkFrames: Set<number> | null
): boolean {
  if (kinkFrames?.has(p1.frame_idx)) return true;

  // Ground bounce V-minimum in 3D height
  if (p1.z_m <= 0.10 && p0.z_m > p1.z_m + 0.015 && p2.z_m > p1.z_m + 0.015) {
    return true;
  }

  // Y-direction reversal across racket contact
  const dy1 = p1.y_m - p0.y_m;
  const dy2 = p2.y_m - p1.y_m;
  if (dy1 * dy2 < -1e-4 && (Math.abs(dy1) > 0.04 || Math.abs(dy2) > 0.04)) {
    return true;
  }

  if (mode === "uv") {
    const angUV = turnAngle2D(p1.u - p0.u, p1.v - p0.v, p2.u - p1.u, p2.v - p1.v, 1.2);
    return angUV > CENTRIPETAL_KINK_RAD;
  }

  if (mode === "top_xy") {
    const angXY = turnAngle2D(p1.x_m - p0.x_m, dy1, p2.x_m - p1.x_m, dy2, 0.06);
    return angXY > CENTRIPETAL_KINK_RAD;
  }

  // mode === "side_yz": scale z by 3x to match Side View visual aspect ratio for bounce/hit turns
  const angYZ = turnAngle2D(
    dy1,
    (p1.z_m - p0.z_m) * 3.0,
    dy2,
    (p2.z_m - p1.z_m) * 3.0,
    0.06
  );
  return angYZ > CENTRIPETAL_KINK_RAD;
}

function extractPoint2D(p: BallPoint, mode: "uv" | "top_xy" | "side_yz"): [number, number] {
  if (mode === "uv") return [p.u, p.v];
  if (mode === "top_xy") return [p.x_m, p.y_m];
  return [p.y_m, Math.max(0, p.z_m)];
}

function hasStepDiscontinuity(
  a: BallPoint,
  b: BallPoint,
  maxGapS: number,
  maxJump2dPx?: number
): boolean {
  const dt = b.timestamp_s - a.timestamp_s;
  if (dt <= 0 || dt > maxGapS + 1e-6) return true;
  if (maxJump2dPx !== undefined && Math.hypot(b.u - a.u, b.v - a.v) > maxJump2dPx) {
    return true;
  }
  if (Math.hypot(b.x_m - a.x_m, b.y_m - a.y_m) > 7.8) {
    return true;
  }
  return false;
}

/** Find index of first BallPoint with timestamp_s > t (upper bound in [0..ballTrack.length]). */
function upperBoundBallTime(ballTrack: BallPoint[], t: number): number {
  let lo = 0;
  let hi = ballTrack.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ballTrack[mid].timestamp_s <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * True 60fps sub-frame BallPoint interpolator at arbitrary `currentTimeS`:
 * Smoothly interpolates (u, v) and (x_m, y_m, z_m) between bracketing `p_prev (timestamp_s <= currentTimeS)`
 * and `p_next (timestamp_s > currentTimeS)` when `(p_next.timestamp_s - p_prev.timestamp_s) <= maxGapS`
 * using kink-clamped (> 32 deg) Centripetal Catmull-Rom (alpha = 0.5) Hermite tangents so the ball
 * follows gravity curvature smoothly between 25fps video frames with zero overshoot.
 */
export function interpolateBallAtTime(
  ballTrack: BallPoint[],
  currentTimeS: number,
  maxGapS = 0.20,
  shots?: ShotEvent[],
  rallies?: RallySegment[],
  maxJump2dPx?: number
): BallPoint | null {
  const n = ballTrack.length;
  if (n === 0) return null;

  const rallyBounds = resolveRallyBoundsAtTime(currentTimeS, rallies, shots);
  if (!rallyBounds.allowed) return null;
  const { minTimeS, maxTimeS } = rallyBounds;

  const iNext = upperBoundBallTime(ballTrack, currentTimeS);
  const iPrev = iNext - 1;

  if (iPrev < 0) {
    const first = ballTrack[0];
    if (
      first.timestamp_s >= minTimeS &&
      first.timestamp_s <= maxTimeS &&
      first.timestamp_s - currentTimeS <= 0.025
    ) {
      return first;
    }
    return null;
  }

  const pPrev = ballTrack[iPrev];
  if (pPrev.timestamp_s < minTimeS || pPrev.timestamp_s > maxTimeS) {
    return null;
  }

  if (currentTimeS - pPrev.timestamp_s <= 1e-5) {
    return pPrev;
  }

  if (iNext < n) {
    const pNext = ballTrack[iNext];
    if (
      pNext.timestamp_s >= minTimeS &&
      pNext.timestamp_s <= maxTimeS &&
      !hasStepDiscontinuity(pPrev, pNext, maxGapS, maxJump2dPx)
    ) {
      const dt = pNext.timestamp_s - pPrev.timestamp_s;
      const a = Math.max(0, Math.min(1, (currentTimeS - pPrev.timestamp_s) / dt));
      const kinkFrames = buildShotKinkFrameSet(shots);

      const candP0 =
        iPrev - 1 >= 0 &&
        ballTrack[iPrev - 1].timestamp_s >= minTimeS &&
        !hasStepDiscontinuity(ballTrack[iPrev - 1], pPrev, maxGapS, maxJump2dPx)
          ? ballTrack[iPrev - 1]
          : null;
      const candP3 =
        iNext + 1 < n &&
        ballTrack[iNext + 1].timestamp_s <= maxTimeS &&
        !hasStepDiscontinuity(pNext, ballTrack[iNext + 1], maxGapS, maxJump2dPx)
          ? ballTrack[iNext + 1]
          : null;

      // 1) 2D Image (u, v) Centripetal Catmull-Rom Hermite
      const uv0 =
        candP0 && !isBallKnotKink(candP0, pPrev, pNext, "uv", kinkFrames)
          ? extractPoint2D(candP0, "uv")
          : null;
      const uv1 = extractPoint2D(pPrev, "uv");
      const uv2 = extractPoint2D(pNext, "uv");
      const uv3 =
        candP3 && !isBallKnotKink(pPrev, pNext, candP3, "uv", kinkFrames)
          ? extractPoint2D(candP3, "uv")
          : null;
      const [mu1, mv1, mu2, mv2] = computeCentripetalTangents2D(uv0, uv1, uv2, uv3, false);
      const [u, v] = evalHermite2D(uv1, uv2, mu1, mv1, mu2, mv2, a);

      // 2) 3D Top-View (x_m, y_m) Centripetal Catmull-Rom Hermite
      const xy0 =
        candP0 && !isBallKnotKink(candP0, pPrev, pNext, "top_xy", kinkFrames)
          ? extractPoint2D(candP0, "top_xy")
          : null;
      const xy1 = extractPoint2D(pPrev, "top_xy");
      const xy2 = extractPoint2D(pNext, "top_xy");
      const xy3 =
        candP3 && !isBallKnotKink(pPrev, pNext, candP3, "top_xy", kinkFrames)
          ? extractPoint2D(candP3, "top_xy")
          : null;
      const [mx1, my1, mx2, my2] = computeCentripetalTangents2D(xy0, xy1, xy2, xy3, false, true);
      const [x_m, y_top] = evalHermite2D(xy1, xy2, mx1, my1, mx2, my2, a);

      // 3) 3D Side-View (y_m, z_m) Centripetal Catmull-Rom Hermite (monotone Y, Z >= 0)
      const yz0 =
        candP0 && !isBallKnotKink(candP0, pPrev, pNext, "side_yz", kinkFrames)
          ? extractPoint2D(candP0, "side_yz")
          : null;
      const yz1 = extractPoint2D(pPrev, "side_yz");
      const yz2 = extractPoint2D(pNext, "side_yz");
      const yz3 =
        candP3 && !isBallKnotKink(pPrev, pNext, candP3, "side_yz", kinkFrames)
          ? extractPoint2D(candP3, "side_yz")
          : null;
      const [msy1, msz1, msy2, msz2] = computeCentripetalTangents2D(yz0, yz1, yz2, yz3, true);
      const [y_side, z_m] = evalHermite2D(yz1, yz2, msy1, msz1, msy2, msz2, a, 0);
      void y_top;

      return {
        frame_idx: Math.round(pPrev.frame_idx + a * (pNext.frame_idx - pPrev.frame_idx)),
        timestamp_s: currentTimeS,
        u,
        v,
        x_m,
        y_m: y_side,
        z_m,
        speed_kmh: pPrev.speed_kmh + a * (pNext.speed_kmh - pPrev.speed_kmh),
        confidence: Math.min(pPrev.confidence, pNext.confidence),
        is_interpolated: pPrev.is_interpolated || pNext.is_interpolated,
        is_manual_pin: false,
      };
    }
  }

  // Right at the trailing frame before a gap/cut (hold briefly for <= 1 frame, never bridge gaps!)
  if (currentTimeS - pPrev.timestamp_s <= Math.min(0.042, maxGapS)) {
    return pPrev;
  }
  return null;
}

export interface SubframeSplineOptions {
  windowS?: number;
  maxGapS?: number;
  mode?: "uv" | "top_xy" | "side_yz";
  maxJump2dPx?: number;
  shots?: ShotEvent[];
  rallies?: RallySegment[];
  stepsPerSegment?: number;
}

/**
 * Evaluate a zero-overshoot Centripetal Catmull-Rom (alpha = 0.5) spline across recent
 * `ball_track` knots in `[currentTimeS - windowS, currentTimeS]`, breaking cleanly across
 * rally boundaries and gaps `> maxGapS`, clamping kinks (> 32 deg / hits / bounces), and
 * terminating at the exact 60fps sub-frame `interpolateBallAtTime(currentTimeS)` tip!
 */
export function sampleSubframeBallSpline(
  ballTrack: BallPoint[],
  currentTimeS: number,
  options: SubframeSplineOptions = {}
): Array<[number, number]> {
  const {
    windowS = 0.24,
    maxGapS = 0.20,
    mode = "uv",
    maxJump2dPx,
    shots,
    rallies,
    stepsPerSegment = 6,
  } = options;

  const n = ballTrack.length;
  if (n < 2) return [];

  const rallyBounds = resolveRallyBoundsAtTime(currentTimeS, rallies, shots);
  if (!rallyBounds.allowed) return [];
  const { minTimeS, maxTimeS } = rallyBounds;

  const iNext = upperBoundBallTime(ballTrack, currentTimeS);
  const iPrev = iNext - 1;
  if (iPrev < 0) return [];

  const pPrev = ballTrack[iPrev];
  if (pPrev.timestamp_s < minTimeS || pPrev.timestamp_s > maxTimeS) return [];

  const hasValidNext =
    iNext < n &&
    ballTrack[iNext].timestamp_s >= minTimeS &&
    ballTrack[iNext].timestamp_s <= maxTimeS &&
    !hasStepDiscontinuity(pPrev, ballTrack[iNext], maxGapS, maxJump2dPx);

  if (!hasValidNext && currentTimeS - pPrev.timestamp_s > Math.min(0.045, maxGapS)) {
    return [];
  }

  const activeEndIdx = hasValidNext ? iNext : iPrev;
  const effEndTimeS = hasValidNext ? currentTimeS : pPrev.timestamp_s;
  const tTail = Math.max(minTimeS, currentTimeS - windowS);
  if (effEndTimeS <= tTail + 1e-5) return [];

  // Walk backward from iPrev within the same contiguous rally chain (+2 lookback knots for C1 tail tangent)
  let startIdx = iPrev;
  let knotsBeforeTail = pPrev.timestamp_s <= tTail ? 1 : 0;
  while (startIdx > 0) {
    const prevCand = ballTrack[startIdx - 1];
    if (prevCand.timestamp_s < minTimeS) break;
    if (hasStepDiscontinuity(prevCand, ballTrack[startIdx], maxGapS, maxJump2dPx)) break;
    startIdx--;
    if (prevCand.timestamp_s <= tTail) {
      knotsBeforeTail++;
      if (knotsBeforeTail >= 2) break;
    }
  }

  // Include 1 lookahead knot after activeEndIdx (if in same contiguous chain) so tangent at pNext matches interpolateBallAtTime!
  let endIdx = activeEndIdx;
  if (
    hasValidNext &&
    activeEndIdx + 1 < n &&
    ballTrack[activeEndIdx + 1].timestamp_s <= maxTimeS &&
    !hasStepDiscontinuity(ballTrack[activeEndIdx], ballTrack[activeEndIdx + 1], maxGapS, maxJump2dPx)
  ) {
    endIdx = activeEndIdx + 1;
  }

  if (activeEndIdx <= startIdx) return [];

  const chain = ballTrack.slice(startIdx, endIdx + 1);
  const localActiveEnd = activeEndIdx - startIdx;
  const kinkFrames = buildShotKinkFrameSet(shots);
  const monotoneX = mode === "side_yz";
  const monotoneY = mode === "top_xy";
  const minY = mode === "side_yz" ? 0 : undefined;

  const out: Array<[number, number]> = [];
  for (let j = 0; j < localActiveEnd; j++) {
    const b1 = chain[j];
    const b2 = chain[j + 1];
    const tA = b1.timestamp_s;
    const tB = b2.timestamp_s;
    const dtSeg = tB - tA;
    if (dtSeg <= 1e-6) continue;
    if (tB <= tTail + 1e-6 || tA >= effEndTimeS - 1e-6) continue;

    const u0 = tA < tTail ? Math.max(0, Math.min(1, (tTail - tA) / dtSeg)) : 0;
    const u1 = tB > effEndTimeS ? Math.max(0, Math.min(1, (effEndTimeS - tA) / dtSeg)) : 1;
    if (u1 <= u0 + 1e-5) continue;

    const p0 =
      j - 1 >= 0 && !isBallKnotKink(chain[j - 1], b1, b2, mode, kinkFrames)
        ? extractPoint2D(chain[j - 1], mode)
        : null;
    const p1 = extractPoint2D(b1, mode);
    const p2 = extractPoint2D(b2, mode);
    const p3 =
      j + 2 < chain.length && !isBallKnotKink(b1, b2, chain[j + 2], mode, kinkFrames)
        ? extractPoint2D(chain[j + 2], mode)
        : null;

    const [m1x, m1y, m2x, m2y] = computeCentripetalTangents2D(
      p0,
      p1,
      p2,
      p3,
      monotoneX,
      monotoneY
    );
    const subSteps = Math.max(1, Math.ceil((u1 - u0) * stepsPerSegment));

    if (out.length === 0) {
      out.push(evalHermite2D(p1, p2, m1x, m1y, m2x, m2y, u0, minY));
    }
    for (let s = 1; s <= subSteps; s++) {
      const u = u0 + ((u1 - u0) * s) / subSteps;
      out.push(evalHermite2D(p1, p2, m1x, m1y, m2x, m2y, u, minY));
    }
  }

  return out;
}

/**
 * Extract a continuous flowing multi-shot ball ribbon over the last `windowS` seconds,
 * splitting cleanly on rally boundaries and gaps (> `maxGapS`), and attaching the 60fps sub-frame tip.
 */
export function getContinuousBallTrailAtTime(
  ballTrack: BallPoint[],
  currentTimeS: number,
  windowS = 1.45,
  maxGapS = 0.40,
  rallies?: RallySegment[],
  shots?: ShotEvent[]
): BallPoint[] {
  if (!ballTrack.length) return [];
  const rallyBounds = resolveRallyBoundsAtTime(currentTimeS, rallies, shots);
  if (!rallyBounds.allowed) return [];
  const { minTimeS, maxTimeS } = rallyBounds;
  const startT = Math.max(minTimeS, currentTimeS - windowS);

  const raw = ballTrack.filter(
    (b) =>
      b.timestamp_s >= startT &&
      b.timestamp_s <= Math.min(maxTimeS, currentTimeS)
  );
  const chains: BallPoint[][] = [];
  for (const b of raw) {
    if (chains.length === 0) {
      chains.push([b]);
    } else {
      const chain = chains[chains.length - 1];
      const prev = chain[chain.length - 1];
      if (hasStepDiscontinuity(prev, b, maxGapS)) {
        chains.push([b]);
      } else {
        chain.push(b);
      }
    }
  }

  const active = chains.length > 0 ? [...chains[chains.length - 1]] : [];
  const tip = interpolateBallAtTime(ballTrack, currentTimeS, maxGapS, shots, rallies);
  if (tip && active.length > 0) {
    const tail = active[active.length - 1];
    if (tip.timestamp_s > tail.timestamp_s + 0.0005 && tip.timestamp_s - tail.timestamp_s <= maxGapS) {
      active.push(tip);
    }
  } else if (tip && active.length === 0) {
    active.push(tip);
  } else if (!tip && active.length > 0) {
    const tail = active[active.length - 1];
    if (currentTimeS - tail.timestamp_s > Math.min(0.06, maxGapS)) {
      return [];
    }
  }
  return active;
}

/**
 * Smooth 60fps interpolated player positions (foot_x_m, foot_y_m, bbox) at arbitrary timestamp_s.
 */
export function interpolatePlayersAtTime(
  tracks: PlayerTrackFrame[],
  currentTimeS: number
): { near: PlayerTrackFrame | null; far: PlayerTrackFrame | null } {
  const interpSide = (side: "near" | "far"): PlayerTrackFrame | null => {
    let prev: PlayerTrackFrame | null = null;
    let next: PlayerTrackFrame | null = null;
    for (let i = 0; i < tracks.length; i++) {
      const t = tracks[i];
      if (t.side !== side) continue;
      if (t.timestamp_s <= currentTimeS) {
        prev = t;
      } else {
        next = t;
        break;
      }
    }
    if (prev && next) {
      const dt = next.timestamp_s - prev.timestamp_s;
      if (dt > 0 && dt <= 1.2) {
        const a = Math.max(0, Math.min(1, (currentTimeS - prev.timestamp_s) / dt));
        return {
          frame_idx: Math.round(prev.frame_idx + a * (next.frame_idx - prev.frame_idx)),
          timestamp_s: currentTimeS,
          side,
          bbox: [
            prev.bbox[0] + a * (next.bbox[0] - prev.bbox[0]),
            prev.bbox[1] + a * (next.bbox[1] - prev.bbox[1]),
            prev.bbox[2] + a * (next.bbox[2] - prev.bbox[2]),
            prev.bbox[3] + a * (next.bbox[3] - prev.bbox[3]),
          ],
          foot_x_m: prev.foot_x_m + a * (next.foot_x_m - prev.foot_x_m),
          foot_y_m: prev.foot_y_m + a * (next.foot_y_m - prev.foot_y_m),
          pose_keypoints: a < 0.5 ? prev.pose_keypoints : next.pose_keypoints,
        };
      }
      if (currentTimeS - prev.timestamp_s <= 0.45) return prev;
      if (next.timestamp_s - currentTimeS <= 0.45) return next;
      return null;
    }
    if (prev && currentTimeS - prev.timestamp_s <= 0.45) return prev;
    if (next && next.timestamp_s - currentTimeS <= 0.45) return next;
    return null;
  };
  return { near: interpSide("near"), far: interpSide("far") };
}

/** Smooth recent foot movement path for Top View player wake trail. */
export function getPlayerTrailAtTime(
  tracks: PlayerTrackFrame[],
  side: "near" | "far",
  currentTimeS: number,
  windowS = 0.65
): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < tracks.length; i++) {
    const t = tracks[i];
    if (t.side !== side) continue;
    if (t.timestamp_s >= currentTimeS - windowS && t.timestamp_s <= currentTimeS) {
      pts.push([t.foot_x_m, t.foot_y_m]);
    }
  }
  const cur = interpolatePlayersAtTime(tracks, currentTimeS)[side];
  if (cur) pts.push([cur.foot_x_m, cur.foot_y_m]);
  return pts;
}

/**
 * Kink-clamped Centripetal Catmull-Rom (alpha = 0.5) 2D spline subdivision:
 * produces zero-overshoot, loop-free curves along parabolic arcs while preserving
 * crisp physical vertices at racket hits and court bounces (> 32 deg turn).
 */
export function subdivideSmoothCurve(
  pts: Array<[number, number]>,
  steps = 5,
  kinkRad = CENTRIPETAL_KINK_RAD,
  explicitKinks?: ReadonlyArray<boolean>
): Array<[number, number]> {
  if (pts.length < 2) return pts;

  // Collapse near-duplicate knots (< 0.15px) while preserving exact tip & kink flags
  const clean: Array<[number, number]> = [pts[0]];
  const kFlags: boolean[] = [Boolean(explicitKinks?.[0])];
  for (let i = 1; i < pts.length; i++) {
    const prev = clean[clean.length - 1];
    const d = Math.hypot(pts[i][0] - prev[0], pts[i][1] - prev[1]);
    if (d < 0.15) {
      if (i === pts.length - 1) {
        clean[clean.length - 1] = pts[i];
      }
      if (explicitKinks?.[i]) {
        kFlags[kFlags.length - 1] = true;
      }
    } else {
      clean.push(pts[i]);
      kFlags.push(Boolean(explicitKinks?.[i]));
    }
  }

  const n = clean.length;
  if (n < 2) return clean;
  if (n === 2) {
    const out: Array<[number, number]> = [];
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      out.push([
        clean[0][0] + t * (clean[1][0] - clean[0][0]),
        clean[0][1] + t * (clean[1][1] - clean[0][1]),
      ]);
    }
    return out;
  }

  const isKink = new Array<boolean>(n).fill(false);
  isKink[0] = true;
  isKink[n - 1] = true;
  for (let i = 1; i < n - 1; i++) {
    if (kFlags[i]) {
      isKink[i] = true;
      continue;
    }
    const ang = turnAngle2D(
      clean[i][0] - clean[i - 1][0],
      clean[i][1] - clean[i - 1][1],
      clean[i + 1][0] - clean[i][0],
      clean[i + 1][1] - clean[i][1],
      0.5
    );
    if (ang > kinkRad) {
      isKink[i] = true;
    }
  }

  const out: Array<[number, number]> = [];
  for (let i = 0; i < n - 1; i++) {
    const p1 = clean[i];
    const p2 = clean[i + 1];
    const p0 = i === 0 || isKink[i] ? null : clean[i - 1];
    const p3 = i + 1 === n - 1 || isKink[i + 1] ? null : clean[i + 2];
    const [m1x, m1y, m2x, m2y] = computeCentripetalTangents2D(p0, p1, p2, p3, false);
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      out.push(evalHermite2D(p1, p2, m1x, m1y, m2x, m2y, t));
    }
  }
  out.push(clean[n - 1]);
  return out;
}

export interface ShotPhysicsBreakdown {
  horizontalDistM: number;
  distance3dM: number;
  flightTimeS: number;
  hitHeightM: number;
  endHeightM: number;
  dragMultiplier: number;
  magnusAccelMS2: number;
  effectiveGravityMS2: number;
  calculatedSpeedKmh: number;
}

/**
 * Compute closed-form 3D ballistic + ITF aerodynamic drag + Magnus spin-coupled
 * launch speed (km/h) directly from calibrated court coordinates (23.77m x 8.23m),
 * sub-frame refined bounce timing, strike/end heights, Newtonian gravity g = 9.81 m/s^2,
 * spin-induced Magnus lift/sink (topspin/kick dip vs backspin/slice float), and
 * spin-dependent ITF quadratic air drag.
 */
export function computeShotPhysicsBreakdown(
  shot: ShotEvent,
  spinOverride?: SpinType
): ShotPhysicsBreakdown {
  const G = 9.81;
  const effSpin: SpinType = spinOverride ?? shot.spin ?? "flat";

  // ITF wind-tunnel spin-coupled drag coefficient k_d (m^-1) & vertical Magnus acceleration (m/s^2):
  // +magnusAccelMS2 = downward topspin Magnus dip; -magnusAccelMS2 = upward backspin Magnus float.
  let kDrag = 0.0186;
  let magnusAccelMS2 = 0.0;
  if (effSpin === "topspin") {
    kDrag = 0.0196;
    magnusAccelMS2 = 1.80;
  } else if (effSpin === "kick") {
    kDrag = 0.0202;
    magnusAccelMS2 = 2.20;
  } else if (effSpin === "slice") {
    kDrag = 0.0192;
    magnusAccelMS2 = -1.75;
  }
  const effectiveGravityMS2 = G + magnusAccelMS2;

  const [x0, y0, z0] = shot.hit_pos_m;
  let x1 = x0;
  let y1 = y0;
  let z1 = 0;
  let dt = 0.5;

  const traj = shot.trajectory_3d;
  if (
    shot.bounce_pos_m &&
    shot.bounce_time_s != null &&
    shot.bounce_time_s > shot.hit_time_s + 0.04
  ) {
    x1 = shot.bounce_pos_m[0];
    y1 = shot.bounce_pos_m[1];
    z1 = 0;
    dt = shot.bounce_time_s - shot.hit_time_s;

    // Sub-frame quadratic V-vertex bounce timing refinement against 25fps quantization
    if (shot.bounce_frame != null && traj.length >= 3) {
      const bIdx = traj.findIndex((p) => p.frame_idx === shot.bounce_frame);
      if (bIdx > 0 && bIdx < traj.length - 1) {
        const pPrev = traj[bIdx - 1];
        const pB = traj[bIdx];
        const pNext = traj[bIdx + 1];
        const dtFrame = 0.5 * (pNext.timestamp_s - pPrev.timestamp_s);
        if (
          dtFrame > 0.01 &&
          dtFrame <= 0.06 &&
          pB.v >= pPrev.v &&
          pB.v >= pNext.v
        ) {
          const denom = pPrev.v - 2 * pB.v + pNext.v;
          if (denom < -0.5) {
            const deltaFrames = Math.max(
              -0.35,
              Math.min(0.35, (0.5 * (pPrev.v - pNext.v)) / denom)
            );
            dt = Math.max(0.05, dt + deltaFrames * dtFrame);
          }
        }
      }
    }
  } else if (traj.length >= 2) {
    const last = traj[traj.length - 1];
    x1 = last.x_m;
    y1 = last.y_m;
    z1 = Math.max(0, last.z_m);
    dt = Math.max(0.05, shot.end_time_s - shot.hit_time_s);
  } else {
    dt = Math.max(0.05, shot.end_time_s - shot.hit_time_s);
  }

  const dx = x1 - x0;
  const dy = y1 - y0;
  const dz = z1 - z0;
  const horizontalDistM = Math.hypot(dx, dy);
  const distance3dM = Math.sqrt(dx * dx + dy * dy + dz * dz);

  const vx = dx / dt;
  const vy = dy / dt;
  const vz0 = (dz + 0.5 * effectiveGravityMS2 * dt * dt) / dt;
  const vLaunchNoDragKmh = 3.6 * Math.sqrt(vx * vx + vy * vy + vz0 * vz0);

  // Parabolic arc-length path S through the air (accounts for vertical arch curvature over chord D)
  const gravSag = effectiveGravityMS2 * dt * dt;
  const arcPathM = Math.sqrt(distance3dM * distance3dM + (gravSag * gravSag) / 24.0);

  let dragMultiplier = 1.0;
  if (arcPathM > 0.5) {
    const kdS = kDrag * Math.min(arcPathM, 26.5);
    dragMultiplier = Math.max(1.02, Math.min(1.34, (Math.exp(kdS) - 1.0) / kdS));
  }

  const calculatedSpeedKmh =
    Math.round(Math.max(25, Math.min(248, vLaunchNoDragKmh * dragMultiplier)) * 10) / 10;

  return {
    horizontalDistM,
    distance3dM,
    flightTimeS: dt,
    hitHeightM: z0,
    endHeightM: z1,
    dragMultiplier,
    magnusAccelMS2,
    effectiveGravityMS2,
    calculatedSpeedKmh,
  };
}

export function findPlayersAtFrame(
  tracks: PlayerTrackFrame[],
  frameIdx: number
): { near: PlayerTrackFrame | null; far: PlayerTrackFrame | null } {
  let near: PlayerTrackFrame | null = null;
  let far: PlayerTrackFrame | null = null;
  let bestNearD = 999;
  let bestFarD = 999;
  for (const t of tracks) {
    const d = Math.abs(t.frame_idx - frameIdx);
    if (d > 6) continue;
    if (t.side === "near" && d < bestNearD) {
      bestNearD = d;
      near = t;
    } else if (t.side === "far" && d < bestFarD) {
      bestFarD = d;
      far = t;
    }
  }
  return { near, far };
}
