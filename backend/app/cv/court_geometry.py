from __future__ import annotations

import math
from typing import Iterable, Optional

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from app.config import (
    HALF_DOUBLES_WIDTH_M,
    HALF_LENGTH_M,
    HALF_SINGLES_WIDTH_M,
    NET_HEIGHT_CENTER_M,
    NET_HEIGHT_POST_M,
    NET_POST_OFFSET_X_M,
    SERVICE_LINE_DIST_M,
)
from app.schemas.models import (
    CameraIntrinsics,
    CourtCalibration,
    CourtCorners,
    CourtPoint2D,
)

# Canonical 3D ITF court coordinates (meters, Z=0 ground, net center at origin)
CANONICAL_CORNERS_3D: dict[str, tuple[float, float, float]] = {
    "far_left": (-HALF_DOUBLES_WIDTH_M, +HALF_LENGTH_M, 0.0),
    "far_right": (+HALF_DOUBLES_WIDTH_M, +HALF_LENGTH_M, 0.0),
    "near_right": (+HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
    "near_left": (-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0),
    "service_far_left": (-HALF_SINGLES_WIDTH_M, +SERVICE_LINE_DIST_M, 0.0),
    "service_far_right": (+HALF_SINGLES_WIDTH_M, +SERVICE_LINE_DIST_M, 0.0),
    "service_near_right": (+HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M, 0.0),
    "service_near_left": (-HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M, 0.0),
}

# Standard court wireframe line segments in 3D (for AR overlay & validation)
COURT_WIREFRAME_SEGMENTS_3D: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
    # Doubles sidelines
    ((-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (-HALF_DOUBLES_WIDTH_M, +HALF_LENGTH_M, 0.0)),
    ((+HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (+HALF_DOUBLES_WIDTH_M, +HALF_LENGTH_M, 0.0)),
    # Baselines
    ((-HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (+HALF_DOUBLES_WIDTH_M, -HALF_LENGTH_M, 0.0)),
    ((-HALF_DOUBLES_WIDTH_M, +HALF_LENGTH_M, 0.0), (+HALF_DOUBLES_WIDTH_M, +HALF_LENGTH_M, 0.0)),
    # Singles sidelines
    ((-HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (-HALF_SINGLES_WIDTH_M, +HALF_LENGTH_M, 0.0)),
    ((+HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M, 0.0), (+HALF_SINGLES_WIDTH_M, +HALF_LENGTH_M, 0.0)),
    # Service lines
    ((-HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M, 0.0), (+HALF_SINGLES_WIDTH_M, -SERVICE_LINE_DIST_M, 0.0)),
    ((-HALF_SINGLES_WIDTH_M, +SERVICE_LINE_DIST_M, 0.0), (+HALF_SINGLES_WIDTH_M, +SERVICE_LINE_DIST_M, 0.0)),
    # Center service line & center marks
    ((0.0, -SERVICE_LINE_DIST_M, 0.0), (0.0, +SERVICE_LINE_DIST_M, 0.0)),
    ((0.0, -HALF_LENGTH_M, 0.0), (0.0, -HALF_LENGTH_M + 0.15, 0.0)),
    ((0.0, +HALF_LENGTH_M, 0.0), (0.0, +HALF_LENGTH_M - 0.15, 0.0)),
    # Net ground line & net tape (center sag)
    ((-NET_POST_OFFSET_X_M, 0.0, 0.0), (+NET_POST_OFFSET_X_M, 0.0, 0.0)),
    ((-NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M), (0.0, 0.0, NET_HEIGHT_CENTER_M)),
    ((0.0, 0.0, NET_HEIGHT_CENTER_M), (+NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M)),
    ((-NET_POST_OFFSET_X_M, 0.0, 0.0), (-NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M)),
    ((+NET_POST_OFFSET_X_M, 0.0, 0.0), (+NET_POST_OFFSET_X_M, 0.0, NET_HEIGHT_POST_M)),
]


def _extract_correspondences(corners: CourtCorners) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (obj_3d, obj_2d, img_2d) arrays from CourtCorners."""
    keys = ["far_left", "far_right", "near_right", "near_left"]
    opt_keys = [
        "service_far_left",
        "service_far_right",
        "service_near_right",
        "service_near_left",
    ]
    obj_pts: list[tuple[float, float, float]] = []
    img_pts: list[tuple[float, float]] = []

    for k in keys:
        pt: CourtPoint2D = getattr(corners, k)
        obj_pts.append(CANONICAL_CORNERS_3D[k])
        img_pts.append((float(pt.x), float(pt.y)))

    for k in opt_keys:
        pt_opt: Optional[CourtPoint2D] = getattr(corners, k)
        if pt_opt is not None:
            obj_pts.append(CANONICAL_CORNERS_3D[k])
            img_pts.append((float(pt_opt.x), float(pt_opt.y)))

    obj_3d = np.array(obj_pts, dtype=np.float64)
    obj_2d = obj_3d[:, :2].copy()
    img_2d = np.array(img_pts, dtype=np.float64)
    return obj_3d, obj_2d, img_2d


def _estimate_focal_from_homography(
    H_court_to_img: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> float:
    """
    Recover approximate focal length f from planar court homography using
    orthogonality (r1.r2 = 0) and equal-norm (||r1|| == ||r2||) constraints.
    Falls back to 0.92 * max(W, H) if geometry is near-orthographic.
    """
    cx = frame_width / 2.0
    cy = frame_height / 2.0
    shift = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    Hp = shift @ H_court_to_img
    h1 = Hp[:, 0]
    h2 = Hp[:, 1]

    f_min = 0.45 * max(frame_width, frame_height)
    f_max = 2.20 * max(frame_width, frame_height)
    f_default = 0.90 * max(frame_width, frame_height)

    # Analytical check first: r1 ~ [h1[0]/f, h1[1]/f, h1[2]]
    denom_ortho = h1[2] * h2[2]
    num_ortho = -(h1[0] * h2[0] + h1[1] * h2[1])
    candidates: list[float] = []
    if abs(denom_ortho) > 1e-10 and num_ortho / denom_ortho > 0:
        candidates.append(math.sqrt(num_ortho / denom_ortho))

    denom_norm = h1[2] ** 2 - h2[2] ** 2
    num_norm = -((h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2))
    if abs(denom_norm) > 1e-10 and num_norm / denom_norm > 0:
        candidates.append(math.sqrt(num_norm / denom_norm))

    def loss(f: float) -> float:
        r1 = np.array([h1[0] / f, h1[1] / f, h1[2]], dtype=np.float64)
        r2 = np.array([h2[0] / f, h2[1] / f, h2[2]], dtype=np.float64)
        n1 = np.linalg.norm(r1) + 1e-12
        n2 = np.linalg.norm(r2) + 1e-12
        r1u = r1 / n1
        r2u = r2 / n2
        ortho_err = float(np.dot(r1u, r2u)) ** 2
        norm_err = ((n1 - n2) / max(n1, n2)) ** 2
        return ortho_err + norm_err

    res = minimize_scalar(loss, bounds=(f_min, f_max), method="bounded")
    f_opt = float(res.x) if res.success else f_default
    if res.fun > 0.02 and not candidates:
        return f_default
    if f_min <= f_opt <= f_max:
        return f_opt
    return f_default


def compute_calibration_from_corners(
    corners: CourtCorners,
    frame_width: int,
    frame_height: int,
    source: str = "manual",
    confidence: float = 0.95,
) -> CourtCalibration:
    """
    Compute planar Homography + 3D PnP camera extrinsics from 4 (or 8) court corners.
    Uses SOLVEPNP_IPPE for planar 4-point geometry and disambiguates reflection
    by requiring camera position above ground (C_z > 0) and behind the near baseline.
    """
    obj_3d, obj_2d, img_2d = _extract_correspondences(corners)

    H_img_to_court, _ = cv2.findHomography(img_2d, obj_2d, method=0)
    H_court_to_img, _ = cv2.findHomography(obj_2d, img_2d, method=0)
    if H_img_to_court is None or H_court_to_img is None:
        raise ValueError("Degenerate court corners; cannot compute homography.")

    f_est = _estimate_focal_from_homography(H_court_to_img, frame_width, frame_height)
    cx = frame_width / 2.0
    cy = frame_height / 2.0
    K = np.array([[f_est, 0.0, cx], [0.0, f_est, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    # Disambiguate planar IPPE pose
    pnp_flag = cv2.SOLVEPNP_IPPE if len(obj_3d) == 4 else cv2.SOLVEPNP_ITERATIVE
    success, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj_3d, img_2d, K, dist, flags=pnp_flag)
    if not success or not rvecs:
        ok, rv, tv = cv2.solvePnP(obj_3d, img_2d, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError("solvePnP failed for provided court corners.")
        rvecs, tvecs = [rv], [tv]

    near_below_far = corners.near_left.y > corners.far_left.y
    best_score = float("inf")
    best_rvec = rvecs[0]
    best_tvec = tvecs[0]
    best_err = 999.0
    best_cam_pos = (0.0, -18.0, 5.0)

    for rv, tv in zip(rvecs, tvecs):
        R, _ = cv2.Rodrigues(rv)
        C = (-R.T @ tv).reshape(3)
        cam_pts = (R @ obj_3d.T + tv).T
        if np.any(cam_pts[:, 2] <= 0.1):
            continue

        proj, _ = cv2.projectPoints(obj_3d, rv, tv, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_2d, axis=1)))

        penalty = 0.0
        if C[2] <= 0.3:
            penalty += 10000.0
        if near_below_far and C[1] > 0.0:
            penalty += 5000.0
        if (not near_below_far) and C[1] < 0.0:
            penalty += 5000.0

        score = err + penalty
        if score < best_score:
            best_score = score
            best_rvec = rv
            best_tvec = tv
            best_err = err
            best_cam_pos = (float(C[0]), float(C[1]), float(C[2]))

    # Non-linear LM refinement
    try:
        best_rvec, best_tvec = cv2.solvePnPRefineLM(obj_3d, img_2d, K, dist, best_rvec, best_tvec)
        R, _ = cv2.Rodrigues(best_rvec)
        C = (-R.T @ best_tvec).reshape(3)
        proj, _ = cv2.projectPoints(obj_3d, best_rvec, best_tvec, K, dist)
        best_err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_2d, axis=1)))
        best_cam_pos = (float(C[0]), float(C[1]), float(C[2]))
    except cv2.error:
        pass

    rv_flat = tuple(float(v) for v in best_rvec.reshape(3))
    tv_flat = tuple(float(v) for v in best_tvec.reshape(3))

    return CourtCalibration(
        corners=corners,
        homography_img_to_court=H_img_to_court.tolist(),
        homography_court_to_img=H_court_to_img.tolist(),
        camera_position_m=best_cam_pos,  # type: ignore[arg-type]
        camera_intrinsics=CameraIntrinsics(fx=f_est, fy=f_est, cx=cx, cy=cy),
        rvec=rv_flat,  # type: ignore[arg-type]
        tvec=tv_flat,  # type: ignore[arg-type]
        reprojection_error_px=best_err,
        source=source,  # type: ignore[arg-type]
        confidence=confidence,
    )


def calibration_matrices(cal: CourtCalibration) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (K, R, tvec, C_world) as float64 numpy arrays."""
    intr = cal.camera_intrinsics
    K = np.array(
        [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rv = np.array(cal.rvec, dtype=np.float64).reshape(3, 1)
    tv = np.array(cal.tvec, dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rv)
    C = (-R.T @ tv).reshape(3)
    return K, R, tv.reshape(3), C


def project_3d_to_image(point_3d: tuple[float, float, float] | np.ndarray, cal: CourtCalibration) -> tuple[float, float]:
    """Project a 3D court point (X, Y, Z) to 2D pixel coordinates (u, v)."""
    K = np.array(
        [
            [cal.camera_intrinsics.fx, 0.0, cal.camera_intrinsics.cx],
            [0.0, cal.camera_intrinsics.fy, cal.camera_intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rv = np.array(cal.rvec, dtype=np.float64).reshape(3, 1)
    tv = np.array(cal.tvec, dtype=np.float64).reshape(3, 1)
    pts = np.array([point_3d], dtype=np.float64).reshape(1, 1, 3)
    proj, _ = cv2.projectPoints(pts, rv, tv, K, None)
    u, v = proj.reshape(2)
    return float(u), float(v)


def project_3d_batch(points_3d: Iterable[tuple[float, float, float]], cal: CourtCalibration) -> np.ndarray:
    """Project N 3D points to Nx2 image pixels."""
    arr = np.array(list(points_3d), dtype=np.float64).reshape(-1, 1, 3)
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    K = np.array(
        [
            [cal.camera_intrinsics.fx, 0.0, cal.camera_intrinsics.cx],
            [0.0, cal.camera_intrinsics.fy, cal.camera_intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rv = np.array(cal.rvec, dtype=np.float64).reshape(3, 1)
    tv = np.array(cal.tvec, dtype=np.float64).reshape(3, 1)
    proj, _ = cv2.projectPoints(arr, rv, tv, K, None)
    return proj.reshape(-1, 2)


def image_point_to_ray(u: float, v: float, cal: CourtCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin_C, unit_direction_d) in 3D court coordinates for pixel (u, v)."""
    K, R, _, C = calibration_matrices(cal)
    ray_cam = np.array(
        [
            (u - K[0, 2]) / K[0, 0],
            (v - K[1, 2]) / K[1, 1],
            1.0,
        ],
        dtype=np.float64,
    )
    ray_world = R.T @ ray_cam
    ray_world /= np.linalg.norm(ray_world) + 1e-12
    return C, ray_world


def image_point_to_ground(u: float, v: float, cal: CourtCalibration) -> tuple[float, float]:
    """Map pixel (u, v) to ground plane (X, Y) at Z=0 via H_img_to_court."""
    H = np.array(cal.homography_img_to_court, dtype=np.float64)
    vec = H @ np.array([u, v, 1.0], dtype=np.float64)
    w = vec[2] if abs(vec[2]) > 1e-9 else 1e-9
    return float(vec[0] / w), float(vec[1] / w)


def ray_plane_intersection(
    origin_C: np.ndarray,
    unit_dir_d: np.ndarray,
    z_plane: float,
) -> Optional[tuple[float, float]]:
    """
    Intersect 3D camera ray (C + t * d) with horizontal plane Z = z_plane.
    Returns None if ray is parallel to horizon or points behind the camera.
    """
    dz = float(unit_dir_d[2])
    if abs(dz) < 1e-4:
        return None
    t = (z_plane - float(origin_C[2])) / dz
    if t <= 0.5:
        return None
    x = float(origin_C[0]) + t * float(unit_dir_d[0])
    y = float(origin_C[1]) + t * float(unit_dir_d[1])
    if abs(x) > 30.0 or abs(y) > 40.0:
        return None
    return x, y


def _line_intersection(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> Optional[tuple[float, float]]:
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return float(px), float(py)


def default_court_corners(frame_width: int, frame_height: int) -> CourtCorners:
    """Sensible rear-camera perspective trapezoid fallback."""
    return CourtCorners(
        far_left=CourtPoint2D(x=frame_width * 0.34, y=frame_height * 0.31),
        far_right=CourtPoint2D(x=frame_width * 0.66, y=frame_height * 0.31),
        near_right=CourtPoint2D(x=frame_width * 0.87, y=frame_height * 0.88),
        near_left=CourtPoint2D(x=frame_width * 0.13, y=frame_height * 0.88),
    )


def auto_detect_court_corners(frame_bgr: np.ndarray) -> tuple[CourtCorners, float]:
    """
    Detect the 4 outer doubles-court corners using HSV white-line masking + HoughLinesP
    clustering into baselines and sidelines. Returns (CourtCorners, confidence).
    """
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # White court lines: low saturation, high value
    white_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 75, 255]))

    # Dilate slightly and mask out extreme top sky/fence band
    roi_mask = np.zeros_like(white_mask)
    roi_mask[int(h * 0.12) : int(h * 0.995), int(w * 0.01) : int(w * 0.99)] = 255
    line_mask = cv2.bitwise_and(white_mask, roi_mask)
    line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    edges = cv2.Canny(line_mask, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(40, int(w * 0.05)),
        minLineLength=max(45, int(w * 0.07)),
        maxLineGap=25,
    )

    if lines is None or len(lines) < 4:
        return default_court_corners(w, h), 0.35

    horiz_lines: list[tuple[float, float, float, float, float]] = []
    left_side_lines: list[tuple[float, float, float, float, float]] = []
    right_side_lines: list[tuple[float, float, float, float, float]] = []

    for seg in lines.reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in seg]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 35:
            continue
        angle_deg = abs(math.degrees(math.atan2(dy, dx)))
        ymid = 0.5 * (y1 + y2)
        xmid = 0.5 * (x1 + x2)

        if angle_deg < 12.0 or angle_deg > 168.0:
            horiz_lines.append((x1, y1, x2, y2, ymid))
        elif 20.0 <= angle_deg <= 86.0:
            # Determine slope in image coords (x increases right, y increases down)
            if abs(dy) < 1e-3:
                continue
            slope_dx_dy = (x2 - x1) / (y2 - y1)
            # Left sidelines go top-right -> bottom-left (negative dx/dy) on left half
            if xmid < w * 0.52 and slope_dx_dy < -0.05:
                left_side_lines.append((x1, y1, x2, y2, xmid))
            elif xmid > w * 0.48 and slope_dx_dy > 0.05:
                right_side_lines.append((x1, y1, x2, y2, xmid))

    if len(horiz_lines) < 2 or not left_side_lines or not right_side_lines:
        return default_court_corners(w, h), 0.40

    # Far baseline = highest horizontal line in upper court band; near baseline = lowest in lower band
    far_candidates = [l for l in horiz_lines if 0.14 * h <= l[4] <= 0.55 * h]
    near_candidates = [l for l in horiz_lines if 0.60 * h <= l[4] <= 0.99 * h]
    if not far_candidates or not near_candidates:
        return default_court_corners(w, h), 0.42

    far_line = min(far_candidates, key=lambda l: l[4])[:4]
    near_line = max(near_candidates, key=lambda l: l[4])[:4]

    # Outermost left & right sidelines (evaluated at y = 0.6 * h)
    def x_at_y(seg: tuple[float, float, float, float, float], target_y: float) -> float:
        x1, y1, x2, y2, _ = seg
        if abs(y2 - y1) < 1e-6:
            return x1
        return x1 + (target_y - y1) * (x2 - x1) / (y2 - y1)

    left_outer = min(left_side_lines, key=lambda l: x_at_y(l, h * 0.65))[:4]
    right_outer = max(right_side_lines, key=lambda l: x_at_y(l, h * 0.65))[:4]

    fl = _line_intersection(far_line, left_outer)
    fr = _line_intersection(far_line, right_outer)
    nr = _line_intersection(near_line, right_outer)
    nl = _line_intersection(near_line, left_outer)

    if not (fl and fr and nr and nl):
        return default_court_corners(w, h), 0.40

    # Geometric sanity check: convex trapezoid wider at near baseline
    far_w = fr[0] - fl[0]
    near_w = nr[0] - nl[0]
    height_span = min(nl[1], nr[1]) - max(fl[1], fr[1])
    if (
        far_w < w * 0.12
        or near_w < far_w * 1.15
        or height_span < h * 0.22
        or any(px < -w * 0.85 or px > w * 1.85 or py < -h * 0.35 or py > h * 1.85 for px, py in (fl, fr, nr, nl))
    ):
        return default_court_corners(w, h), 0.45

    corners = CourtCorners(
        far_left=CourtPoint2D(x=fl[0], y=fl[1]),
        far_right=CourtPoint2D(x=fr[0], y=fr[1]),
        near_right=CourtPoint2D(x=nr[0], y=nr[1]),
        near_left=CourtPoint2D(x=nl[0], y=nl[1]),
    )
    return corners, 0.90
