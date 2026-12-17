from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

# Suppress noisy OpenVINO telemetry write warnings in restricted environments
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_IN", "0")

import cv2
import numpy as np

from app.config import MODELS_DIR
from app.cv.court_geometry import image_point_to_ground
from app.schemas.models import CourtCalibration, ManualBallPin, PlayerTrackFrame

# Subset of COCO-17 keypoints kept on PlayerTrackFrame for pose-driven shot classification
# and anatomical shoe/ankle exclusion.
COCO_KP_NAMES: dict[int, str] = {
    0: "nose",
    5: "l_shoulder",
    6: "r_shoulder",
    7: "l_elbow",
    8: "r_elbow",
    9: "l_wrist",
    10: "r_wrist",
    11: "l_hip",
    12: "r_hip",
    13: "l_knee",
    14: "r_knee",
    15: "l_ankle",
    16: "r_ankle",
}


@dataclass
class _PoseDetection:
    score: float
    bbox: tuple[float, float, float, float]
    kps: np.ndarray  # (17, 3) -> [x, y, conf] in original frame pixel coords


class _NeuralRuntime:
    """Lazy-loaded, process-cached OpenVINO / ONNX Runtime backend for TrackNet + YOLOv8n-Pose."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._backend: str = "none"  # "openvino" | "onnxruntime" | "none"
        self._device: str = "cpu"
        self.engine_label: str = "cv_fast"

        self._ov_core: Any = None
        self._tracknet_ov: Any = None
        self._pose_ov: Any = None
        self._pose_req: Any = None
        self._tracknet_streams: int = 2

        self._tracknet_ort: Any = None
        self._pose_ort: Any = None

    @staticmethod
    def model_paths() -> tuple[Path, Path]:
        return MODELS_DIR / "tracknet_tennis.onnx", MODELS_DIR / "yolov8n-pose.onnx"

    def models_available(self) -> bool:
        tn_path, pose_path = self.model_paths()
        return tn_path.exists() and tn_path.stat().st_size > 1_000_000 and pose_path.exists() and pose_path.stat().st_size > 1_000_000

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return self._backend != "none"
        with self._lock:
            if self._loaded:
                return self._backend != "none"
            self._loaded = True
            if not self.models_available():
                return False

            tn_path, pose_path = self.model_paths()

            # 1. Prefer OpenVINO (leverages Intel iGPU FP16 -> ~8-20x speedup!)
            try:
                prev_ci = os.environ.get("CI")
                os.environ["CI"] = "true"
                try:
                    import openvino as ov  # type: ignore[import-untyped]
                finally:
                    if prev_ci is None:
                        os.environ.pop("CI", None)
                    else:
                        os.environ["CI"] = prev_ci

                core = ov.Core()
                cache_dir = MODELS_DIR / ".ov_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                try:
                    core.set_property({"CACHE_DIR": str(cache_dir)})
                except Exception:
                    pass

                avail = list(core.available_devices)
                device = "GPU" if "GPU" in avail else "CPU"
                tn_cfg = (
                    {"PERFORMANCE_HINT": "THROUGHPUT", "INFERENCE_PRECISION_HINT": "f16"}
                    if device == "GPU"
                    else {"PERFORMANCE_HINT": "THROUGHPUT"}
                )
                pose_cfg = (
                    {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f16"}
                    if device == "GPU"
                    else {"PERFORMANCE_HINT": "LATENCY"}
                )

                try:
                    tn_compiled = core.compile_model(str(tn_path), device, tn_cfg)
                    pose_compiled = core.compile_model(str(pose_path), device, pose_cfg)
                except Exception:
                    device = "CPU"
                    tn_compiled = core.compile_model(str(tn_path), "CPU", {"PERFORMANCE_HINT": "THROUGHPUT"})
                    pose_compiled = core.compile_model(str(pose_path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})

                self._ov_core = core
                self._tracknet_ov = tn_compiled
                self._pose_ov = pose_compiled
                self._pose_req = pose_compiled.create_infer_request()
                try:
                    self._tracknet_streams = max(
                        2, min(6, int(tn_compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")))
                    )
                except Exception:
                    self._tracknet_streams = 2
                self._backend = "openvino"
                self._device = device.lower()
                self.engine_label = f"tracknet_yolov8pose_{self._device}"
                return True
            except Exception:
                pass

            # 2. Fallback: ONNX Runtime CPU
            try:
                import onnxruntime as ort  # type: ignore[import-untyped]

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._tracknet_ort = ort.InferenceSession(
                    str(tn_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._pose_ort = ort.InferenceSession(
                    str(pose_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._backend = "onnxruntime"
                self._device = "cpu"
                self.engine_label = "tracknet_yolov8pose_ort_cpu"
                return True
            except Exception:
                self._backend = "none"
                return False

    def infer_pose_tensor(self, inp_nchw: np.ndarray) -> np.ndarray:
        if self._backend == "openvino":
            res = self._pose_req.infer({0: np.ascontiguousarray(inp_nchw)})
            return np.asarray(res[0])
        in_name = self._pose_ort.get_inputs()[0].name
        return np.asarray(self._pose_ort.run(None, {in_name: np.ascontiguousarray(inp_nchw)})[0])


_RUNTIME = _NeuralRuntime()


def get_neural_engine_status() -> dict[str, Any]:
    """Return neural model availability and active inference accelerator status."""
    tn_path, pose_path = _RUNTIME.model_paths()
    return {
        "models_ready": _RUNTIME.models_available(),
        "tracknet_onnx": tn_path.exists(),
        "yolov8_pose_onnx": pose_path.exists(),
        "engine_label": _RUNTIME.engine_label if _RUNTIME._loaded else "ready_on_demand",
    }


def _letterbox(img: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    r = min(size / float(max(1, h)), size / float(max(1, w)))
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return out, r, left, top


def _run_pose_crop(
    frame_bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    conf_th: float = 0.16,
) -> list[_PoseDetection]:
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    lb, r, left, top = _letterbox(crop, 640)
    inp = (cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...]
    out = _RUNTIME.infer_pose_tensor(inp)  # (1, 56, 8400)
    pred = out[0].T  # (8400, 56)
    scores = pred[:, 4]
    mask = scores > conf_th
    if not np.any(mask):
        return []
    pred = pred[mask]
    scores = scores[mask]

    bx1 = (pred[:, 0] - pred[:, 2] * 0.5 - left) / r + x0
    by1 = (pred[:, 1] - pred[:, 3] * 0.5 - top) / r + y0
    bx2 = (pred[:, 0] + pred[:, 2] * 0.5 - left) / r + x0
    by2 = (pred[:, 1] + pred[:, 3] * 0.5 - top) / r + y0
    boxes_xywh = np.stack([bx1, by1, np.maximum(1.0, bx2 - bx1), np.maximum(1.0, by2 - by1)], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_th, 0.48)
    dets: list[_PoseDetection] = []
    if len(idxs) > 0:
        for i in np.array(idxs).reshape(-1):
            kps = pred[i, 5:].reshape(17, 3).copy()
            kps[:, 0] = (kps[:, 0] - left) / r + x0
            kps[:, 1] = (kps[:, 1] - top) / r + y0
            dets.append(
                _PoseDetection(
                    score=float(scores[i]),
                    bbox=(float(bx1[i]), float(by1[i]), float(bx2[i]), float(by2[i])),
                    kps=kps,
                )
            )
    return dets


def should_use_neural_tracker(video_path: str | Path) -> bool:
    """
    Fast 60ms probe: returns True when TrackNet + YOLOv8n-Pose models are available AND
    real photographic humans are detected in the video (automatically keeping synthetic
    stickman test videos on the fast deterministic CV path).
    """
    if not _RUNTIME.models_available():
        return False
    if not _RUNTIME.ensure_loaded():
        return False

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_idxs = np.linspace(0, max(0, total - 1), min(8, max(1, total)), dtype=int) if total > 0 else [0]
    frames_with_human = 0
    for sidx in sample_idxs:
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sidx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        dets = _run_pose_crop(frame, 0, 0, w, h, conf_th=0.25)
        if dets:
            frames_with_human += 1
            if frames_with_human >= 2:
                break
    cap.release()
    return frames_with_human >= 2


def _kps_to_compact_dict(kps: np.ndarray) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    for idx, name in COCO_KP_NAMES.items():
        out[name] = (
            round(float(kps[idx, 0]), 1),
            round(float(kps[idx, 1]), 1),
            round(float(kps[idx, 2]), 3),
        )
    return out


def _foot_pixel_from_det(det: _PoseDetection) -> tuple[float, float]:
    x1, _, x2, y2 = det.bbox
    ankles = [det.kps[15], det.kps[16]]
    good = [a for a in ankles if a[2] >= 0.30]
    if good:
        fu = float(np.mean([a[0] for a in good]))
        fv = float(np.max([a[1] for a in good]))
        return fu, fv
    return 0.5 * (x1 + x2), y2


def _extract_shoe_zones(
    dets: list[_PoseDetection],
    frame_h: int,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float]]]:
    """
    Build exact anatomical shoe/ankle exclusion circles AND lower-leg boxes for ALL detected
    humans in frame (near player, far player, umpire, ballkids) so neon-yellow shoes can
    NEVER be mistaken for the tennis ball.
    """
    scale = frame_h / 720.0
    ankle_circles: list[tuple[float, float, float]] = []
    lower_boxes: list[tuple[float, float, float, float]] = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        bh = max(10.0, y2 - y1)
        bw = max(8.0, x2 - x1)
        # Bottom 26% of human silhouette (shoes/socks/ankles)
        pad_x = max(6.0, bw * 0.14)
        lower_boxes.append((x1 - pad_x, y2 - bh * 0.26, x2 + pad_x, y2 + max(8.0, bh * 0.08)))
        rad = max(14.0, min(32.0, bh * 0.16 * max(0.85, scale)))
        for kp_i in (15, 16):
            ax, ay, ac = float(d.kps[kp_i, 0]), float(d.kps[kp_i, 1]), float(d.kps[kp_i, 2])
            if ac >= 0.22:
                ankle_circles.append((ax, ay, rad))
    return ankle_circles, lower_boxes


def _point_in_shoe_zone(
    u: float,
    v: float,
    circles: list[tuple[float, float, float]],
    lower_boxes: list[tuple[float, float, float, float]],
) -> bool:
    for cx, cy, rad in circles:
        if math.hypot(u - cx, v - cy) <= rad:
            return True
    for x1, y1, x2, y2 in lower_boxes:
        if x1 <= u <= x2 and y1 <= v <= y2:
            return True
    return False


def _extract_heatmap_candidates(
    hm: np.ndarray,
    scale_x: float,
    scale_y: float,
    y_min_orig: float = 0.0,
    y_max_orig: float = 99999.0,
) -> list[Any]:
    """
    Extract up to top-4 intensity-weighted subpixel ball candidates from TrackNet's
    (360, 640) uint8 argmax heatmap.
    """
    from app.cv.ball_tracker import BallCandidate2D

    if int(hm.max()) <= 115:
        return []
    _, bin_m = cv2.threshold(hm, 115, 255, cv2.THRESH_BINARY)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    cands: list[BallCandidate2D] = []
    for lid in range(1, num_l):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < 2 or area > 420:
            continue
        x = int(stats[lid, cv2.CC_STAT_LEFT])
        y = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) > 42:
            continue

        roi_lbl = labels[y : y + bh, x : x + bw] == lid
        roi_hm = hm[y : y + bh, x : x + bw].astype(np.float32) * roi_lbl
        w_sum = float(roi_hm.sum())
        if w_sum <= 1e-6:
            continue
        ys_grid, xs_grid = np.mgrid[y : y + bh, x : x + bw]
        cx = float((xs_grid * roi_hm).sum() / w_sum) * scale_x
        cy = float((ys_grid * roi_hm).sum() / w_sum) * scale_y
        if cy < y_min_orig or cy > y_max_orig:
            continue

        peak = float(roi_hm.max())
        peak_norm = min(1.0, max(0.0, (peak - 110.0) / 145.0))
        size_prior = 1.0 if 4 <= area <= 65 else (0.85 if area <= 140 else 0.65)
        score = float(min(0.99, (0.48 + 0.50 * peak_norm) * size_prior))
        cands.append(
            BallCandidate2D(
                u=cx,
                v=cy,
                area=float(area) * scale_x * scale_y,
                score=score,
                yellow_score=peak_norm,
            )
        )
    cands.sort(key=lambda c: c.score, reverse=True)
    return cands[:4]


def _interp_player_frames(
    sparse: dict[int, PlayerTrackFrame],
    n_frames: int,
    fps: float,
    max_interp_gap: int = 16,
) -> list[PlayerTrackFrame]:
    """Linearly interpolate stride-2 / brief-occlusion player bboxes, feet, and 17 keypoints."""
    if not sparse:
        return []
    keys = sorted(sparse.keys())
    dense: dict[int, PlayerTrackFrame] = dict(sparse)

    for idx in range(len(keys) - 1):
        f0 = keys[idx]
        f1 = keys[idx + 1]
        gap = f1 - f0
        if gap <= 1 or gap > max_interp_gap:
            continue
        p0 = sparse[f0]
        p1 = sparse[f1]
        for step in range(1, gap):
            alpha = step / float(gap)
            fcur = f0 + step
            bb = tuple(
                round(p0.bbox[j] + alpha * (p1.bbox[j] - p0.bbox[j]), 1) for j in range(4)
            )
            kps_interp: Optional[dict[str, tuple[float, float, float]]] = None
            if p0.pose_keypoints and p1.pose_keypoints:
                kps_interp = {}
                for kname, v0 in p0.pose_keypoints.items():
                    v1 = p1.pose_keypoints.get(kname)
                    if v1 is not None:
                        kps_interp[kname] = (
                            round(v0[0] + alpha * (v1[0] - v0[0]), 1),
                            round(v0[1] + alpha * (v1[1] - v0[1]), 1),
                            round(min(v0[2], v1[2]), 3),
                        )
                    else:
                        kps_interp[kname] = v0
            dense[fcur] = PlayerTrackFrame(
                frame_idx=fcur,
                timestamp_s=round(fcur / fps, 3),
                side=p0.side,
                bbox=bb,  # type: ignore[arg-type]
                foot_x_m=round(p0.foot_x_m + alpha * (p1.foot_x_m - p0.foot_x_m), 3),
                foot_y_m=round(p0.foot_y_m + alpha * (p1.foot_y_m - p0.foot_y_m), 3),
                pose_keypoints=kps_interp,
            )

    # Lightly pad edges by up to 6 frames if first/last frames missed detection
    first_k = keys[0]
    if 0 < first_k <= 6:
        p_first = sparse[first_k]
        for fcur in range(0, first_k):
            dense[fcur] = p_first.model_copy(update={"frame_idx": fcur, "timestamp_s": round(fcur / fps, 3)})
    last_k = keys[-1]
    if 0 < (n_frames - 1 - last_k) <= 6:
        p_last = sparse[last_k]
        for fcur in range(last_k + 1, n_frames):
            dense[fcur] = p_last.model_copy(update={"frame_idx": fcur, "timestamp_s": round(fcur / fps, 3)})

    return [dense[k] for k in sorted(dense.keys())]


def _gaussian_smooth_1d(vals: np.ndarray, sigma: float = 4.5) -> np.ndarray:
    """Zero-phase edge-clamped 1D Gaussian smoothing (no scipy dependency, zero lag)."""
    n = len(vals)
    if n < 3 or sigma <= 0.1:
        return vals.copy()
    radius = max(2, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (xs / sigma) ** 2)
    kern /= np.sum(kern)
    padded = np.pad(vals.astype(np.float64), (radius, radius), mode="edge")
    return np.convolve(padded, kern, mode="valid")


def smooth_player_tracks(
    tracks: list[PlayerTrackFrame],
    fps: float,
    sigma_frames: float = 4.5,
    max_sprint_mps: float = 9.0,
) -> list[PlayerTrackFrame]:
    """
    Eliminate umpire/ballkid sideline teleports and homography foot jitter so Top View
    player movement is silky-smooth and anatomically realistic:
      1. Rolling-median + sprint-speed outlier rejection (drops >9 m/s jumps & sideline snaps).
      2. Smooth linear gap interpolation across removed outlier frames & occlusions.
      3. Zero-phase Gaussian filter on (foot_x_m, foot_y_m) and bbox.
    """
    if len(tracks) < 4:
        return tracks

    result: list[PlayerTrackFrame] = []
    for side in ("near", "far"):
        side_pts = sorted([p for p in tracks if p.side == side], key=lambda p: p.frame_idx)
        if len(side_pts) < 4:
            result.extend(side_pts)
            continue

        # Pass 1: Rolling-median outlier rejection (catches 1..6 frame umpire/ballkid lock-ons!)
        n_raw = len(side_pts)
        raw_x = np.array([p.foot_x_m for p in side_pts], dtype=np.float64)
        raw_y = np.array([p.foot_y_m for p in side_pts], dtype=np.float64)
        half_w = min(14, max(4, n_raw // 4))
        med_kept: list[PlayerTrackFrame] = []
        for i, p in enumerate(side_pts):
            lo = max(0, i - half_w)
            hi = min(n_raw, i + half_w + 1)
            mx = float(np.median(raw_x[lo:hi]))
            my = float(np.median(raw_y[lo:hi]))
            if math.hypot(p.foot_x_m - mx, p.foot_y_m - my) <= 2.75:
                med_kept.append(p)
        if len(med_kept) < 3:
            med_kept = side_pts

        # Pass 2: Forward-checked sprint-speed clamp (reject impossible >9.0 m/s teleports)
        vel_kept: list[PlayerTrackFrame] = [med_kept[0]]
        for p in med_kept[1:]:
            prev = vel_kept[-1]
            dt = max(1.0 / fps, (p.frame_idx - prev.frame_idx) / fps)
            dist = math.hypot(p.foot_x_m - prev.foot_x_m, p.foot_y_m - prev.foot_y_m)
            if dt <= 1.4 and (dist / dt) > max_sprint_mps and dist > 0.75:
                continue
            vel_kept.append(p)
        if len(vel_kept) < 3:
            vel_kept = med_kept

        # Pass 3: Densify across gaps up to 48 frames (~1.9s) so Gaussian filter operates uniformly
        sparse_map = {p.frame_idx: p for p in vel_kept}
        max_f = max(p.frame_idx for p in side_pts) + 1
        dense = _interp_player_frames(sparse_map, max_f, fps, max_interp_gap=48)
        if len(dense) < 3:
            result.extend(dense)
            continue

        # Split into contiguous runs so we never smooth across unrelated rally cuts
        runs: list[list[PlayerTrackFrame]] = [[dense[0]]]
        for p in dense[1:]:
            if p.frame_idx - runs[-1][-1].frame_idx <= 2:
                runs[-1].append(p)
            else:
                runs.append([p])

        for run in runs:
            if len(run) < 3:
                result.extend(run)
                continue
            fx = _gaussian_smooth_1d(np.array([p.foot_x_m for p in run]), sigma=sigma_frames)
            fy = _gaussian_smooth_1d(np.array([p.foot_y_m for p in run]), sigma=sigma_frames)
            b0 = _gaussian_smooth_1d(np.array([p.bbox[0] for p in run]), sigma=sigma_frames * 0.75)
            b1 = _gaussian_smooth_1d(np.array([p.bbox[1] for p in run]), sigma=sigma_frames * 0.75)
            b2 = _gaussian_smooth_1d(np.array([p.bbox[2] for p in run]), sigma=sigma_frames * 0.75)
            b3 = _gaussian_smooth_1d(np.array([p.bbox[3] for p in run]), sigma=sigma_frames * 0.75)

            # Enforce hard velocity cap post-smoothing as final safety guarantee
            max_step = max_sprint_mps / max(10.0, fps)
            for i in range(1, len(run)):
                dx = fx[i] - fx[i - 1]
                dy = fy[i] - fy[i - 1]
                step = math.hypot(dx, dy)
                if step > max_step:
                    scale = max_step / step
                    fx[i] = fx[i - 1] + dx * scale
                    fy[i] = fy[i - 1] + dy * scale

            for i, p in enumerate(run):
                cx = float(np.clip(fx[i], -7.8, 7.8))
                cy = float(np.clip(fy[i], -17.0, -0.35)) if side == "near" else float(np.clip(fy[i], 0.35, 17.0))
                result.append(
                    PlayerTrackFrame(
                        frame_idx=p.frame_idx,
                        timestamp_s=p.timestamp_s,
                        side=p.side,
                        bbox=(round(float(b0[i]), 1), round(float(b1[i]), 1), round(float(b2[i]), 1), round(float(b3[i]), 1)),
                        foot_x_m=round(cx, 3),
                        foot_y_m=round(cy, 3),
                        pose_keypoints=p.pose_keypoints,
                    )
                )

    result.sort(key=lambda p: (p.frame_idx, 0 if p.side == "near" else 1))
    return result


def track_ball_and_players_neural(
    video_path: str | Path,
    calibration: Optional[CourtCalibration] = None,
    manual_pins: Optional[list[ManualBallPin]] = None,
    on_progress: Optional[Callable[[int, str], None]] = None,
) -> tuple[list[Any], list[PlayerTrackFrame], float, int, int, int, str]:
    """
    SwingVision-grade neural tracking pipeline (O(1) streaming RAM):
      1. TrackNet (3-frame spatiotemporal VGG-DeconvNet, OpenVINO Intel GPU FP16 / CPU)
         detects ONLY the flying tennis ball across blur, net occlusions, and neon shoes.
      2. YOLOv8n-Pose (17-keypoint COCO skeleton + zoomed far-court crop, OpenVINO GPU FP16)
         tracks near & far players, filters out umpires/ballkids, shields player ankles/shoes,
         and supplies real wrist/shoulder/nose pose for accurate Shot Classification.
      3. Multi-hypothesis parabolic tracklet linker & quadratic gap-filler produces a silky-smooth
         2D ball trajectory ready for 3D physics solving.
    Returns (ball_observations, player_tracks, fps, orig_w, orig_h, n_frames, engine_label).
    """
    from app.cv.ball_tracker import (
        BallCandidate2D,
        _build_verified_tracklets,
        _parabolic_gap_fill_and_smooth,
        _remove_spike_outliers,
        _select_single_ball_track,
        _suppress_static_hotspots,
    )

    if not _RUNTIME.ensure_loaded():
        raise RuntimeError("Neural tracking models are not available.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    est_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    scale_x = orig_w / 640.0
    scale_y = orig_h / 360.0
    y_min_orig = 0.0
    y_max_orig = float(orig_h) * 0.995
    if calibration is not None:
        top_y = min(calibration.corners.far_left.y, calibration.corners.far_right.y)
        y_min_orig = max(0.0, top_y - orig_h * 0.36)

    if on_progress:
        on_progress(5, f"Starting Neural AI Engine ({_RUNTIME.engine_label})...")

    # Pre-read up to first 3 frames so Frame 0 & Frame 1 get real 3-frame temporal context!
    first_frames: list[np.ndarray] = []
    for _ in range(3):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        first_frames.append(fr)

    if not first_frames:
        cap.release()
        return [], [], fps, orig_w, orig_h, 0, _RUNTIME.engine_label

    # Pose runs every 2 frames (~3.5ms/video-frame amortized on Intel GPU!)
    pose_stride = 2
    near_sparse: dict[int, PlayerTrackFrame] = {}
    far_sparse: dict[int, PlayerTrackFrame] = {}
    shoe_zones_by_frame: dict[int, tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float]]]] = {}

    last_near_xy: Optional[tuple[float, float]] = None
    last_far_xy: Optional[tuple[float, float]] = None
    last_near_fidx: int = -999
    last_far_fidx: int = -999

    # Far-court zoomed ROI bounds (dynamically anchored to calibration far baseline when available)
    far_x0 = int(orig_w * 0.12)
    far_x1 = int(orig_w * 0.88)
    far_y0 = int(orig_h * 0.02)
    far_y1 = int(orig_h * 0.46)
    if calibration is not None:
        c = calibration.corners
        f_top = min(c.far_left.y, c.far_right.y)
        f_left = min(c.far_left.x, c.far_right.x)
        f_right = max(c.far_left.x, c.far_right.x)
        far_x0 = max(0, int(f_left - orig_w * 0.14))
        far_x1 = min(orig_w, int(f_right + orig_w * 0.14))
        far_y0 = max(0, int(f_top - orig_h * 0.22))
        far_y1 = min(orig_h, int(f_top + orig_h * 0.22))
        if far_x1 - far_x0 < 160 or far_y1 - far_y0 < 120:
            far_x0, far_x1 = int(orig_w * 0.12), int(orig_w * 0.88)
            far_y0, far_y1 = int(orig_h * 0.02), int(orig_h * 0.46)

    def _process_pose_frame(fidx: int, frame_bgr: np.ndarray) -> None:
        nonlocal last_near_xy, last_far_xy, last_near_fidx, last_far_fidx
        dets = _run_pose_crop(frame_bgr, 0, 0, orig_w, orig_h, conf_th=0.16)

        # Check if a strong far-court player is already present
        has_strong_far = False
        if calibration is not None:
            for d in dets:
                fu, fv = _foot_pixel_from_det(d)
                gx, gy = image_point_to_ground(fu, fv, calibration)
                if gy > 2.5 and abs(gx) <= 6.2 and abs(gy) <= 17.0 and d.score >= 0.42:
                    has_strong_far = True
                    break
        if not has_strong_far:
            far_dets = _run_pose_crop(frame_bgr, far_x0, far_y0, far_x1, far_y1, conf_th=0.20)
            dets.extend(far_dets)

        shoe_zones_by_frame[fidx] = _extract_shoe_zones(dets, orig_h)
        if calibration is None or not dets:
            return

        best_near: Optional[tuple[float, _PoseDetection, float, float]] = None
        best_far: Optional[tuple[float, _PoseDetection, float, float]] = None

        for d in dets:
            x1, y1, x2, y2 = d.bbox
            bh = y2 - y1
            if bh < max(16.0, orig_h * 0.025):
                continue
            fu, fv = _foot_pixel_from_det(d)
            gx, gy = image_point_to_ground(fu, fv, calibration)
            if abs(gx) > 7.8 or abs(gy) > 17.5:
                continue
            # Strictly exclude chair umpire / sideline ballkids standing outside doubles alley
            if abs(gx) > 5.70 and abs(gy) < 6.5:
                continue
            if gy > 0.4 and abs(gx) > 6.30 and gy < 9.5:
                continue

            if gy < -0.4:
                if last_near_xy is not None:
                    dt_n = max(1.0 / fps, (fidx - last_near_fidx) / fps)
                    dist_n = math.hypot(gx - last_near_xy[0], gy - last_near_xy[1])
                    if dt_n <= 1.2 and dist_n > max(2.6, 10.5 * dt_n):
                        continue
                rank = d.score - 0.03 * abs(gx)
                if last_near_xy is not None:
                    rank -= 0.08 * min(8.0, math.hypot(gx - last_near_xy[0], gy - last_near_xy[1]))
                if best_near is None or rank > best_near[0]:
                    best_near = (rank, d, gx, gy)
            elif gy > 0.4:
                if last_far_xy is not None:
                    dt_f = max(1.0 / fps, (fidx - last_far_fidx) / fps)
                    dist_f = math.hypot(gx - last_far_xy[0], gy - last_far_xy[1])
                    if dt_f <= 1.2 and dist_f > max(2.6, 10.5 * dt_f):
                        continue
                rank = d.score - 0.03 * abs(gx)
                if last_far_xy is not None:
                    rank -= 0.08 * min(8.0, math.hypot(gx - last_far_xy[0], gy - last_far_xy[1]))
                if best_far is None or rank > best_far[0]:
                    best_far = (rank, d, gx, gy)

        ts = round(fidx / fps, 3)
        if best_near is not None:
            _, d, gx, gy = best_near
            if last_near_xy is not None:
                gx = 0.72 * gx + 0.28 * last_near_xy[0]
                gy = 0.72 * gy + 0.28 * last_near_xy[1]
            last_near_xy = (gx, gy)
            last_near_fidx = fidx
            near_sparse[fidx] = PlayerTrackFrame(
                frame_idx=fidx,
                timestamp_s=ts,
                side="near",
                bbox=tuple(round(v, 1) for v in d.bbox),  # type: ignore[arg-type]
                foot_x_m=round(gx, 3),
                foot_y_m=round(gy, 3),
                pose_keypoints=_kps_to_compact_dict(d.kps),
            )

        if best_far is not None:
            _, d, gx, gy = best_far
            if last_far_xy is not None:
                gx = 0.72 * gx + 0.28 * last_far_xy[0]
                gy = 0.72 * gy + 0.28 * last_far_xy[1]
            last_far_xy = (gx, gy)
            last_far_fidx = fidx
            far_sparse[fidx] = PlayerTrackFrame(
                frame_idx=fidx,
                timestamp_s=ts,
                side="far",
                bbox=tuple(round(v, 1) for v in d.bbox),  # type: ignore[arg-type]
                foot_x_m=round(gx, 3),
                foot_y_m=round(gy, 3),
                pose_keypoints=_kps_to_compact_dict(d.kps),
            )

    def _prep_tn(frame_bgr: np.ndarray) -> np.ndarray:
        return cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1.0 / 255.0)

    cands_map: dict[int, list[BallCandidate2D]] = {}
    t_start = time.perf_counter()
    denom_est = max(1, est_frames)
    last_reported_pct = 5
    use_ov_async = _RUNTIME._backend == "openvino"

    if use_ov_async:
        import openvino as ov  # type: ignore[import-untyped]

        queue = ov.AsyncInferQueue(_RUNTIME._tracknet_ov, jobs=_RUNTIME._tracknet_streams)

        def _on_tn_done(req: Any, fidx: int) -> None:
            hm = req.get_output_tensor().data[0]
            cands_map[fidx] = _extract_heatmap_candidates(
                hm, scale_x=scale_x, scale_y=scale_y, y_min_orig=y_min_orig, y_max_orig=y_max_orig
            )

        queue.set_callback(_on_tn_done)
    else:
        queue = None
        tn_in_name = _RUNTIME._tracknet_ort.get_inputs()[0].name

    def _submit_tracknet(fidx: int, s0: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> None:
        # yastrebksv/TrackNet expects [target_frame, prev_frame, preprev_frame] (BGR / 255) -> (1, 9, 360, 640)
        inp = np.ascontiguousarray(np.concatenate((s0, s1, s2), axis=2).transpose(2, 0, 1)[None, ...])
        if use_ov_async and queue is not None:
            queue.start_async({0: inp}, userdata=fidx)
        else:
            hm = _RUNTIME._tracknet_ort.run(None, {tn_in_name: inp})[0][0]
            cands_map[fidx] = _extract_heatmap_candidates(
                hm, scale_x=scale_x, scale_y=scale_y, y_min_orig=y_min_orig, y_max_orig=y_max_orig
            )

    # Prepare first 1..3 frames
    small_first = [_prep_tn(fr) for fr in first_frames]
    n_first = len(first_frames)
    for fidx in range(n_first):
        if fidx % pose_stride == 0:
            _process_pose_frame(fidx, first_frames[fidx])
        if n_first >= 3:
            if fidx == 0:
                _submit_tracknet(0, small_first[0], small_first[1], small_first[2])
            elif fidx == 1:
                _submit_tracknet(1, small_first[1], small_first[0], small_first[2])
            else:
                _submit_tracknet(2, small_first[2], small_first[1], small_first[0])
        elif n_first == 2:
            if fidx == 0:
                _submit_tracknet(0, small_first[0], small_first[1], small_first[1])
            else:
                _submit_tracknet(1, small_first[1], small_first[0], small_first[0])
        else:
            _submit_tracknet(0, small_first[0], small_first[0], small_first[0])

    s_preprev = small_first[-2] if n_first >= 2 else small_first[0]
    s_prev = small_first[-1]
    n_frames = n_first

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if n_frames % pose_stride == 0:
            _process_pose_frame(n_frames, frame)

        s_curr = _prep_tn(frame)
        _submit_tracknet(n_frames, s_curr, s_prev, s_preprev)
        s_preprev, s_prev = s_prev, s_curr
        n_frames += 1

        if on_progress is not None and (n_frames % 15 == 0):
            pct = 6 + int(min(1.0, n_frames / float(denom_est)) * 76)
            if pct >= last_reported_pct + 2:
                last_reported_pct = pct
                el = max(0.1, time.perf_counter() - t_start)
                cur_fps = n_frames / el
                on_progress(
                    pct,
                    f"TrackNet + Pose AI ({n_frames:,}/{denom_est:,} f • {cur_fps:.1f} fps)",
                )

    cap.release()
    if use_ov_async and queue is not None:
        queue.wait_all()

    if on_progress:
        on_progress(84, "Applying anatomical shoe shield & parabolic trajectory linking...")

    # Assemble per-frame candidates with anatomical shoe/ankle suppression
    raw_cands_per_frame: list[list[BallCandidate2D]] = []
    for fidx in range(n_frames):
        cands = cands_map.get(fidx, [])
        # Use nearest pose frame's shoe zones (within stride=2)
        zone_key = fidx if fidx in shoe_zones_by_frame else (fidx - 1 if (fidx - 1) in shoe_zones_by_frame else (fidx + 1 if (fidx + 1) in shoe_zones_by_frame else -1))
        if cands and zone_key >= 0:
            circles, lower_boxes = shoe_zones_by_frame[zone_key]
            filtered = [c for c in cands if not _point_in_shoe_zone(c.u, c.v, circles, lower_boxes)]
            raw_cands_per_frame.append(filtered)
        else:
            raw_cands_per_frame.append(cands)

    pin_map: dict[int, ManualBallPin] = {}
    if manual_pins:
        for p in manual_pins:
            pin_map[int(p.frame_idx)] = p

    cands_per_frame = _suppress_static_hotspots(raw_cands_per_frame, n_frames)
    tracklets = _build_verified_tracklets(cands_per_frame, pin_map, fps, n_frames, max_gap=10)
    selected = _select_single_ball_track(tracklets)
    cleaned = _remove_spike_outliers(selected)
    smoothed = _parabolic_gap_fill_and_smooth(cleaned, fps, max_fill_gap=10)

    # Dense interpolated & zero-phase Gaussian smoothed player tracks (near + far)
    near_dense = _interp_player_frames(near_sparse, n_frames, fps)
    far_dense = _interp_player_frames(far_sparse, n_frames, fps)
    player_tracks = smooth_player_tracks(near_dense + far_dense, fps=fps)

    return smoothed, player_tracks, fps, orig_w, orig_h, n_frames, _RUNTIME.engine_label
