# CourtVision Studio — Clean-Room SwingVision Architecture & Multi-POV Video Editor

> **Provenance Notice:** This architecture is a **clean-room engineering reconstruction** based on published computer-vision geometry, sports ballistics, and publicly documented tennis analytics workflows. No proprietary SwingVision binary, IPA, or source artifact was inspected or decompiled.

---

## 1. High-Level System Overview

CourtVision Studio replicates the core workflow of single-camera AI tennis analysis apps (like SwingVision) and extends it with a synchronized **Multi-POV Broadcast Video Editor** featuring live **Top-View Court**, **Side-View Elevation**, **Shot Type Classification**, **Ball Speed (km/h)**, **Manual Overrides**, and **H.264 MP4 Export**.

```
+-----------------------------------------------------------------------------------+
|                        CLIENT LAYER (Web Now / Mobile Future)                     |
|  Next.js 15 Studio (React 19 + Canvas Multi-POV + Timeline + Calibration UI)      |
|  Future: Flutter / React Native / iOS Swift (consumes packages/shared-schema)     |
+-----------------------------------------+-----------------------------------------+
                                          | REST + JSON (/api/v1) + MP4 Range Stream
+-----------------------------------------v-----------------------------------------+
|                           FASTAPI API GATEWAY (/api/v1)                           |
|  Projects CRUD | Video Stream | Analysis Trigger | Manual Overrides | Export Jobs |
+-----------------------------------------+-----------------------------------------+
                                          |
          +-------------------------------+-------------------------------+
          |                                                               |
+---------v-----------------------+                       +---------------v---------+
|     CV & 3D PHYSICS ENGINE      |                       |  MULTI-POV COMPOSITOR   |
| 1. Court Homography & 3D PnP    |                       | 1. Top-View Renderer    |
| 2. Temporal + HSV Ball Tracker  |                       | 2. Side-View Renderer   |
| 3. Changepoint (Hit / Bounce)   |                       | 3. Broadcast HUD/AR     |
| 4. 3D Ray-Gravity Least-Squares |                       | 4. 5 Layout Compositors |
| 5. Player & Shot Classifier     |                       | 5. FFmpeg H.264 Pipe    |
| 6. Rally / Dead-Time Segmenter  |                       +-------------------------+
+---------------------------------+
```

---

## 2. Clean-Room Subsystem Breakdown

### 2.1 Video Ingest & Browser Normalization
- Accepts MP4/MOV/WebM uploads (or generates a calibrated synthetic 3D demo match).
- Extracts stream metadata (`fps`, `width`, `height`, `frame_count`, `duration_s`) and first-frame JPEG thumbnail.
- Serves video over HTTP with range-seeking support (`FileResponse`) so frame-by-frame HTML5 scrubbing is exact.

### 2.2 Court Calibration (Homography + 3D PnP)
- **ITF Standard Court Coordinate Frame:** Origin `(0, 0, 0)` at the center of the net on the court surface (`Z = 0`):
  - `X` axis: across court width (`[-5.485, +5.485] m` doubles, `[-4.115, +4.115] m` singles).
  - `Y` axis: along court length (`[-11.885, +11.885] m` baselines, `±6.40 m` service lines).
  - `Z` axis: vertical height (`0 m` ground, `0.914 m` net center, `1.07 m` net posts).
- **4-Corner Calibration (`far_left`, `far_right`, `near_right`, `near_left`):**
  - Computes planar homography `H_img_to_court` (`cv2.findHomography`).
  - Estimates intrinsics `K` and runs `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE)` to resolve the planar pose ambiguity cleanly, always choosing the physical camera pose above the court (`C_z > 0`) behind the near baseline (`C_y < 0` when near baseline spans the bottom half of the image).
- **Auto-Detection + Manual Drag Handles:**
  - OpenCV white-line + court-mask Hough line clustering estimates corners automatically, with a perspective trapezoid fallback.
  - Users can drag the 4 handles directly over the video frame to lock sub-pixel accuracy and immediately trigger 3D re-solving.

### 2.3 Ball Detection & Tracking
- **Candidate Detection:** Combines 3-frame temporal motion differencing (`|I_t - I_{t-1}| ∧ |I_t - I_{t+1}|`) with optic-yellow HSV saliency (`H ∈ [20, 56]`) and brightness-streak fallback, gated by depth-aware contour area and court frustum bounds.
- **Arc-Preserving Tracking:** Constant-velocity/acceleration Kalman filter with multi-frame re-acquisition across short occlusions. Trajectory smoothing is applied *strictly inside continuous flight arcs* (never across impact or bounce corners).
- **Manual Ball Pinning:** Users can click any video frame to pin exact `(u, v)` coordinates with confidence `1.0`, re-anchoring the 3D solver.

### 2.4 3D Trajectory, Speed (km/h), Net Clearance & Spin Solver
- **Changepoint Detection:** Segments the 2D track into discrete shots using court-space direction reversals (`vy` flips sign) and downward-to-upward `dv/dt` bounce vertices.
- **Linear Least-Squares Ray-Gravity Solver:**
  - Models ballistic flight as:
    `P(τ) = [x0 + vx*τ, y0 + vy*τ, z0 + vz*τ - 0.5 * g * τ²]` (`g = 9.81 m/s²`).
  - For each frame ray `(C, d_i)` from `image_point_to_ray(u_i, v_i)`, enforces `(P(τ_i) - C) × d_i = 0` (2 independent linear equations per observation) plus optional ground constraint `Z(τ_bounce) = 0` at the detected bounce frame.
  - Solves `[x0, y0, z0, vx, vy, vz]` via regularized least squares, yielding true 3D launch speed (`km/h`), peak height (`m`), net clearance (`m` above `0.914 m` at `Y = 0`), bounce `(X, Y)` coordinates, and `in_bounds` line-calling.
  - Estimates spin (`topspin` / `flat` / `slice` / `kick`) from vertical acceleration residuals when sufficient observations exist.

### 2.5 Player Tracking & Shot Classification
- Tracks `near` (`Y < 0`) and `far` (`Y > 0`) players via `MOG2` foreground segmentation mapped to court coordinates via `H_img_to_court` (behind an abstract `PlayerDetector` interface for future YOLO-Pose / CoreML upgrades).
- Classifies `serve`, `overhead`, `volley`, `slice`, `forehand`, and `backhand` using impact position `(X, Y, Z)`, pre-hit bounce presence, rally state, spin, and relative contact side vs player position + handedness.

### 2.6 Auto Rally / Dead-Time Segmentation & Analytics
- Merges shots separated by `< 2.6 s` into active `RallySegment` intervals (with pre/post roll padding) so dead time between points can be skipped during preview or auto-trimmed on export.
- Computes match metrics: max/average `km/h`, shot type breakdown, in/out rate, and near vs far comparisons.

### 2.7 Multi-POV Broadcast Video Compositor & Exporter
- Renders synchronized panels frame-by-frame:
  - **Main POV:** Source footage + AR court wireframe, glowing ball trail, bounce circles, player boxes.
  - **Top-View Court POV:** Scaled 2D overhead ITF court showing real-time ball position, shot-colored trail, bounce In/Out markers, and player movement.
  - **Side-View Elevation POV:** Longitudinal court cross-section (`Y ∈ [-15, +15] m`, `Z ∈ [0, 5.2] m`) with centered `0.914 m` net, parabolic `Z(t)` height arc, peak height, and net clearance callouts.
  - **Telemetry HUD:** Shot type pill, large speed readout (`km/h`), spin tag, and line-call badge.
- Supports 5 layouts (`broadcast_3panel`, `pip_overlay`, `split_analytical`, `dual_tactical`, `vertical_reel`) and encodes H.264 MP4 (`libx264`, `yuv420p`, `+faststart`) via bundled `ffmpeg`.

---

## 3. API-First & Mobile Expansion Roadmap

1. **Canonical Contract (`packages/shared-schema/types.ts` ↔ `backend/app/schemas/models.py`):** Both Web and future mobile apps consume identical JSON payloads from `/api/v1`.
2. **Storage & Queue Evolution:** Local SQLite + filesystem (`backend/data/`) sits behind `Repository` so it can swap cleanly to PostgreSQL + S3/R2 + Celery/Redis workers without changing API routes.
3. **On-Device Mobile Inference Ready:** Mobile clients (iOS CoreML / Android TFLite / Flutter / React Native) can either upload video directly to `/api/v1/projects/upload` or run lightweight 2D detection on-device and submit pre-detected `BallPoint`s / `CourtCalibration` to re-run server-side 3D physics and Multi-POV rendering.
