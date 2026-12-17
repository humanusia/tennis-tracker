from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional

import cv2
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from app.config import GRAVITY_M_S2, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, get_ffmpeg_path
from app.cv.court_geometry import compute_calibration_from_corners
from app.cv.demo_generator import generate_demo_match
from app.cv.pipeline import (
    analyze_project_video,
    auto_calibrate_frame,
    extract_video_metadata,
    recompute_physics_from_analysis,
    recompute_summary_after_shot_edits,
)
from app.renderer.video_exporter import export_multipov_video
from app.schemas.models import (
    AutoCalibrateRequest,
    BallPinRequest,
    BallPoint,
    CalibrationUpdateRequest,
    CourtCalibration,
    DemoCreateRequest,
    ExportJob,
    ExportRequest,
    Handedness,
    ManualBallPin,
    Project,
    ProjectAnalysis,
    ProjectDetailResponse,
    ShotCreateRequest,
    ShotEvent,
    ShotUpdateRequest,
)
from app.storage.repository import Repository, utc_now_iso

router = APIRouter(prefix="/api/v1")
repo = Repository()


def _transcode_to_h264_mp4(raw_path: Path, target_mp4: Path) -> None:
    ffmpeg_exe = get_ffmpeg_path()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(raw_path),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "21",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(target_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg transcode error: {res.stderr.decode(errors='ignore')}")


def _run_analysis_task(project_id: str) -> None:
    project = repo.get_project(project_id)
    if project is None:
        return
    try:
        video_path = repo.source_video_path(project_id)
        existing = repo.load_analysis(project_id)
        cal = existing.calibration if existing else None
        pins = existing.manual_pins if existing else None
        analysis = analyze_project_video(
            project_id=project_id,
            video_path=video_path,
            calibration=cal,
            near_handedness=project.near_handedness,
            far_handedness=project.far_handedness,
            manual_pins=pins,
            on_progress=lambda pct, stage: repo.update_analysis_progress(project_id, pct, stage),
        )
        repo.save_analysis(analysis)
    except Exception as exc:  # noqa: BLE001
        repo.update_project_status(project_id, status="error", error_message=str(exc))


def _run_export_task(job_id: str, project_id: str) -> None:
    job = repo.get_export_job(job_id)
    project = repo.get_project(project_id)
    analysis = repo.load_analysis(project_id)
    if job is None or analysis is None or project is None:
        repo.update_export_job(job_id, status="failed", progress=0, error_message="Missing project or analysis")
        return

    out_name = f"courtvision_{project_id}_{job_id}.mp4"
    out_path = repo.exports_dir(project_id) / out_name
    try:
        repo.update_export_job(job_id, status="rendering", progress=2)
        export_multipov_video(
            source_video_path=repo.source_video_path(project_id),
            output_mp4_path=out_path,
            analysis=analysis,
            config=job.config,
            on_progress=lambda pct: repo.update_export_job(
                job_id, status="rendering", progress=pct
            ),
            near_handedness=project.near_handedness,
            far_handedness=project.far_handedness,
        )
        repo.update_export_job(
            job_id,
            status="completed",
            progress=100,
            output_filename=out_name,
        )
    except Exception as exc:  # noqa: BLE001
        repo.update_export_job(
            job_id, status="failed", progress=0, error_message=str(exc)
        )


@router.get("/health")
def health_check() -> dict[str, object]:
    from app.cv.neural_tracker import get_neural_engine_status

    ffmpeg_path = get_ffmpeg_path()
    return {
        "status": "ok",
        "ffmpeg_available": Path(ffmpeg_path).exists(),
        "ffmpeg_path": ffmpeg_path,
        "opencv_version": cv2.__version__,
        "max_upload_mb": MAX_UPLOAD_MB,
        "neural_engine": get_neural_engine_status(),
    }


@router.get("/projects", response_model=list[Project])
def list_projects() -> list[Project]:
    return repo.list_projects()


@router.post("/projects/upload", response_model=Project)
def upload_project_video(
    file: UploadFile = File(...),
    title: str = Form("Tennis Session"),
    near_handedness: Handedness = Form("right"),
    far_handedness: Handedness = Form("right"),
) -> Project:
    pid = uuid.uuid4().hex[:10]
    pdir = repo.project_dir(pid)
    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    raw_path = pdir / f"upload_raw{ext}"
    target_mp4 = repo.source_video_path(pid)

    try:
        # Stream uploaded file to disk in 2MB chunks, enforcing 500 MB max size without RAM bloat
        total_bytes = 0
        chunk_size = 2 * 1024 * 1024
        with raw_path.open("wb") as f:
            while True:
                chunk = file.file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File terlalu besar ({total_bytes / (1024 * 1024):.1f} MB). Batas maksimal upload adalah {MAX_UPLOAD_MB} MB.",
                    )
                f.write(chunk)
        file.file.close()

        if ext != ".mp4":
            _transcode_to_h264_mp4(raw_path, target_mp4)
            raw_path.unlink(missing_ok=True)
        else:
            # Verify readable by OpenCV; transcode if needed (e.g. HEVC/corrupt header)
            cap = cv2.VideoCapture(str(raw_path))
            ok = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 0
            cap.release()
            if ok:
                shutil.move(str(raw_path), str(target_mp4))
            else:
                _transcode_to_h264_mp4(raw_path, target_mp4)
                raw_path.unlink(missing_ok=True)

        fps, width, height, frame_count, duration_s = extract_video_metadata(
            target_mp4, thumbnail_out=repo.thumbnail_path(pid)
        )
    except HTTPException:
        try:
            file.file.close()
        except Exception:
            pass
        shutil.rmtree(pdir, ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001
        try:
            file.file.close()
        except Exception:
            pass
        shutil.rmtree(pdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported video: {exc}") from exc

    now = utc_now_iso()
    project = Project(
        id=pid,
        title=title.strip() or "Tennis Session",
        status="uploaded",
        created_at=now,
        updated_at=now,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        duration_s=duration_s,
        near_handedness=near_handedness,
        far_handedness=far_handedness,
        is_demo=False,
        video_url=f"/api/v1/projects/{pid}/video",
        thumbnail_url=f"/api/v1/projects/{pid}/thumbnail",
    )
    return repo.create_project(project)


@router.post("/projects/demo", response_model=Project)
def create_demo_project(payload: DemoCreateRequest) -> Project:
    pid = f"demo_{uuid.uuid4().hex[:8]}"
    video_path = repo.source_video_path(pid)
    _, _gt_corners = generate_demo_match(video_path)
    fps, width, height, frame_count, duration_s = extract_video_metadata(
        video_path, thumbnail_out=repo.thumbnail_path(pid)
    )
    now = utc_now_iso()
    project = Project(
        id=pid,
        title=payload.title,
        status="analyzing" if payload.auto_analyze else "uploaded",
        created_at=now,
        updated_at=now,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        duration_s=duration_s,
        near_handedness=payload.near_handedness,
        far_handedness=payload.far_handedness,
        is_demo=True,
        video_url=f"/api/v1/projects/{pid}/video",
        thumbnail_url=f"/api/v1/projects/{pid}/thumbnail",
    )
    repo.create_project(project)

    if payload.auto_analyze:
        analysis = analyze_project_video(
            project_id=pid,
            video_path=video_path,
            near_handedness=payload.near_handedness,
            far_handedness=payload.far_handedness,
        )
        repo.save_analysis(analysis)
        updated = repo.get_project(pid)
        if updated is not None:
            return updated

    return project


@router.get("/projects/{project_id}", response_model=ProjectDetailResponse)
def get_project_detail(project_id: str) -> ProjectDetailResponse:
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    analysis = repo.load_analysis(project_id)
    return ProjectDetailResponse(project=project, analysis=analysis)


@router.delete("/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, bool]:
    deleted = repo.delete_project(project_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted": True}


@router.get("/projects/{project_id}/video")
def stream_project_video(project_id: str) -> FileResponse:
    vpath = repo.source_video_path(project_id)
    if not vpath.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(path=str(vpath), media_type="video/mp4", filename=f"{project_id}.mp4")


@router.get("/projects/{project_id}/thumbnail")
def get_project_thumbnail(project_id: str) -> FileResponse:
    tpath = repo.thumbnail_path(project_id)
    if not tpath.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(path=str(tpath), media_type="image/jpeg")


@router.post("/projects/{project_id}/analyze", response_model=ProjectDetailResponse)
def analyze_project(
    project_id: str,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False),
) -> ProjectDetailResponse:
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    repo.update_project_status(
        project_id,
        status="analyzing",
        error_message=None,
        analysis_progress=1,
        analysis_stage="Initializing CV pipeline...",
    )

    if sync:
        _run_analysis_task(project_id)
    else:
        background_tasks.add_task(_run_analysis_task, project_id)

    proj = repo.get_project(project_id)
    assert proj is not None
    return ProjectDetailResponse(project=proj, analysis=repo.load_analysis(project_id))


@router.post("/projects/{project_id}/auto-calibrate", response_model=CourtCalibration)
def auto_calibrate_project(
    project_id: str,
    payload: Optional[AutoCalibrateRequest] = None,
) -> CourtCalibration:
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    frame_idx = payload.frame_idx if payload else 0
    return auto_calibrate_frame(repo.source_video_path(project_id), frame_idx=frame_idx)


@router.put("/projects/{project_id}/calibration", response_model=ProjectAnalysis)
def update_calibration(project_id: str, payload: CalibrationUpdateRequest) -> ProjectAnalysis:
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    cal = compute_calibration_from_corners(
        payload.corners,
        frame_width=project.width,
        frame_height=project.height,
        source="manual",
        confidence=0.99,
    )
    analysis = repo.load_analysis(project_id)
    if analysis is None:
        analysis = analyze_project_video(
            project_id=project_id,
            video_path=repo.source_video_path(project_id),
            calibration=cal,
            near_handedness=project.near_handedness,
            far_handedness=project.far_handedness,
        )
    else:
        analysis.calibration = cal
        if payload.recompute_physics and analysis.ball_track:
            analysis = recompute_physics_from_analysis(
                analysis,
                fps=project.fps,
                duration_s=project.duration_s,
                near_handedness=project.near_handedness,
                far_handedness=project.far_handedness,
            )
    repo.save_analysis(analysis)
    return analysis


@router.put("/projects/{project_id}/shots/{shot_id}", response_model=ProjectAnalysis)
def update_shot(project_id: str, shot_id: str, payload: ShotUpdateRequest) -> ProjectAnalysis:
    project = repo.get_project(project_id)
    analysis = repo.load_analysis(project_id)
    if project is None or analysis is None:
        raise HTTPException(status_code=404, detail="Project or analysis not found")

    target: Optional[ShotEvent] = next((s for s in analysis.shots if s.id == shot_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Shot not found")

    if payload.shot_type is not None:
        target.shot_type = payload.shot_type
    if payload.speed_kmh is not None:
        target.speed_kmh = round(payload.speed_kmh, 1)
    if payload.player is not None:
        target.player = payload.player
    if payload.spin is not None:
        target.spin = payload.spin
    if payload.in_bounds is not None:
        target.in_bounds = payload.in_bounds
    if payload.is_winner is not None:
        target.is_winner = payload.is_winner
    if payload.bounce_pos_m is not None:
        target.bounce_pos_m = payload.bounce_pos_m
    target.is_manual_override = True

    analysis = recompute_summary_after_shot_edits(analysis, duration_s=project.duration_s)
    repo.save_analysis(analysis)
    return analysis


@router.post("/projects/{project_id}/shots", response_model=ProjectAnalysis)
def create_shot(project_id: str, payload: ShotCreateRequest) -> ProjectAnalysis:
    project = repo.get_project(project_id)
    analysis = repo.load_analysis(project_id)
    if project is None or analysis is None:
        raise HTTPException(status_code=404, detail="Project or analysis not found")

    fps = project.fps or 30.0
    h_f = max(0, min(project.frame_count - 1, payload.hit_frame))
    e_f = max(h_f + 1, min(project.frame_count - 1, payload.end_frame))
    b_f = payload.bounce_frame
    if b_f is not None and not (h_f < b_f <= e_f):
        b_f = None

    traj = [b for b in analysis.ball_track if h_f <= b.frame_idx <= e_f]
    if not traj:
        # Synthesize minimal 3D arc so Top-View & Side-View still display this manual shot
        y_start = -10.5 if payload.player == "near" else 10.5
        y_end = 9.0 if payload.player == "near" else -9.0
        n_pts = max(4, e_f - h_f + 1)
        for k in range(n_pts):
            alpha = k / float(n_pts - 1)
            fidx = h_f + int(round(alpha * (e_f - h_f)))
            z_m = max(0.05, 1.0 + 1.4 * 4.0 * alpha * (1.0 - alpha) - 0.5 * GRAVITY_M_S2 * 0.01)
            traj.append(
                BallPoint(
                    frame_idx=fidx,
                    timestamp_s=round(fidx / fps, 3),
                    u=project.width * 0.5,
                    v=project.height * 0.5,
                    x_m=0.0,
                    y_m=round(y_start + alpha * (y_end - y_start), 3),
                    z_m=round(z_m, 3),
                    speed_kmh=payload.speed_kmh,
                    confidence=0.8,
                    is_interpolated=True,
                )
            )

    new_id = f"shot_m_{uuid.uuid4().hex[:6]}"
    new_shot = ShotEvent(
        id=new_id,
        index=len(analysis.shots) + 1,
        hit_frame=h_f,
        hit_time_s=round(h_f / fps, 3),
        bounce_frame=b_f,
        bounce_time_s=round(b_f / fps, 3) if b_f is not None else None,
        end_frame=e_f,
        end_time_s=round(e_f / fps, 3),
        player=payload.player,
        shot_type=payload.shot_type,
        spin=payload.spin,
        speed_kmh=round(payload.speed_kmh, 1),
        peak_height_m=round(max(p.z_m for p in traj), 2),
        net_clearance_m=0.65,
        hit_pos_m=(traj[0].x_m, traj[0].y_m, traj[0].z_m),
        bounce_pos_m=payload.bounce_pos_m,
        in_bounds=payload.in_bounds,
        confidence=1.0,
        is_manual_override=True,
        is_winner=payload.is_winner,
        trajectory_3d=traj,
    )
    analysis.shots.append(new_shot)
    analysis = recompute_summary_after_shot_edits(analysis, duration_s=project.duration_s)
    repo.save_analysis(analysis)
    return analysis


@router.delete("/projects/{project_id}/shots/{shot_id}", response_model=ProjectAnalysis)
def delete_shot(project_id: str, shot_id: str) -> ProjectAnalysis:
    project = repo.get_project(project_id)
    analysis = repo.load_analysis(project_id)
    if project is None or analysis is None:
        raise HTTPException(status_code=404, detail="Project or analysis not found")

    before = len(analysis.shots)
    analysis.shots = [s for s in analysis.shots if s.id != shot_id]
    if len(analysis.shots) == before:
        raise HTTPException(status_code=404, detail="Shot not found")

    analysis = recompute_summary_after_shot_edits(analysis, duration_s=project.duration_s)
    repo.save_analysis(analysis)
    return analysis


@router.post("/projects/{project_id}/ball-pins", response_model=ProjectAnalysis)
def pin_ball_point(project_id: str, payload: BallPinRequest) -> ProjectAnalysis:
    project = repo.get_project(project_id)
    analysis = repo.load_analysis(project_id)
    if project is None or analysis is None:
        raise HTTPException(status_code=404, detail="Project or analysis not found")

    analysis.manual_pins = [p for p in analysis.manual_pins if p.frame_idx != payload.frame_idx]
    analysis.manual_pins.append(
        ManualBallPin(frame_idx=payload.frame_idx, u=payload.u, v=payload.v)
    )
    analysis.manual_pins.sort(key=lambda p: p.frame_idx)

    if payload.recompute_physics:
        analysis = recompute_physics_from_analysis(
            analysis,
            fps=project.fps,
            duration_s=project.duration_s,
            near_handedness=project.near_handedness,
            far_handedness=project.far_handedness,
        )
    repo.save_analysis(analysis)
    return analysis


@router.post("/projects/{project_id}/export", response_model=ExportJob)
def start_export_job(
    project_id: str,
    payload: ExportRequest,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False),
) -> ExportJob:
    project = repo.get_project(project_id)
    analysis = repo.load_analysis(project_id)
    if project is None or analysis is None:
        raise HTTPException(status_code=404, detail="Project or analysis not found")

    jid = uuid.uuid4().hex[:10]
    now = utc_now_iso()
    job = ExportJob(
        id=jid,
        project_id=project_id,
        status="queued",
        progress=0,
        config=payload.config,
        created_at=now,
        updated_at=now,
    )
    repo.create_export_job(job)

    if sync:
        _run_export_task(jid, project_id)
    else:
        background_tasks.add_task(_run_export_task, jid, project_id)

    updated = repo.get_export_job(jid)
    assert updated is not None
    return updated


@router.get("/projects/{project_id}/exports", response_model=list[ExportJob])
def list_project_exports(project_id: str) -> list[ExportJob]:
    return repo.list_exports_for_project(project_id)


@router.get("/exports/{job_id}", response_model=ExportJob)
def get_export_status(job_id: str) -> ExportJob:
    job = repo.get_export_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Export job not found")
    return job


@router.get("/exports/{job_id}/download")
def download_export(job_id: str) -> FileResponse:
    job = repo.get_export_job(job_id)
    if job is None or job.status != "completed" or not job.output_filename:
        raise HTTPException(status_code=404, detail="Exported video not ready")
    fpath = repo.exports_dir(job.project_id) / job.output_filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Export file missing on disk")
    return FileResponse(path=str(fpath), media_type="video/mp4", filename=job.output_filename)
