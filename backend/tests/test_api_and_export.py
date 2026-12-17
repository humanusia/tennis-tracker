from __future__ import annotations

import time
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

from app.api.v1 import routes
from app.main import app
from app.storage.repository import Repository


def test_full_api_lifecycle_and_multipov_export(tmp_path: Path, monkeypatch) -> None:
    test_repo = Repository(
        db_path=tmp_path / "test.db",
        projects_dir=tmp_path / "projects",
    )
    monkeypatch.setattr(routes, "repo", test_repo)

    client = TestClient(app)

    # 1. Health check
    h_res = client.get("/api/v1/health")
    assert h_res.status_code == 200
    health = h_res.json()
    assert health["status"] == "ok"
    assert health["ffmpeg_available"] is True

    # 2. Generate demo project with auto-analysis
    d_res = client.post(
        "/api/v1/projects/demo",
        json={"title": "API Test Demo", "auto_analyze": True},
    )
    assert d_res.status_code == 200
    project = d_res.json()
    pid = project["id"]
    assert project["status"] == "ready"

    # 3. Fetch project detail
    detail_res = client.get(f"/api/v1/projects/{pid}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    analysis = detail["analysis"]
    assert analysis is not None
    assert len(analysis["shots"]) >= 5

    # 4. Update calibration manually
    corners = analysis["calibration"]["corners"]
    cal_res = client.put(
        f"/api/v1/projects/{pid}/calibration",
        json={"corners": corners, "recompute_physics": True},
    )
    assert cal_res.status_code == 200
    assert cal_res.json()["calibration"]["source"] == "manual"

    # 5. Manual shot override (type + speed km/h + is_winner)
    first_shot_id = analysis["shots"][0]["id"]
    upd_res = client.put(
        f"/api/v1/projects/{pid}/shots/{first_shot_id}",
        json={"shot_type": "serve", "speed_kmh": 177.5, "in_bounds": True, "is_winner": True},
    )
    assert upd_res.status_code == 200
    updated_shots = upd_res.json()["shots"]
    edited = next(s for s in updated_shots if s["id"] == first_shot_id)
    assert edited["shot_type"] == "serve"
    assert edited["speed_kmh"] == 177.5
    assert edited["is_winner"] is True
    assert edited["is_manual_override"] is True

    # 6. Manual ball pin correction
    sample_pt = analysis["ball_track"][10]
    pin_res = client.post(
        f"/api/v1/projects/{pid}/ball-pins",
        json={
            "frame_idx": sample_pt["frame_idx"],
            "u": sample_pt["u"] + 1.5,
            "v": sample_pt["v"] - 1.5,
            "recompute_physics": True,
        },
    )
    assert pin_res.status_code == 200
    assert len(pin_res.json()["manual_pins"]) == 1

    # 7. Multi-POV Video Export (9:16 Vertical Reel + Yellow Comet Trail + Winner 3D Robot Mannequin)
    exp_res = client.post(
        f"/api/v1/projects/{pid}/export?sync=true",
        json={
            "config": {
                "layout": "vertical_reel",
                "auto_trim_rallies": True,
                "enable_winner_mode": True,
                "playback_speed": 1.0,
                "resolution": "720p",
                "overlays": {
                    "trail_color_mode": "yellow",
                },
            }
        },
    )
    assert exp_res.status_code == 200
    job = exp_res.json()
    jid = job["id"]

    # Poll briefly if needed
    for _ in range(10):
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.3)
        job = client.get(f"/api/v1/exports/{jid}").json()

    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["download_url"] == f"/api/v1/exports/{jid}/download"

    # 8. Download and validate exported 9:16 MP4 (must include spliced 90-frame Winner 3D replay!)
    dl_res = client.get(job["download_url"])
    assert dl_res.status_code == 200
    out_mp4 = tmp_path / "exported_multipov.mp4"
    out_mp4.write_bytes(dl_res.content)

    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert (w, h) == (720, 1280)
    assert n_frames >= 150

    # 8b. Mode 2 ("seamless_fx"): 1 continuous scene in-video Winner FX without appended 120-frame cut!
    exp_seamless = client.post(
        f"/api/v1/projects/{pid}/export?sync=true",
        json={
            "config": {
                "layout": "broadcast_3panel",
                "auto_trim_rallies": True,
                "enable_winner_mode": True,
                "winner_presentation": "seamless_fx",
                "winner_style": "neon_broadcast",
                "playback_speed": 1.0,
                "resolution": "720p",
            }
        },
    )
    assert exp_seamless.status_code == 200
    job2 = exp_seamless.json()
    assert job2["status"] == "completed"
    dl2 = client.get(job2["download_url"])
    assert dl2.status_code == 200
    out_seamless = tmp_path / "exported_seamless.mp4"
    out_seamless.write_bytes(dl2.content)
    cap2 = cv2.VideoCapture(str(out_seamless))
    assert cap2.isOpened()
    w2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
    h2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames_seamless = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    cap2.release()
    assert (w2, h2) == (1280, 720)
    assert 40 <= n_frames_seamless < n_frames - 80

    # 9. Clean delete
    del_res = client.delete(f"/api/v1/projects/{pid}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_export_preserves_and_syncs_original_audio(tmp_path: Path) -> None:
    import subprocess
    from app.config import get_ffmpeg_path
    from app.cv.court_geometry import compute_calibration_from_corners
    from app.renderer.video_exporter import export_multipov_video
    from app.schemas.models import (
        BallPoint,
        CourtCorners,
        CourtPoint2D,
        ExportConfig,
        MatchStats,
        PlayerStatsSummary,
        ProjectAnalysis,
        ShotEvent,
    )

    ffmpeg_exe = get_ffmpeg_path()
    voiced_src = tmp_path / "voiced_source.mp4"
    gen = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-f", "lavfi",
            "-i", "color=c=navy:s=640x360:r=25:d=2.4",
            "-f", "lavfi",
            "-i", "sine=frequency=440:sample_rate=44100:duration=2.4",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ac", "2",
            "-shortest",
            str(voiced_src),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    assert gen.returncode == 0

    cal = compute_calibration_from_corners(
        CourtCorners(
            far_left=CourtPoint2D(x=180.0, y=90.0),
            far_right=CourtPoint2D(x=460.0, y=90.0),
            near_right=CourtPoint2D(x=560.0, y=320.0),
            near_left=CourtPoint2D(x=80.0, y=320.0),
        ),
        640,
        360,
        source="manual",
    )
    pts = [
        BallPoint(
            frame_idx=i,
            timestamp_s=i / 25.0,
            u=220.0 + i * 3.0,
            v=260.0 - i * 2.5,
            x_m=-1.5 + i * 0.06,
            y_m=-8.0 + i * 0.35,
            z_m=1.1,
            speed_kmh=124.0,
            confidence=0.95,
        )
        for i in range(15, 42)
    ]
    winner_shot = ShotEvent(
        id="shot_001",
        index=1,
        player="near",
        shot_type="forehand",
        spin="topspin",
        hit_frame=18,
        hit_time_s=18 / 25.0,
        hit_pos_m=(-1.2, -7.0, 1.1),
        bounce_frame=34,
        bounce_time_s=34 / 25.0,
        bounce_pos_m=(1.4, 7.5),
        end_frame=40,
        end_time_s=40 / 25.0,
        speed_kmh=124.0,
        net_clearance_m=0.65,
        peak_height_m=1.72,
        in_bounds=True,
        is_winner=True,
        confidence=0.95,
        trajectory_3d=pts,
    )
    analysis = ProjectAnalysis(
        project_id="audio_test",
        calibration=cal,
        ball_track=pts,
        player_tracks=[],
        shots=[winner_shot],
        rallies=[],
        stats=MatchStats(
            total_shots=1,
            total_rallies=1,
            active_play_s=1.0,
            total_duration_s=2.4,
            max_speed_kmh=124.0,
            avg_speed_kmh=124.0,
            in_count=1,
            out_count=0,
            near_player=PlayerStatsSummary(
                side="near", shot_count=1, avg_speed_kmh=124.0, max_speed_kmh=124.0, in_count=1, out_count=0
            ),
            far_player=PlayerStatsSummary(
                side="far", shot_count=0, avg_speed_kmh=0.0, max_speed_kmh=0.0, in_count=0, out_count=0
            ),
        ),
        analyzed_at="2026-12-16T00:00:00Z",
    )

    for mode in ("seamless_fx", "replay_cut"):
        out_mp4 = tmp_path / f"out_{mode}.mp4"
        export_multipov_video(
            source_video_path=voiced_src,
            output_mp4_path=out_mp4,
            analysis=analysis,
            config=ExportConfig(
                layout="broadcast_3panel",
                resolution="720p",
                enable_winner_mode=True,
                winner_presentation=mode,  # type: ignore[arg-type]
                winner_style="spider_verse",
            ),
        )
        probe = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(out_mp4), "-af", "volumedetect", "-f", "null", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=60,
        )
        assert probe.returncode == 0
        assert "Audio: aac" in probe.stderr
        assert "max_volume:" in probe.stderr
        for line in probe.stderr.splitlines():
            if "max_volume:" in line:
                max_db = float(line.split("max_volume:")[1].split("dB")[0].strip())
                assert max_db > -25.0, f"Expected audible original audio in {mode}, got {max_db} dB"
