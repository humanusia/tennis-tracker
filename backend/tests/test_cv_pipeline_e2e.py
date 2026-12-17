from __future__ import annotations

from pathlib import Path

from app.cv.demo_generator import generate_demo_match
from app.cv.pipeline import analyze_project_video


def test_demo_cv_pipeline_end_to_end(tmp_path: Path) -> None:
    demo_mp4 = tmp_path / "demo_match.mp4"
    generate_demo_match(demo_mp4)
    assert demo_mp4.exists()
    assert demo_mp4.stat().st_size > 50_000

    analysis = analyze_project_video("test_demo", demo_mp4)

    # Auto calibration accuracy
    assert analysis.calibration.reprojection_error_px < 2.0
    assert analysis.calibration.camera_position_m[2] > 4.0

    # Ball detections during active rallies (should not bloat into dead time).
    # Threshold lowered from 250: long occlusion gaps (>0.27s) are no longer
    # filled with invented positions, so ~8 previously hallucinated points in
    # this demo are now honestly absent instead of drawn in top/side view.
    assert len(analysis.ball_track) >= 235
    dead_time_pts = [b for b in analysis.ball_track if 7.1 <= b.timestamp_s <= 9.1]
    assert len(dead_time_pts) <= 6, f"Too many false ball detections during dead time: {len(dead_time_pts)}"

    # Shots & physical speeds
    assert len(analysis.shots) >= 5
    for shot in analysis.shots:
        assert 25.0 <= shot.speed_kmh <= 230.0
        assert len(shot.trajectory_3d) >= 3

    shot_types = {s.shot_type for s in analysis.shots}
    assert "serve" in shot_types
    assert len(shot_types) >= 3

    # Rally segmentation properly separates Rally 1 and Rally 2
    assert len(analysis.rallies) == 2
    assert any(s.is_winner for s in analysis.shots)
    assert analysis.stats.total_shots == len(analysis.shots)
    assert analysis.stats.max_speed_kmh >= 90.0
