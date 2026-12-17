from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import DB_PATH, PROJECTS_DIR
from app.schemas.models import ExportJob, MatchStats, Project, ProjectAnalysis


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Repository:
    def __init__(self, db_path: Path = DB_PATH, projects_dir: Path = PROJECTS_DIR) -> None:
        self.db_path = db_path
        self.projects_dir = projects_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    fps REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    frame_count INTEGER NOT NULL,
                    duration_s REAL NOT NULL,
                    near_handedness TEXT NOT NULL,
                    far_handedness TEXT NOT NULL,
                    is_demo INTEGER NOT NULL,
                    stats_summary_json TEXT,
                    analysis_progress INTEGER NOT NULL DEFAULT 0,
                    analysis_stage TEXT
                )
                """
            )
            # Safe live migration for existing SQLite databases created before progress tracking
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(projects)").fetchall()
            }
            if "analysis_progress" not in existing_cols:
                conn.execute("ALTER TABLE projects ADD COLUMN analysis_progress INTEGER NOT NULL DEFAULT 0")
            if "analysis_stage" not in existing_cols:
                conn.execute("ALTER TABLE projects ADD COLUMN analysis_stage TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS export_jobs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL,
                    config_json TEXT NOT NULL,
                    output_filename TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def project_dir(self, project_id: str) -> Path:
        p = self.projects_dir / project_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def source_video_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "source.mp4"

    def thumbnail_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "thumbnail.jpg"

    def analysis_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "analysis.json"

    def exports_dir(self, project_id: str) -> Path:
        d = self.project_dir(project_id) / "exports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _row_to_project(self, row: sqlite3.Row) -> Project:
        stats = None
        if row["stats_summary_json"]:
            stats = MatchStats.model_validate_json(row["stats_summary_json"])
        pid = row["id"]
        status_val = row["status"]
        keys = row.keys()
        raw_prog = int(row["analysis_progress"]) if "analysis_progress" in keys and row["analysis_progress"] is not None else 0
        if status_val == "ready":
            raw_prog = 100
        stage_val = row["analysis_stage"] if "analysis_stage" in keys else None
        return Project(
            id=pid,
            title=row["title"],
            status=status_val,
            analysis_progress=raw_prog,
            analysis_stage=stage_val,
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            fps=row["fps"],
            width=row["width"],
            height=row["height"],
            frame_count=row["frame_count"],
            duration_s=row["duration_s"],
            near_handedness=row["near_handedness"],
            far_handedness=row["far_handedness"],
            is_demo=bool(row["is_demo"]),
            video_url=f"/api/v1/projects/{pid}/video",
            thumbnail_url=f"/api/v1/projects/{pid}/thumbnail",
            stats_summary=stats,
        )

    def _row_to_export(self, row: sqlite3.Row) -> ExportJob:
        from app.schemas.models import ExportConfig

        jid = row["id"]
        out_name = row["output_filename"]
        return ExportJob(
            id=jid,
            project_id=row["project_id"],
            status=row["status"],
            progress=row["progress"],
            config=ExportConfig.model_validate_json(row["config_json"]),
            output_filename=out_name,
            download_url=f"/api/v1/exports/{jid}/download" if out_name and row["status"] == "completed" else None,
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_project(self, project: Project) -> Project:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    id, title, status, error_message, created_at, updated_at,
                    fps, width, height, frame_count, duration_s,
                    near_handedness, far_handedness, is_demo, stats_summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project.id,
                    project.title,
                    project.status,
                    project.error_message,
                    project.created_at,
                    project.updated_at,
                    project.fps,
                    project.width,
                    project.height,
                    project.frame_count,
                    project.duration_s,
                    project.near_handedness,
                    project.far_handedness,
                    1 if project.is_demo else 0,
                    project.stats_summary.model_dump_json() if project.stats_summary else None,
                ),
            )
            conn.commit()
        return project

    def list_projects(self) -> list[Project]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
        return [self._row_to_project(r) for r in rows]

    def get_project(self, project_id: str) -> Optional[Project]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return self._row_to_project(row) if row else None

    def update_project_status(
        self,
        project_id: str,
        status: str,
        error_message: Optional[str] = None,
        stats_summary: Optional[MatchStats] = None,
        analysis_progress: Optional[int] = None,
        analysis_stage: Optional[str] = None,
    ) -> None:
        prog = analysis_progress
        if prog is None:
            prog = 100 if status == "ready" else (0 if status in ("uploaded", "analyzing") else None)
        with self._connect() as conn:
            if stats_summary is not None:
                conn.execute(
                    """
                    UPDATE projects
                    SET status = ?, error_message = ?, updated_at = ?, stats_summary_json = ?,
                        analysis_progress = COALESCE(?, analysis_progress),
                        analysis_stage = ?
                    WHERE id = ?
                    """,
                    (
                        status,
                        error_message,
                        utc_now_iso(),
                        stats_summary.model_dump_json(),
                        prog,
                        analysis_stage,
                        project_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE projects
                    SET status = ?, error_message = ?, updated_at = ?,
                        analysis_progress = COALESCE(?, analysis_progress),
                        analysis_stage = COALESCE(?, analysis_stage)
                    WHERE id = ?
                    """,
                    (status, error_message, utc_now_iso(), prog, analysis_stage, project_id),
                )
            conn.commit()

    def update_analysis_progress(self, project_id: str, progress: int, stage: str) -> None:
        clamped = max(0, min(99, int(progress)))
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE projects
                SET analysis_progress = ?, analysis_stage = ?, updated_at = ?
                WHERE id = ? AND status = 'analyzing'
                """,
                (clamped, stage, utc_now_iso(), project_id),
            )
            conn.commit()

    def delete_project(self, project_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            conn.execute("DELETE FROM export_jobs WHERE project_id = ?", (project_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        pdir = self.projects_dir / project_id
        if pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        return deleted

    def save_analysis(self, analysis: ProjectAnalysis) -> None:
        apath = self.analysis_path(analysis.project_id)
        apath.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
        self.update_project_status(
            analysis.project_id,
            status="ready",
            error_message=None,
            stats_summary=analysis.stats,
            analysis_progress=100,
            analysis_stage="Analysis complete",
        )

    def load_analysis(self, project_id: str) -> Optional[ProjectAnalysis]:
        apath = self.analysis_path(project_id)
        if not apath.exists():
            return None
        return ProjectAnalysis.model_validate_json(apath.read_text(encoding="utf-8"))

    def create_export_job(self, job: ExportJob) -> ExportJob:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO export_jobs (
                    id, project_id, status, progress, config_json,
                    output_filename, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.project_id,
                    job.status,
                    job.progress,
                    job.config.model_dump_json(),
                    job.output_filename,
                    job.error_message,
                    job.created_at,
                    job.updated_at,
                ),
            )
            conn.commit()
        return job

    def update_export_job(
        self,
        job_id: str,
        status: str,
        progress: int,
        output_filename: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE export_jobs
                SET status = ?, progress = ?, output_filename = COALESCE(?, output_filename),
                    error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, progress, output_filename, error_message, utc_now_iso(), job_id),
            )
            conn.commit()

    def get_export_job(self, job_id: str) -> Optional[ExportJob]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM export_jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_export(row) if row else None

    def list_exports_for_project(self, project_id: str) -> list[ExportJob]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM export_jobs WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        return [self._row_to_export(r) for r in rows]
