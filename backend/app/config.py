from __future__ import annotations

from pathlib import Path
import imageio_ffmpeg

# Workspace paths
BACKEND_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BACKEND_DIR / "models"
DATA_DIR = BACKEND_DIR / "data"
PROJECTS_DIR = DATA_DIR / "projects"
DB_PATH = DATA_DIR / "tennis.db"

# Ensure base directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

# Standard ITF Tennis Court Dimensions (meters)
# Coordinate System: Center-origin (0, 0, 0) at net center on ground (Z = 0)
# X: width [-5.485, +5.485], Y: length [-11.885, +11.885], Z: vertical up
COURT_LENGTH_M = 23.77
HALF_LENGTH_M = COURT_LENGTH_M / 2.0  # 11.885

DOUBLES_WIDTH_M = 10.97
HALF_DOUBLES_WIDTH_M = DOUBLES_WIDTH_M / 2.0  # 5.485

SINGLES_WIDTH_M = 8.23
HALF_SINGLES_WIDTH_M = SINGLES_WIDTH_M / 2.0  # 4.115

SERVICE_LINE_DIST_M = 6.40
NET_HEIGHT_CENTER_M = 0.914
NET_HEIGHT_POST_M = 1.07
NET_POST_OFFSET_X_M = HALF_DOUBLES_WIDTH_M + 0.914  # 6.399 m

GRAVITY_M_S2 = 9.81

# Max video upload size (500 MB)
MAX_UPLOAD_MB = 500
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


def get_ffmpeg_path() -> str:
    """Return path to the bundled static ffmpeg executable."""
    return imageio_ffmpeg.get_ffmpeg_exe()
