from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
APP_NAME = "GALAXY LAB"
APP_VERSION = "1.0.0-d12.5"
DEFAULT_CHECKPOINT = ROOT / "experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt"
ANALYSIS_DIR = ROOT / "backend" / "app" / "storage" / "analyses"
MAX_UPLOAD_BYTES = int(os.getenv("GALAXY_LAB_MAX_UPLOAD_BYTES", 50 * 1024 * 1024))
ALLOWED_EXTENSIONS = {".fits", ".fit"}
ALLOWED_DOWNLOADS = {
    "predicted_mask.png", "overlay.png", "original_display.png", "four_panel.png",
    "prediction.npy", "class_probabilities.npy", "metadata.json", "class_statistics.csv"
}
FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
