from fastapi import APIRouter
import torch
from backend.app.config import APP_VERSION, DEFAULT_CHECKPOINT
from backend.app.services.inference_service import get_model_info

router = APIRouter()

@router.get("/api/health")
def health():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return {
        "status": "ok",
        "model_available": DEFAULT_CHECKPOINT.exists(),
        "checkpoint_available": DEFAULT_CHECKPOINT.exists(),
        "devices": devices,
        "app_version": APP_VERSION,
    }

@router.get("/api/model-info")
def model_info():
    info = get_model_info()
    info["d10_official_test"] = {
        "source": "experiments/segformer/d10_final_evaluation_20261124/test_metrics.json",
        "note": "Frozen official D10 independent test evaluation. Not computed from current uploaded image.",
        "n_samples": 432,
        "macro_dice": 0.6063342833945118,
        "macro_iou": 0.462152333316027,
        "pixel_accuracy": 0.8313472020932567,
        "per_class": {
            "Galaxy center or core": {"dice": 0.5126783762680193, "iou": 0.34469856257438657, "precision": 0.49858747462574105, "recall": 0.5275885848904764},
            "Galaxy bar": {"dice": 0.4316490911069874, "iou": 0.2752245539847529, "precision": 0.7997203219315896, "recall": 0.2955994412896205},
            "Galaxy arms": {"dice": 0.9015847979310356, "iou": 0.8208046051828899, "precision": 0.8354552048046353, "recall": 0.9790825581894385},
            "Star": {"dice": 0.5794248682720051, "iou": 0.40788161152207896, "precision": 0.4375696767001115, "recall": 0.8576777471314766},
        },
    }
    return info
