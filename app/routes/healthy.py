from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/model", tags=["health"])

@router.get("/health")
def health():

    model_exists = Path(
        "app/models/reports/best_model.json"
    ).exists()

    return {
        "status": "healthy",
        "model_loaded": model_exists
    }