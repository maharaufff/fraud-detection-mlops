from fastapi import APIRouter

from app.models.schemas import Transaction
from app.services.predictor import predict

router = APIRouter()


@router.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "Random Forest",
        "version": "1.0.0"
    }


@router.post("/predict")
def prediction(data: Transaction):

    return predict(list(data.model_dump().values()))