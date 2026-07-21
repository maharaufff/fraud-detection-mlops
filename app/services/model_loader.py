import joblib

from ml.config.settings import MODEL_DIR

MODEL = joblib.load(
    MODEL_DIR / "best_model.joblib"
)