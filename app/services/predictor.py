from datetime import datetime
from app.core.config import MODEL_NAME, VERSION
from app.services.model_loader import MODEL


def predict(features):

    prediction = MODEL.predict([features])[0]

    probability = MODEL.predict_proba([features])[0][1]

    return {
        "prediction": "Fraud" if prediction else "Not Fraud",
        "prediction_code": int(prediction),
       "fraud_probability": round(float(probability), 6),
        "model": MODEL_NAME,
        "version": VERSION,
        "timestamp": datetime.utcnow().isoformat()
    }