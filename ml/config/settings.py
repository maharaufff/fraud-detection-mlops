from pathlib import Path

# Project Root Directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Dataset Path
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"

# Model Save Directory
MODEL_DIR = BASE_DIR / "ml" / "artifacts"

# Saved Model Name
MODEL_NAME = "fraud_detection_model.joblib"