from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config.settings import MODEL_DIR
from ml.preprocessing.preprocess import (
    load_dataset,
    split_features_target,
    split_dataset,
)
from ml.training.models import random_forest


def train_best_model():

    print("=" * 60)
    print("Training Production Model")
    print("=" * 60)

    df = load_dataset()

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    pipeline = Pipeline([
        ("classifier", random_forest())
    ])

    pipeline.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        pipeline,
        MODEL_DIR / "random_forest.joblib"
    )

    joblib.dump(
        pipeline,
        MODEL_DIR / "best_model.joblib"
    )

    print("\nProduction model saved successfully.")


if __name__ == "__main__":
    train_best_model()