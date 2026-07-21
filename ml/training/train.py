from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config.settings import MODEL_DIR, MODEL_NAME
from ml.preprocessing.preprocess import (
    load_dataset,
    split_features_target,
    split_dataset,
)


def train_model():
    """
    Train a Logistic Regression model using a Scikit-learn Pipeline.
    """

    print("=" * 60)
    print("Loading Dataset")
    print("=" * 60)

    df = load_dataset()

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    print("\nTraining model...")

    pipeline.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / MODEL_NAME

    joblib.dump(pipeline, model_path)

    print("\nModel Saved Successfully!")
    print(f"Location: {model_path}")

    return pipeline, X_test, y_test


if __name__ == "__main__":
    train_model()