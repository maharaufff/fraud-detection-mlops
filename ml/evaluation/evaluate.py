import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from ml.config.settings import MODEL_DIR, MODEL_NAME
from ml.preprocessing.preprocess import (
    load_dataset,
    split_features_target,
    split_dataset,
)


def evaluate_model():
    """
    Load the trained model and evaluate it.
    """

    print("=" * 60)
    print("Evaluating Model")
    print("=" * 60)

    model = joblib.load(MODEL_DIR / MODEL_NAME)

    df = load_dataset()

    X, y = split_features_target(df)

    _, X_test, _, y_test = split_dataset(X, y)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nAccuracy :", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions))
    print("Recall   :", recall_score(y_test, predictions))
    print("F1 Score :", f1_score(y_test, predictions))
    print("ROC-AUC  :", roc_auc_score(y_test, probabilities))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report")
    print(classification_report(y_test, predictions))


if __name__ == "__main__":
    evaluate_model()