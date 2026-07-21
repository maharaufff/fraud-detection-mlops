import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from ml.preprocessing.preprocess import (
    load_dataset,
    split_features_target,
    split_dataset,
)

from ml.training.models import (
    logistic_regression,
    random_forest,
)


def evaluate(name, model, X_train, X_test, y_train, y_test):

    if name == "Logistic Regression":
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", model)
        ])
    else:
        pipeline = Pipeline([
            ("classifier", model)
        ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }


def main():

    df = load_dataset()

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    results = []

    results.append(
        evaluate(
            "Logistic Regression",
            logistic_regression(),
            X_train,
            X_test,
            y_train,
            y_test,
        )
    )

    results.append(
        evaluate(
            "Random Forest",
            random_forest(),
            X_train,
            X_test,
            y_train,
            y_test,
        )
    )

    comparison = pd.DataFrame(results)

    print("\n")
    print("=" * 70)
    print(comparison)
    print("=" * 70)

    comparison.to_csv(
        "reports/model_comparison.csv",
        index=False,
    )


if __name__ == "__main__":
    main()