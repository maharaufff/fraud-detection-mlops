from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def logistic_regression():
    """
    Returns a Logistic Regression model.
    """

    return LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )


def random_forest():
    """
    Returns a Random Forest model.
    """

    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )