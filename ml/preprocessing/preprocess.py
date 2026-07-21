import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml.config.settings import DATA_PATH


def load_dataset():
    """
    Load the credit card fraud dataset.
    """
    return pd.read_csv(DATA_PATH)


def split_features_target(df):
    """
    Separate features and target variable.
    """
    X = df.drop("Class", axis=1)
    y = df["Class"]

    return X, y


def split_dataset(X, y):
    """
    Split dataset into training and testing sets.
    """

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )


def scale_features(X_train, X_test):
    """
    Standardize feature values.
    """

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":

    print("=" * 60)
    print("Loading Dataset...")
    print("=" * 60)

    df = load_dataset()

    print(df.shape)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train,
        X_test
    )

    print("\nTraining Samples :", len(X_train))
    print("Testing Samples  :", len(X_test))

    print("\nPipeline Completed Successfully!")