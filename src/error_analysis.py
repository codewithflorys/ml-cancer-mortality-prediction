import os
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error

from .feature_engineering import feature_engineering_pipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    return joblib.load(os.path.join(BASE_DIR, "models", "model.pkl"))


def run_error_analysis():
    data_path = os.path.join(BASE_DIR, "data", "processed", "test_data.csv")
    df = pd.read_csv(data_path)

    target = "target_deathrate"

    X = df.drop(columns=[target])
    y_true = df[target]

    model = load_model()

    X = feature_engineering_pipeline(X)

    expected_cols = model.named_steps["preprocessor"].feature_names_in_

    for col in expected_cols:
        if col not in X.columns:
            X[col] = 0

    X = X[expected_cols]

    y_pred = model.predict(X)

    df["prediction"] = y_pred
    df["abs_error"] = np.abs(y_true - y_pred)

    print("\nMAE:", round(mean_absolute_error(y_true, y_pred), 4))

    sns.histplot(df["abs_error"], kde=True)
    plt.title("Error Distribution")
    plt.show()

    print("\nTop errors:")
    print(df.sort_values("abs_error", ascending=False).head()[["abs_error"]])

    print("\nCorrelation with error:")
    print(df.corr(numeric_only=True)["abs_error"].sort_values(ascending=False).head(10))


if __name__ == "__main__":
    run_error_analysis()