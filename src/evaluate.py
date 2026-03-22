import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from .feature_engineering import feature_engineering_pipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    return joblib.load(os.path.join(BASE_DIR, "models", "model.pkl"))


def run_evaluation():
    data_path = os.path.join(BASE_DIR, "data", "processed", "test_data.csv")
    df = pd.read_csv(data_path)

    target = "target_deathrate"

    X = df.drop(columns=[target])
    y = df[target]

    model = load_model()

    X = feature_engineering_pipeline(X)

    expected_cols = model.named_steps["preprocessor"].feature_names_in_

    for col in expected_cols:
        if col not in X.columns:
            X[col] = 0

    X = X[expected_cols]

    preds = model.predict(X)

    # evaluate model performance using standard regression metrics
    print("\nEvaluation results")
    print("R2:", round(r2_score(y, preds), 4))
    print("RMSE:", round(np.sqrt(mean_squared_error(y, preds)), 4))
    print("MAE:", round(mean_absolute_error(y, preds), 4))

    residuals = y - preds

    plt.scatter(preds, residuals)
    plt.axhline(0)
    plt.title("Residual Plot")
    plt.show()

    sns.histplot(residuals, kde=True)
    plt.title("Residual Distribution")
    plt.show()


if __name__ == "__main__":
    run_evaluation()