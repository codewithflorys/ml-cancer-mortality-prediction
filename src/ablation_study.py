import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBRegressor

from .data_preprocessing import load_data, clean_data, split_features_target
from .feature_engineering import feature_engineering_pipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ])


def evaluate_model(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred)
    }


def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", XGBRegressor(random_state=42))
    ])

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return evaluate_model(y_test, preds)


def print_results(name, results):
    print(f"\n{name}")
    for k, v in results.items():
        print(f"{k}: {round(v, 4)}")


def run_ablation():
    data_path = os.path.join(BASE_DIR, "data", "raw", "cancer_regression.csv")

    df = clean_data(load_data(data_path))
    target = "target_deathrate"

    # Raw features
    X_raw, y = split_features_target(df, target)
    results_raw = train_and_evaluate(X_raw, y)

    # With feature engineering
    df_fe = feature_engineering_pipeline(df.copy())
    X_fe, y = split_features_target(df_fe, target)
    results_fe = train_and_evaluate(X_fe, y)

    print("\nAblation study results")
    print_results("Raw features", results_raw)
    print_results("With feature engineering", results_fe)


if __name__ == "__main__":
    run_ablation()