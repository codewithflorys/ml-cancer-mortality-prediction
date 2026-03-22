import os
import yaml
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from .data_preprocessing import load_data, clean_data, split_features_target
from .feature_engineering import feature_engineering_pipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config():
    path = os.path.join(BASE_DIR, "config", "config.yaml")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ])


def train():
    config = load_config()

    data_path = os.path.join(BASE_DIR, config["data_path"])
    target = config["target"]

    df = clean_data(load_data(data_path))
    df = feature_engineering_pipeline(df)

    X, y = split_features_target(df, target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["test_size"],
        random_state=config["random_state"]
    )

    processed_path = os.path.join(BASE_DIR, config["processed_data_path"])
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    pd.concat([X_test, y_test], axis=1).to_csv(processed_path, index=False)

    preprocessor = build_preprocessor(X)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(random_state=config["random_state"]),
        "GradientBoosting": GradientBoostingRegressor(random_state=config["random_state"]),
        "XGBoost": XGBRegressor(random_state=config["random_state"])
    }

    best_model = None
    best_score = -np.inf
    best_name = None

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)

        print(f"{name} -> R2: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")

        # select best model based on R2 score (regression performance metric)
        if r2 > best_score:
            best_model = pipeline
            best_score = r2
            best_name = name

    print(f"\nBest model: {best_name} (R2: {best_score:.4f})")

    model_path = os.path.join(BASE_DIR, "models", "model.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path)

    print("Model saved.")


if __name__ == "__main__":
    train()