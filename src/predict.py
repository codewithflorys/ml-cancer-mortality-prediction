import os
import pandas as pd
import joblib

from .feature_engineering import feature_engineering_pipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    return joblib.load(os.path.join(BASE_DIR, "models", "model.pkl"))


def predict_from_csv(input_path):
    df = pd.read_csv(input_path)

    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            # keep original value if conversion is not applicable
            pass

    model = load_model()

    df_features = feature_engineering_pipeline(df)

    expected_cols = model.named_steps["preprocessor"].feature_names_in_

    for col in expected_cols:
        if col not in df_features.columns:
            df_features[col] = 0

    df_features = df_features[expected_cols]

    preds = model.predict(df_features)

    df_out = df.copy()
    df_out["prediction"] = preds

    print("\nPredictions:")
    print(df_out.head())

    output_path = os.path.join(BASE_DIR, "reports", "predictions.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_out.to_csv(output_path, index=False)

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)

    args = parser.parse_args()

    predict_from_csv(args.input)