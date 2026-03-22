import os
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from .feature_engineering import feature_engineering_pipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_shap():
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "test_data.csv"))

    target = "target_deathrate"
    X = df.drop(columns=[target])

    model = joblib.load(os.path.join(BASE_DIR, "models", "model.pkl"))

    X = feature_engineering_pipeline(X)

    preprocessor = model.named_steps["preprocessor"]
    model_step = model.named_steps["model"]

    X_transformed = preprocessor.transform(X)

    # convert sparse matrix to dense format for SHAP compatibility
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    # retrieve feature names after preprocessing
    feature_names = preprocessor.get_feature_names_out()

    # sanitize feature names (XGBoost compatibility)
    feature_names = [
        str(f).replace("[", "").replace("]", "").replace("<", "")
        for f in feature_names
    ]

    # convert to DataFrame
    X_df = pd.DataFrame(X_transformed, columns=feature_names)

    # compute SHAP values
    explainer = shap.TreeExplainer(model_step)
    shap_values = explainer.shap_values(X_df)

    # handle models returning list outputs
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.array(shap_values)

    # reduce 3D → 2D if needed
    if shap_values.ndim == 3:
        shap_values = shap_values.mean(axis=2)

    # ensure alignment
    min_len = min(len(X_df), shap_values.shape[0])
    X_df = X_df.iloc[:min_len].reset_index(drop=True)
    shap_values = shap_values[:min_len]

    # SHAP summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_df, show=False)
    plt.title("SHAP Summary Plot (Feature Impact on Model Output)")
    plt.tight_layout()

    output_dir = os.path.join(BASE_DIR, "reports", "figures")
    os.makedirs(output_dir, exist_ok=True)

    summary_path = os.path.join(output_dir, "shap_summary.png")
    plt.savefig(summary_path)
    plt.close()

    # SHAP bar plot
    plt.figure()
    shap.summary_plot(shap_values, X_df, plot_type="bar", show=False)
    plt.title("Global Feature Importance (Mean |SHAP Value|)")
    plt.tight_layout()

    bar_path = os.path.join(output_dir, "shap_bar.png")
    plt.savefig(bar_path)
    plt.close()

    print("SHAP plots saved:")
    print(summary_path)
    print(bar_path)


if __name__ == "__main__":
    run_shap()