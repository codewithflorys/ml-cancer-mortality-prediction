import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mean())
        else:
            if df[col].isnull().any():
                mode = df[col].mode()
                if not mode.empty:
                    df[col] = df[col].fillna(mode[0])
                else:
                    df[col] = df[col].fillna("Unknown")

    return df


def split_features_target(df, target):
    if target not in df.columns:
        raise ValueError(f"{target} not found in dataset")

    X = df.drop(columns=[target])
    y = df[target]

    return X, y