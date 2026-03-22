import numpy as np


def feature_engineering_pipeline(df):
    # construct domain-inspired and interaction-based features to enrich model representation
    df = df.copy()

    if "medincome" in df.columns and "popest2015" in df.columns:
        df["income_per_capita"] = df["medincome"] / (df["popest2015"] + 1)
        df["income_log"] = np.log1p(df["medincome"])

    if "pctnohs18_24" in df.columns and "pctbachdeg25_over" in df.columns:
        df["education_gap"] = df["pctnohs18_24"] - df["pctbachdeg25_over"]

    if "pctbachdeg25_over" in df.columns and "pcths25_over" in df.columns:
        df["higher_education_ratio"] = df["pctbachdeg25_over"] / (df["pcths25_over"] + 1)

    if "medianagemale" in df.columns and "medianagefemale" in df.columns:
        df["age_diff"] = df["medianagemale"] - df["medianagefemale"]
        df["avg_age"] = (df["medianagemale"] + df["medianagefemale"]) / 2

    if "percentmarried" in df.columns and "pctmarriedhouseholds" in df.columns:
        df["marriage_ratio"] = df["percentmarried"] / (df["pctmarriedhouseholds"] + 1)
        df["single_ratio"] = 1 - df["percentmarried"]

    if "incidencerate" in df.columns and "avgdeathsperyear" in df.columns:
        df["health_burden"] = df["incidencerate"] / (df["avgdeathsperyear"] + 1)

    if "medincome" in df.columns and "pcths25_over" in df.columns:
        df["income_x_education"] = df["medincome"] * df["pcths25_over"]

    if "avg_age" in df.columns and "percentmarried" in df.columns:
        df["age_x_marriage"] = df["avg_age"] * df["percentmarried"]

    return df