import os
import joblib
import pandas as pd
import numpy as np
from src.features import build_features

RISK_THRESHOLD = 0.2
CUST_SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
MODELS_DIR = "models"


def load_model(version: str = "v2"):
    """Load serialized model artifact ('v1' or 'v2')."""
    path = os.path.join(MODELS_DIR, f"model_{version}.pkl")
    return joblib.load(path)


def _featurize_orders(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    added_dummy = False
    df_in = df.copy()
    if "refund_requested" not in df_in.columns:
        df_in["refund_requested"] = 0
        added_dummy = True

    feat = build_features(df_in)
    if added_dummy and "refund_requested" in feat.columns:
        feat = feat.drop(columns=["refund_requested"])

    seg_map = pd.read_csv(CUST_SEGMENTS_PATH)
    feat = feat.merge(seg_map, on="customer_id", how="left")
    feat["segment"] = feat["segment"].fillna("New_Casual")

    feat = pd.get_dummies(feat, columns=["segment"], drop_first=False, dtype=int)
    for col in feature_cols:
        if col not in feat.columns:
            feat[col] = 0
    return feat[feature_cols].astype(float)


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Predict refund risk probability for a single cleaned order dictionary."""
    artifact = load_model(version)
    df = pd.DataFrame([order_dict])
    X = _featurize_orders(df, artifact["feature_cols"])
    if artifact["scaler"] is not None:
        X = artifact["scaler"].transform(X)
    return float(artifact["model"].predict_proba(X)[0, 1])


def predict_batch(input_csv: str, output_csv: str = None, version: str = "v2") -> np.ndarray:
    """Predict refund risk probabilities for a CSV of cleaned orders."""
    artifact = load_model(version)
    df = pd.read_csv(input_csv)
    X = _featurize_orders(df, artifact["feature_cols"])
    if artifact["scaler"] is not None:
        X = artifact["scaler"].transform(X)
    probs = artifact["model"].predict_proba(X)[:, 1]
    if output_csv:
        out_df = df.copy()
        out_df["refund_risk_prob"] = probs
        out_df["high_risk_flag"] = (probs >= RISK_THRESHOLD).astype(int)
        out_df.to_csv(output_csv, index=False)
    return probs