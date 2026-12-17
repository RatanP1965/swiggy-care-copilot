import os
import numpy as np
import pandas as pd


DISTANCE_BINS = [0, 2, 5, 8, np.inf]
DISTANCE_LABELS = ["0-2km", "2-5km", "5-8km", "8+km"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}


def build_features(df):
    feat = df.copy()
    order_dt = pd.to_datetime(feat["order_date"])

    feat["order_month"] = order_dt.dt.month
    feat["order_dayofweek"] = order_dt.dt.dayofweek
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )

    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_MAP)

    nominal_cols = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    feat = pd.get_dummies(feat, columns=nominal_cols, dtype=int)

    return feat


if __name__ == "__main__":
    clean = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    features = build_features(clean)
    out_path = os.path.join("data", "processed", "orders_features.csv")
    features.to_csv(out_path, index=False)

    print("Features shape:", features.shape)
    print("distance_band nulls:", int(features["distance_band"].isna().sum()))
    print(
        "membership_level_code counts:",
        features["membership_level_code"].value_counts().sort_index().to_dict(),
    )
    print("Columns:", list(features.columns))
