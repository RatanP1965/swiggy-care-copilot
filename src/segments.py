import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
OUT_ORDERS_MODEL = os.path.join("data", "processed", "orders_model.csv")
OUT_CUST_SEGMENTS = os.path.join("data", "processed", "customer_segments.csv")
OUT_SEGMENTER = os.path.join("models", "segmenter.pkl")

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

def build_segments(k_final: int = 3):
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    os.makedirs("models", exist_ok=True)

    df = pd.read_csv(FEATURES_PATH)

    # 1. Customer-level table (1 row per customer_id)
    cust = df.groupby("customer_id")[SEG_COLS].first().reset_index()
    print(f"Customer table shape: {cust.shape}")

    # 2. Standardize and evaluate K=2 to 6
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust[SEG_COLS])

    print("\n--- K-Means Evaluation (K=2 to 6) ---")
    print(f"{'K':<4} | {'Inertia':<12} | {'Silhouette Score':<16}")
    print("-" * 38)
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"{k:<4} | {km.inertia_:<12.2f} | {sil:<16.4f}")

    # 3. Fit final model (K=3 matches the 3 synthetic customer archetypes)
    final_km = KMeans(n_clusters=k_final, random_state=42, n_init=10)
    cust["segment_id"] = final_km.fit_predict(X_scaled)

    # Map numeric IDs to deterministic business names based on mean profile
    profile_raw = cust.groupby("segment_id")[SEG_COLS].mean()
    # Highest orders_last_90d -> Frequent Loyalists
    # Highest avg_order_value_inr -> High-Value Occasional
    # Remaining -> New / Casual
    loyal_id = profile_raw["orders_last_90d"].idxmax()
    high_val_id = profile_raw.drop(index=loyal_id)["avg_order_value_inr"].idxmax()
    name_map = {}
    for cid in profile_raw.index:
        if cid == loyal_id:
            name_map[cid] = "Frequent_Loyal"
        elif cid == high_val_id:
            name_map[cid] = "High_Value_Occasional"
        else:
            name_map[cid] = "New_Casual"

    cust["segment"] = cust["segment_id"].map(name_map)
    cust_map = cust[["customer_id", "segment"]]
    cust_map.to_csv(OUT_CUST_SEGMENTS, index=False)

    # Save scaler + KMeans + name_map
    joblib.dump({"scaler": scaler, "kmeans": final_km, "name_map": name_map}, OUT_SEGMENTER)

    # 4. Join back to order-level feature table
    orders_model = df.merge(cust_map, on="customer_id", how="left")
    orders_model.to_csv(OUT_ORDERS_MODEL, index=False)

    # 5. Print segment profile table for docs/modelling_report.md
    print("\n--- Segment Profile Table ---")
    cust_counts = cust.groupby("segment")["customer_id"].count().rename("n_customers")
    cust_means = cust.groupby("segment")[SEG_COLS].mean().round(2)
    order_refund = orders_model.groupby("segment")["refund_requested"].mean().mul(100).round(2).rename("refund_rate_pct")
    summary = pd.concat([cust_counts, cust_means, order_refund], axis=1)
    print(summary.to_markdown())

    return orders_model, summary

if __name__ == "__main__":
    build_segments(k_final=3)