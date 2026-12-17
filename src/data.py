import os
import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    return pd.read_csv(path)


def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(include="number"),
    }


def clean_orders(df):
    cleaned = df.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned.reset_index(drop=True)


if __name__ == "__main__":
    raw = read_orders()
    audit = audit_orders(raw)
    print("Raw shape:", audit["shape"])
    print("Duplicate rows:", audit["duplicate_rows"])
    print("Missing values:", {k: v for k, v in audit["missing_values"].items() if v > 0})

    clean = clean_orders(raw)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    out_path = os.path.join("data", "processed", "orders_clean.csv")
    clean.to_csv(out_path, index=False)
    print(
        "Clean shape:",
        clean.shape,
        "Nulls:",
        int(clean.isna().sum().sum()),
        "Unique order_id:",
        clean["order_id"].nunique(),
    )
    print("High value order flags:", int(clean["is_high_value_order"].sum()))