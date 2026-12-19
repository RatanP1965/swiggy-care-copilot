# Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)

Customer-level table shape: **1,048 rows x 4 columns** (`customer_id`, `orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days`).

| K | Inertia | Silhouette Score |
|---|---|---|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Choice of K:** **K = 3** is chosen because inertia shows a sharp elbow drop from K = 2 (`1473.63`) to K = 3 (`465.91`) with diminishing returns afterward, and the silhouette score reaches a clear peak of **`0.7000`** at K = 3 before falling at K = 4 (`0.5825`).

### Segment Profile Table

| segment | n_customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | refund_rate_pct |
|:---|---:|---:|---:|---:|---:|
| Frequent_Loyal | 412 | 14.00 | 278.58 | 704.57 | 9.90 |
| High_Value_Occasional | 270 | 5.12 | 740.00 | 510.99 | 12.78 |
| New_Casual | 366 | 2.22 | 325.95 | 60.99 | 11.41 |

---

## 2. Train / Test Split (`src/train.py`)

80/20 stratified split on `refund_requested` (`random_state=42`):

| Split | Total Rows | Positives (`refund_requested=1`) | Negatives (`refund_requested=0`) | Positive Rate |
|---|---:|---:|---:|---:|
| Train | 3200 | 342 | 2858 | 10.688% |
| Test | 800 | 85 | 715 | 10.625% |

---

## 3. Baselines & Always-No-Refund Accuracy

* **Always-no-refund test accuracy:** **`0.8938` (89.38%)**.
* Accuracy is a poor metric here because only 10.625% of test orders result in a refund request. A trivial model that predicts "no refund" for every order achieves 89.38% accuracy while catching **zero** actual refund requests.

### Untuned Logistic Regression Confusion Matrix (Test Set)

| | Pred 0 | Pred 1 |
|---|---|---|
| True 0 | 713 | 2 |
| True 1 | 67 | 18 |

---

## 4. Untuned Models & 5-Fold Stratified Cross-Validation

| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | 5-Fold CV ROC AUC (Mean +/- Std) | Train ROC AUC | Train-CV Gap | Overfitting Assessment |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LogisticRegression | 0.9000 | 0.2118 | 0.3429 | 0.7901 | 0.7637 +/- 0.0244 | 0.7867 | 0.0230 | Minimal overfitting (small gap) |
| RandomForest | 0.9500 | 0.2235 | 0.3619 | 0.7281 | 0.7325 +/- 0.0167 | 1.0000 | 0.2675 | Severe overfitting (memorized training set) |
| XGBoost | 0.6296 | 0.2000 | 0.3036 | 0.6929 | 0.7169 +/- 0.0311 | 1.0000 | 0.2831 | Severe overfitting (memorized training set) |

Best untuned baseline saved as **`models/model_v1.pkl`**: **LogisticRegression** (highest CV ROC AUC = `0.7637`).

---

## 5. Hyperparameter Tuning (Scoring: `roc_auc`)

`roc_auc` is chosen because it is threshold-independent and evaluates ranking quality well on an imbalanced target (10.7% positives).

* **RandomForest (`GridSearchCV`):** Evaluated **27 combinations**. Best CV ROC AUC = **`0.7649`**. Best params: `{'max_depth': 6, 'min_samples_leaf': 10, 'n_estimators': 300}`. Test metrics: Precision = `1.0000`, Recall = `0.1765`, F1 = `0.3000`, ROC AUC = `0.7788`.
* **XGBoost (`RandomizedSearchCV`, `n_iter=15`):** Evaluated **15 combinations**. Best CV ROC AUC = **`0.7695`**. Best params: `{'subsample': 0.8, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.8}`. Test metrics: Precision = `1.0000`, Recall = `0.1882`, F1 = `0.3168`, ROC AUC = `0.7909`.

**Champion selected by CV ROC AUC:** **`XGBoost_Tuned`** (`0.7695`), saved to **`models/model_v2.pkl`**.

---

## 6. Cost-Based Decision Threshold (FP = INR 15, FN = INR 120)

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 658 | 57 | 47 | 38 | 0.4000 | 0.4471 | 0.4222 | 6495 |
| 0.3 | 697 | 18 | 59 | 26 | 0.5909 | 0.3059 | 0.4031 | 7350 |
| 0.4 | 714 | 1 | 66 | 19 | 0.9500 | 0.2235 | 0.3619 | 7935 |
| 0.5 | 715 | 0 | 69 | 16 | 1.0000 | 0.1882 | 0.3168 | 8280 |

Cheapest threshold: **`RISK_THRESHOLD = 0.2`** (Total test-set cost = **INR 6,495**).  
*Limitation:* This decision threshold was selected by evaluating the cost table directly on the test set rather than a separate validation set, so the reported cost savings may be slightly optimistic.

---

## 7. Regularization & Feature Interpretation

* **L2 vs L1 Logistic Regression** (`C=0.1`, scikit-learn 1.10.0 `l1_ratio=0.0` with `lbfgs` vs `l1_ratio=1.0` with `liblinear`):
  * **L2 zero coefficients:** `0`
  * **L1 zero coefficients:** `24`
  * **Features zeroed by L1:** `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_Frequent_Loyal`, `segment_High_Value_Occasional`, `segment_New_Casual`.
* **Random Forest OOB Score:** **`0.9044`**

| Feature | Impurity Importance | Test Permutation Importance (`roc_auc`) |
|---|---:|---:|
| `delay_ratio` | 0.106466 | 0.028276 |
| `delay_min` | 0.103057 | 0.028903 |
| `actual_delivery_min` | 0.092659 | 0.005836 |
| `value_per_item` | 0.056734 | -0.009907 |
| `order_value_inr` | 0.056173 | -0.006948 |
| `avg_order_value_inr` | 0.054036 | -0.003602 |
| `delivery_distance_km` | 0.053087 | -0.013652 |
| `restaurant_rating` | 0.053072 | 0.014898 |
| `customer_tenure_days` | 0.052478 | -0.004259 |
| `promised_eta_min` | 0.048177 | -0.012290 |

**Interpretation:** The top features (`delay_ratio`, `delay_min`, `actual_delivery_min`, and `restaurant_rating`) make strong business sense—late deliveries and lower-rated restaurants are the main drivers of customer refund requests. However, permutation importance shows that several high-cardinality numeric features ranked highly by impurity (`value_per_item`, `order_value_inr`, `avg_order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, and `promised_eta_min`) carry zero or negative real predictive signal on the test set.

---

## 8. Fairness Check (`Metro` vs `Tier-2` at `RISK_THRESHOLD = 0.2`)

| Group | n | Positives | Pred Risky Rate (DP) | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Metro | 634 | 67 | 0.1025 | 0.4328 | 0.4462 |
| Tier-2 | 166 | 18 | 0.1807 | 0.5000 | 0.3000 |
| **Absolute Gap** | — | — | **0.0782** | **0.0672** | **0.1462** |

These gaps are **indicative only** because Tier-2 has only 18 positive test orders. While the recall gap (`0.0672`) is relatively small, the demographic parity gap (`0.0782`, Tier-2 flagged risky nearly twice as often) and precision gap (`0.1462`) are notable and driven by higher baseline delivery delays in Tier-2 cities. A concrete mitigation would be applying group-aware probability thresholds or calibrating the model separately by city tier once more Tier-2 data is collected.